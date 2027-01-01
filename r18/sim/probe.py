"""Observer for joint scrimmages. The controller never reads these measurements."""

import math

import numpy as np
from impact import Passage


class Probe:
    def __init__(self, world, robot, runner, parts, referee):
        self.world = world
        self.name = robot
        self.runner = runner
        self.parts = parts
        self.ref = referee
        self.head = world.model.geom(f"{robot}/head_collision")
        self.floor = world.model.geom("floor").id
        self.stats = []
        self.lanes = {}
        self.quiet = self.max_quiet = 0
        self.low = self.max_low = 0
        self.long = self.max_long = 0
        self.enter_xy = None
        self.instant = -1
        self.transfers = {}
        self.slowest = None
        self.hits = {}

    def step(self, step):
        w = self.world
        speed = w.speed(self.name)
        self.quiet = self.quiet + 1 if speed < 0.15 else 0
        self.max_quiet = max(self.max_quiet, self.quiet)
        x, y, z, yaw, u = w.pose(self.name)
        self.low = self.low + 1 if z < 0.45 else 0
        self.max_low = max(self.max_low, self.low)
        if self.enter_xy is None or math.dist(self.enter_xy, (x, y)) > 0.32:
            self.enter_xy = (x, y)
            self.long = 0
        else:
            self.long += 1
        self.max_long = max(self.max_long, self.long)
        self.instant = step
        if self.runner.active is not None and len(self.stats) < len(self.runner.log):
            lane = self.runner.active.lane
            self.lanes[self.runner.active.name] = lane
            if lane.kind in ("palm", "flip"):
                self.transfers[len(self.stats)] = Passage(w, self.name)
            self.stats.append(
                dict(
                    lane=self.runner.active.name,
                    kind=lane.kind,
                    start=step,
                    contacts=set(),
                    under=False,
                    over=False,
                    inverted=False,
                    headroom=None,
                    release=None,
                    entrance=[round(float(v), 4) for v in (x, y, z, yaw, u, speed)],
                )
            )
        for row, t in zip(self.stats, self.runner.log):
            if t["arrival"] is None or step - t["arrival"] != 76:
                continue
            lane = self.lanes[row["lane"]]
            delta = float((np.array([x, y]) - lane.end) @ lane.direction)
            row["release"] = dict(
                upright=round(float(u), 4),
                height=round(float(z), 4),
                beyond=round(delta, 4),
                stable=bool(z >= 0.65 and u >= 0.85 and delta >= -0.20),
            )

    def physics(self):
        crossing = self.runner.active
        if crossing is None and self.world.data.ncon and self.instant % 5 == 0:
            for name in self.ref.touched(self.world, self.name, self.floor):
                self.hits.setdefault(name, self.instant)
        if crossing is None or not self.stats:
            return
        lane = crossing.lane
        row = self.stats[-1]
        if len(self.stats) - 1 in self.transfers:
            self.transfers[len(self.stats) - 1].sample()
        row["contacts"].update(self.ref.touched(self.world, self.name, self.floor))
        x, y, z, yaw, u = self.world.pose(self.name)
        row["inverted"] |= bool(u < -0.5)
        if lane.kind == "brace" and abs((np.array([x, y]) - lane.start) @ lane.direction - lane.front) < 0.04:
            rail = lane.height + (y - lane.start[1]) * 0.98 / (1.60 if lane.board == "fl_L_brace" else 1.56)
            row["over"] |= bool(z > rail + 0.15 and abs(y - lane.start[1]) < 0.39)
        if lane.board not in self.parts:
            return
        lo, hi = self.parts[lane.board]
        if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
            row["under"] |= bool(z < lo[2])
            row["over"] |= bool(z > hi[2])
        if lane.kind != "duck":
            return
        hx, hy, hz = self.world.data.geom_xpos[self.head.id]
        if lo[0] <= hx <= hi[0] and lo[1] <= hy <= hi[1]:
            room = round(float(lane.height - hz - self.head.size[0]), 5)
            row["headroom"] = min(row["headroom"] if row["headroom"] is not None else 99.0, room)

    def report(self):
        for row in self.stats:
            row["contacts"] = sorted(row["contacts"])
        for j, observer in self.transfers.items():
            detail = observer.report()
            self.stats[j].update(
                passage=detail,
                headroom=detail["headroom"],
                under=detail["under"],
                over=detail["over"],
                inverted=detail["inverted"],
            )
        return dict(
            trials=self.stats,
            incidental=self.hits,
            slow_s=round(self.world.dt * self.max_quiet, 3),
            in_32cm_s=round(self.world.dt * self.max_long, 3),
            low_s=round(self.world.dt * self.max_low, 3),
        )
