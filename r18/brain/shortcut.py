"""Value the fast crossing against a floor route, then commit through the landing."""

import math

import numpy as np
from brain.open_value import OpeningValue
from crossings import ENTRY, launch, marks, recover, steer


def aligned(name, lane, pose, speed):
    """Check the calibrated launch box. A new runner starts with a settled stance."""
    x, y, z, heading, upright = pose
    if speed > 0.18 or upright < 0.98 or not 0.72 <= z <= 0.81:
        return False
    forward = lane.direction
    turn = math.remainder(heading - math.atan2(forward[1], forward[0]), math.tau)
    side, along, yaw = ENTRY[lane.kind]
    delta = np.array([x, y]) - marks(name)
    return abs(turn) <= yaw and abs(delta @ forward) <= along and abs(delta @ [-forward[1], forward[0]]) <= side


class Shortcut:
    """A short run-up is shared with the ordinary chase until the last safe turn."""

    def __init__(self, routes):
        self.routes = routes
        self.value = OpeningValue() if "palm-north" in routes.special else None
        self.run_up = None
        self.saving = 0.0

    def times(self, here, other, crossing):
        r = self.routes
        a, b, c = (r.nearest(p) for p in (here, other, crossing.lane.end))
        detour = min(float(r.flat[a, b]), 35.0)
        via = crossing.p90_s + 0.35 + min(float(r.flat[c, b]), 35.0)
        return detour, via

    def choose(self, runner, pose, speed, other):
        here = np.asarray(pose[:2])
        for name, option in self.routes.special.items():
            lane = option.lane
            if not aligned(name, lane, pose, speed):
                continue
            far, via = self.times(here, other, option)
            if runner.role == "chaser":
                saved = far - via
                if lane.kind == "palm":
                    # The launch and the ordinary turn share their first few strides.
                    if saved > -0.45:
                        self.saving = saved
                        self.run_up = option
                    return
                if saved <= 0.38:
                    continue
            else:
                # Do not dive toward an opponent waiting at the exit or on the table.
                travel = np.asarray(lane.end) - here
                direction = travel / np.linalg.norm(travel)
                separation = other - here
                along = float(separation @ direction)
                offset = np.linalg.norm(separation - np.clip(along, 0.0, lane.length) * direction)
                can_cut = min(
                    float(self.routes.flat[self.routes.nearest(other), self.routes.nearest(lane.end)]), 35.0
                )
                saved = can_cut - option.p90_s
                if saved <= 0.90 or offset < 1.14 or math.dist(other, lane.end) < 2.6:
                    continue
            self.commit(runner, option, 0, saved)
            return

    def commit(self, runner, option, step, saved):
        runner.active = option
        runner.landed = None
        runner.state = "COMMITTED"
        runner.log.append(
            {
                "lane": option.name,
                "start": step,
                "arrival": None,
                "recovered": False,
                "expected_gain": round(float(saved), 3),
            }
        )
        runner.control.roll_t = 0.0

    def command(self, runner, step, pose, speed, other):
        if step == 0:
            self.choose(runner, pose, speed, other)
        if self.run_up is not None:
            if step < 46:
                return launch(pose)
            gain = self.value.gain(runner.tracker.history)
            score = gain + 0.15 * self.saving
            option, self.run_up = self.run_up, None
            runner.tactics.append(
                {
                    "step": step,
                    "route": "palm-north",
                    "floor_saving": round(self.saving, 3),
                    "value": round(gain, 3) if np.isfinite(gain) else None,
                    "chosen": bool(score > 0.55),
                }
            )
            if score <= 0.55:
                return None
            self.commit(runner, option, step, gain)
        if runner.active is None or runner.active.name not in self.routes.special:
            return None
        lane = runner.active.lane
        delta = np.asarray(pose[:2]) - lane.start
        progress = float(delta @ lane.direction)
        if runner.landed is None:
            if progress < lane.length or pose[2] < 0.65 or runner.control.mode != "loco":
                return steer(runner.control, lane, pose, speed)
            runner.log[-1]["arrival"] = runner.landed = step
        if step - runner.landed >= 8 and pose[4] > 0.94 and pose[2] > 0.68 and speed < 0.68:
            runner.log[-1]["recovered"] = bool(progress >= lane.length - 0.20)
            runner.active = runner.landed = None
            runner.state = "CONTINUE"
            runner.next = step + 1
        return recover(lane, pose=pose)
