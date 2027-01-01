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
        self.stride = False

    def times(self, here, other, crossing):
        r = self.routes
        a, b, c = (r.nearest(p) for p in (here, other, crossing.lane.end))
        detour = min(float(r.flat[a, b]), 35.0)
        via = crossing.p90_s + 0.35 + min(float(r.flat[c, b]), 35.0)
        return detour, via

    def upper_fork(self, other, option):
        """Start down the shared approach if a cut to the upper corridor is still in play."""
        lane = option.lane
        toward = float((other - lane.start) @ lane.direction)
        if toward < 0.45 * lane.length or math.dist(other, lane.start) < 3.2:
            return False
        r = self.routes
        return r.flat[r.nearest(other), r.nearest(lane.end)] < 1.5 * option.p90_s

    def rim_cut(self, other, tracker, option):
        """If the runner is already advancing up the west passage, race to its far end."""
        if len(tracker.history) < 2:
            return False
        r = self.routes
        origin = tracker.history[0][1]
        move = other - origin
        if other[0] > -3.35 or move[1] < 0.16 or tracker.vel[1] < 0.15:
            return False
        # Reaching the top via the gate must cost less than following on foot.
        gate = r.nearest((-2.0, 5.28))
        b = r.nearest(other)
        via = option.p90_s + r.flat[r.nearest(option.lane.end), gate]
        follow = r.flat[r.nearest(option.lane.start), b] + r.flat[b, gate]
        return via + 0.5 < follow and r.flat[b, gate] < option.p90_s

    def fork_value(self, other, option, tracker, gain):
        """Use the motion value after the run-up. Give the runner both ways round the table."""
        r = self.routes
        a, b, c = (r.nearest(p) for p in (option.lane.start, other, option.lane.end))
        if not all(map(math.isfinite, (gain, r.flat[a, c], r.flat[b, c]))) or gain < -0.50 * option.p90_s:
            return -1.0
        # Shortest path advantage at the junction if the rival takes the high route.
        saving = max(0.0, r.flat[a, c] - option.p90_s)
        arrive = r.flat[b, c]
        back = r.flat[b, a]
        if not np.isfinite(back):
            return gain
        toward = r.points[r._step_along_flat(b, c, 1.0)] - other
        progress = float(tracker.vel @ toward) / max(0.3, math.hypot(*toward))
        weight = min(1.0, max(0.0, 0.50 + (back - arrive) / option.p90_s + 0.3 * progress))
        return gain + 0.60 * weight * saving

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
                    if saved > -0.45 or self.upper_fork(other, option):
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
            # Cancel an optional cut when the runner has not moved towards the exit.
            if step == 25 and self.saving <= -0.45:
                origin = runner.tracker.history[0][1]
                lane = self.run_up.lane
                advance = float((other - origin) @ lane.direction)
                if math.dist(origin, other) < 0.10 and advance <= 0.0 and math.dist(lane.end, other) > 3.4:
                    self.run_up = None
                    runner.tactics.append(
                        {"step": step, "route": "palm-north", "chosen": False, "reason": "uncommitted"}
                    )
                    return None
            if step < 46:
                return launch(pose)
            gain = self.value.gain(runner.tracker.history)
            option, self.run_up = self.run_up, None
            # Charge the same floor detour on both branches.
            fork = self.saving <= -0.45
            value = self.fork_value(other, option, runner.tracker, gain) if fork else gain
            score = value + 0.15 * self.saving
            cut = fork and self.rim_cut(other, runner.tracker, option)
            chosen = math.isfinite(score) and (score > 0.55 or cut)
            runner.tactics.append(
                {
                    "step": step,
                    "route": "palm-north",
                    "floor_saving": round(self.saving, 3),
                    "value": round(gain, 3) if np.isfinite(gain) else None,
                    "score": round(float(score), 3) if math.isfinite(score) else None,
                    "fork": fork,
                    "rim_cut": bool(cut),
                    "chosen": bool(chosen),
                }
            )
            if not chosen:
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
            # A short landing with a tilted torso needs another stride to arrest recoil.
            self.stride = (
                runner.active.name == "brace-west"
                and progress < lane.length + 0.08
                and pose[2] < 0.70
                and pose[4] < 0.99
            )
        if self.stride and step - runner.landed < 12 and progress < lane.length + 0.23:
            return (1.2, 0.0, 0.0), 0.76, False
        if step - runner.landed >= 8 and pose[4] > 0.94 and pose[2] > 0.68 and speed < 0.68:
            runner.log[-1]["recovered"] = bool(progress >= lane.length - 0.20)
            runner.active = runner.landed = None
            runner.state = "CONTINUE"
            runner.next = step + 1
        return recover(lane, pose=pose)
