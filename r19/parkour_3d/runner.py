"""Choose a dynamic opponent-aware route and give the parkour controller one command every 20 ms."""

from __future__ import annotations

import itertools
import math
from time import perf_counter_ns

import agents
import numpy as np
from brain.contest import Contest
from brain.elbow import Corner, West
from brain.shortcut import Shortcut
from crossings import recover, steer


def _inward_turn_rate(
    x: float, y: float, yaw: float, dx: float, dy: float, line_x: float, line_y: float, wz_cap: float
) -> float:
    """Compute a crisp non-zero angular velocity turning AWAY from any threatened arena boundary into open interior."""
    ix, iy = 0.0, 0.0
    if x > line_x - 1.35:
        ix -= 1.0
    elif x < -line_x + 1.35:
        ix += 1.0
    if y > line_y - 1.35:
        iy -= 1.0
    elif y < -line_y + 1.35:
        iy += 1.0
    if ix == 0.0 and iy == 0.0:
        ix, iy = -x, -y
    norm_i = math.hypot(ix, iy) or 1.0
    ix, iy = ix / norm_i, iy / norm_i
    # Blend with goal direction's safe inward component so we rotate toward the preferred side of the arena
    dn = math.hypot(dx, dy)
    if dn > 0.25:
        gx, gy = dx / dn, dy / dn
        # Remove outward component along violated axes
        if x > line_x - 1.35 and gx > 0 or x < -line_x + 1.35 and gx < 0:
            gx = 0.0
        if y > line_y - 1.35 and gy > 0 or y < -line_y + 1.35 and gy < 0:
            gy = 0.0
        tx, ty = ix + 0.85 * gx, iy + 0.85 * gy
    else:
        tx, ty = ix, iy
    in_ang = math.remainder(math.atan2(ty, tx) - yaw, math.tau)
    if abs(in_ang) < 0.35:
        # If the turn still clips the edge, turn away from the nearer corner.
        in_ang = 0.85 if (x * math.sin(yaw) - y * math.cos(yaw)) >= 0 else -0.85
    wz = float(np.clip(2.8 * in_ang, -wz_cap, wz_cap))
    if abs(wz) < 1.20:
        wz = math.copysign(1.20, in_ang if in_ang != 0.0 else 1.0)
    return wz


def walk(pose, point, stop=False, floor=None, bounds=(6.0, 6.0), vel_xy=None, approaching_lane=False):
    """Track a floor waypoint with velocity-scaled boundary protection, inward recovery, and agile sprint control."""
    x, y, _, yaw, _ = pose
    dx, dy = float(point[0] - x), float(point[1] - y)
    dist = math.hypot(dx, dy)
    angle = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
    if stop and not approaching_lane and dist < 0.15:
        return (0.0, 0.0, 0.0), 0.76, False

    hx, hy = math.cos(yaw), math.sin(yaw)
    line_x, line_y = bounds[0] + 0.025, bounds[1] + 0.025
    cur_line = min(line_x - abs(x), line_y - abs(y))
    cur_speed = float(np.linalg.norm(vel_xy)) if vel_xy is not None else 0.0

    # Running parallel to the perimeter while >= 0.38 m inside the line keeps full 2.35 m/s sprint speed.
    look_d = max(0.32, 0.16 + 0.50 * cur_speed)
    out_x = hx if x >= 0.0 else -hx
    out_y = hy if y >= 0.0 else -hy
    facing_out_x = (out_x > 0.16) or (abs(x) > line_x - 0.44 and out_x > 0.04)
    facing_out_y = (out_y > 0.16) or (abs(y) > line_y - 0.44 and out_y > 0.04)
    mx = (line_x - abs(x + look_d * hx)) if facing_out_x else 5.0
    my = (line_y - abs(y + look_d * hy)) if facing_out_y else 5.0
    fwd_line = min(mx, my)

    line_x_rem = line_x - abs(x)
    line_y_rem = line_y - abs(y)
    vx_out = (float(vel_xy[0]) * (1.0 if x >= 0.0 else -1.0)) if vel_xy is not None else 0.0
    vy_out = (float(vel_xy[1]) * (1.0 if y >= 0.0 else -1.0)) if vel_xy is not None else 0.0
    wz_cap = 1.95 if cur_line < 0.85 else 2.45

    threat_x = line_x_rem < 1.65 and vx_out > 0.40 and (line_x_rem - 0.64 * vx_out) < 0.34
    threat_y = line_y_rem < 1.65 and vy_out > 0.40 and (line_y_rem - 0.64 * vy_out) < 0.34
    if threat_x or threat_y:
        v_threat = max(vx_out if threat_x else 0.0, vy_out if threat_y else 0.0)
        rem_threat = min(line_x_rem if threat_x else 9.0, line_y_rem if threat_y else 9.0)
        if (v_threat >= 0.72 and rem_threat < 0.62) or (v_threat >= 0.38 and rem_threat < 0.40) or v_threat >= 1.15:
            return (0.0, 0.0, 0.0), 0.76, False
        wz_in = _inward_turn_rate(
            x, y, yaw, dx, dy, line_x, line_y, min(wz_cap, 1.65) if rem_threat < 0.54 else wz_cap
        )
        if rem_threat < 0.65:
            facing_ho = (threat_x and out_x > 0.25) or (threat_y and out_y > 0.25)
            corner_br = (line_x_rem < 0.52 and out_x < -0.35) or (line_y_rem < 0.52 and out_y < -0.35)
            urg_th = (line_x_rem < 0.36 and out_x > 0.15) or (line_y_rem < 0.36 and out_y > 0.15)
            vx_b = (-0.38 if urg_th else -0.28) if ((facing_ho and not corner_br) or urg_th) else 0.0
        else:
            vx_b = 0.0
        return (vx_b, 0.0, wz_in), 0.76, False

    # A standing turn still drifts forward. Hold a little more room for it in a corner.
    if line_x_rem < 0.70 and out_x > 0.55 and vx_out > 0.18 or line_y_rem < 0.70 and out_y > 0.55 and vy_out > 0.18:
        wz = _inward_turn_rate(x, y, yaw, dx, dy, line_x, line_y, 1.65)
        return (-0.45, 0.0, wz), 0.76, False

    if floor is not None:
        cur_room = float(floor.room_at(x, y))
        fwd_room = min(float(floor.room_at(x + d * hx, y + d * hy)) for d in (0.42, 0.85, 1.30))
        near_room = float(floor.room_at(x + 0.36 * hx, y + 0.36 * hy))
    else:
        cur_room = fwd_room = near_room = 0.80

    # Let the gait recover before turning with a low or tilted pelvis.
    if (float(pose[2]) < 0.66 or float(pose[4]) < 0.92) and not approaching_lane:
        return (0.0, 0.0, 0.0), 0.76, False

    if cur_room < 0.38 or near_room < 0.32:
        wz_cap = min(wz_cap, 1.65)

    if stop:
        # Final approach into a verified crossing lane.start (which may sit at room=0.25 beside an obstacle edge)
        if approaching_lane:
            ahead = float(np.clip(1.90 * dist, 0.52, 0.85))
            if abs(angle) > 0.85:
                ahead = 0.0
            elif abs(angle) > 0.42:
                ahead = min(ahead, 0.58)
            if fwd_line < 0.22 or near_room < 0.08:
                ahead = 0.0
            wz = float(np.clip(2.2 * angle, -1.75, 1.75))
            if ahead == 0.0 and fwd_line < 0.22 and dist > 0.20:
                wz = _inward_turn_rate(x, y, yaw, dx, dy, line_x, line_y, 1.75)
            return (ahead, 0.0, wz), 0.76, False
        ahead = min(0.85, 1.30 * dist)
        if abs(angle) > 0.85 or (near_room < 0.28 and near_room <= cur_room + 0.02):
            ahead = 0.0
        elif abs(angle) > 0.38:
            ahead = min(ahead, 0.68)
        if fwd_line < 0.32:
            ahead = 0.0
        wz = float(np.clip(2.4 * angle, -2.05, 2.05))
        if ahead == 0.0 and fwd_line < 0.32 and dist > 0.22:
            wz = _inward_turn_rate(x, y, yaw, dx, dy, line_x, line_y, 1.85)
        return (ahead, 0.0, wz), 0.76, False

    if abs(angle) <= 0.36 and fwd_room >= 0.52 and near_room >= 0.44 and fwd_line >= 0.78:
        ahead = 2.25 if approaching_lane else 3.05
    elif abs(angle) <= 0.34 and fwd_room >= 0.38 and near_room >= 0.34 and fwd_line >= 0.98:
        ahead = 2.25 if approaching_lane else 3.15
    elif abs(angle) <= 0.38 and fwd_room >= 0.36 and near_room >= 0.33 and fwd_line >= 0.58:
        ahead = 2.45
    elif abs(angle) <= 0.50 and near_room >= 0.30 and fwd_line >= 0.38:
        ahead = 1.80
    elif abs(angle) <= 0.90:
        if near_room >= 0.34 and fwd_line >= 0.36:
            ahead = 1.08
        elif (near_room >= 0.28 or near_room > cur_room + 0.03) and fwd_line >= 0.30:
            ahead = 0.78
        else:
            ahead = 0.0
    else:
        ahead = 0.0

    # Advance near a rail only when clearance increases.
    obs_blocked = near_room < 0.29 and near_room <= cur_room + 0.03
    if obs_blocked:
        ahead = 0.0
    elif cur_room < 0.34:
        straight_clear = abs(angle) <= 0.26 and near_room >= 0.32 and fwd_line >= 0.65
        ahead = min(ahead, 1.55 if straight_clear else 0.95)

    line_blocked = (fwd_line < 0.31) or (line_x_rem < 0.48 and facing_out_x) or (line_y_rem < 0.48 and facing_out_y)
    if line_blocked:
        ahead = 0.0
    elif fwd_line < 0.62:
        ahead = min(ahead, 0.95)
    elif fwd_line < 1.05:
        ahead = min(ahead, 1.75)

    wz = float(np.clip(2.7 * angle, -wz_cap, wz_cap))

    # Keep moving when facing back into the arena.
    if (not line_blocked) and cur_line < 0.36 and near_room >= 0.28 and ahead < 0.55:
        inward_clear = (line_x_rem < 0.36 and out_x < -0.35) or (line_y_rem < 0.36 and out_y < -0.35)
        if inward_clear:
            ahead = 0.72
            wz = float(np.clip(1.6 * angle, -1.2, 1.2))

    if line_blocked:
        facing_headon = (line_x_rem < 0.58 and out_x > 0.35) or (line_y_rem < 0.58 and out_y > 0.35)
        corner_back_risk = (line_x_rem < 0.52 and out_x < -0.35) or (line_y_rem < 0.52 and out_y < -0.35)
        v_out_blk = max(vx_out if line_x_rem < 0.58 else 0.0, vy_out if line_y_rem < 0.58 else 0.0)
        if v_out_blk > 0.35 and cur_line < 0.56:
            return (0.0, 0.0, 0.0), 0.76, False
        back_room = float(floor.room_at(x - 0.35 * hx, y - 0.35 * hy)) if floor is not None else 0.80
        urgent_edge = (line_x_rem < 0.36 and out_x > 0.18) or (line_y_rem < 0.36 and out_y > 0.18)
        ahead = (
            (-0.38 if (cur_line < 0.34 or urgent_edge) else -0.28)
            if ((facing_headon and not corner_back_risk or urgent_edge) and back_room >= 0.24)
            else 0.0
        )
        wz = _inward_turn_rate(x, y, yaw, dx, dy, line_x, line_y, min(wz_cap, 1.55) if cur_line < 0.56 else wz_cap)
    elif ahead == 0.0 and abs(angle) < 0.70 and floor is not None:
        rl = float(floor.room_at(x + 0.45 * math.cos(yaw + 0.75), y + 0.45 * math.sin(yaw + 0.75)))
        rr = float(floor.room_at(x + 0.45 * math.cos(yaw - 0.75), y + 0.45 * math.sin(yaw - 0.75)))
        wz = +1.70 if rl >= rr else -1.70

    # The south face of the tilted cube closes this turn. Brake before the next footfall.
    if -4.55 < x < -2.83 and 0.35 < y < 2.48 and hy > 0.31 and not approaching_lane:
        if vel_xy is not None and vel_xy[1] > 0.38 and y + 0.74 * vel_xy[1] > 1.8:
            ahead = min(ahead, 0.76)
    return (ahead, 0.0, wz), 0.76, False


class Runner:
    """Dynamic opponent-aware 3D parkour runner with anti-stall inward replanning, hysteresis, and LOS sprint tracking."""

    SWITCH_MARGIN_S = 0.20
    SWITCH_STREAK = 2

    def __init__(self, control, routes, role):
        self.control, self.routes, self.role = control, routes, role
        self.next, self.active, self.landed = 0, None, None
        self.target, self.approach = None, None
        self.state = "IDLE"
        self.log = []
        self.tactics = []
        self.shortcut = Shortcut(routes)
        self.corner = None
        self.decisions = []
        self.plan_times_us = []
        self._current_choice = None
        self._prev_chosen_id = None
        self._pending_id = None
        self._pending_streak = 0
        self._last_switch_step = -1000
        self._prev_me = None
        self._lead = None
        self._lead_at = -20
        self._prev_yaw = None
        self._yaw_rate = 0.0
        self._me_vel = np.zeros(2, dtype=np.float64)
        self.south_until = -1
        self._post_choice = None
        self._align_settled = 0
        self._slow_ticks = 0
        self._approach_slow = 0
        self._approach_lane_name: str | None = None
        self._approach_ticks = 0
        self._passed_runway = False
        self._in_align = False
        self._banned_lanes: dict[str, int] = {}
        self.tracker = routes.make_tracker()
        self.contest = Contest(routes) if role == "evader" else None

    def _los_waypoint(self, here: np.ndarray, path: list[int]) -> np.ndarray:
        """Advance along the planned flat path to the farthest safe line-of-sight waypoint (up to 3.6 m)."""
        routes = self.routes
        if len(path) <= 1:
            return routes.points[path[-1]] if path else here
        for a, b in itertools.pairwise(path):
            if (a, b) in routes.lanes:
                return routes.points[a]
        if self.contest is not None:
            until = self.contest.arc_until
            aim = self.contest.bend(here, path, self._me_vel, self.tracker)
            if aim is not None:
                if self.contest.arc_until != until:
                    self.tactics.append(
                        {"step": self.tracker.history[-1][0], "route": "arc", "action": "arc", "chosen": True}
                    )
                return aim
        chosen = routes.points[path[1]]
        has_chord = hasattr(routes, "chord_room")
        has_line = hasattr(routes, "chord_line_dist")
        bx, by = getattr(routes, "bounds", (6.0, 6.0))
        cur_line = min(bx - abs(float(here[0])), by - abs(float(here[1])))
        for idx in path[1:]:
            pt = routes.points[idx]
            d = float(np.linalg.norm(pt - here))
            if d < 0.50:
                chosen = pt
                continue
            if d > 3.60:
                break
            min_ld = 0.78 if (d > 1.75 and cur_line >= 0.85) else 0.48
            if has_line and routes.chord_line_dist(here, pt) < min_ld:
                break
            if has_chord:
                req_room = 0.40 if d <= 1.55 else 0.50
                if routes.chord_room(here, pt) >= req_room:
                    chosen = pt
                else:
                    break
            else:
                chosen = pt
                if d >= 1.10:
                    break
        return chosen

    def _apply_choice(self, choice: dict, here: np.ndarray):
        self._current_choice = choice
        if choice["kind"] == "skill" and choice["crossing"] is not None:
            self.approach = choice["crossing"]
            self.target = np.asarray(choice["crossing"].lane.start, dtype=np.float64)
            self.state = "APPROACH"
        else:
            self.approach = None
            goal = np.asarray(choice["goal_xy"], dtype=np.float64)
            path = self.routes.path(here, goal, flat=True)
            self.target = self._los_waypoint(here, path) if path else goal
            self.state = "FLAT"

    def plan(
        self,
        here,
        other,
        yaw,
        *,
        step: int = 0,
        speed: float = 0.0,
        in_recovery: bool = False,
        force_inward: bool = False,
    ):
        here = np.asarray(here, dtype=np.float64)
        other = np.asarray(other, dtype=np.float64)
        self.tracker.observe(step, other)
        self.tracker.update_hypotheses(step, other, here, self._me_vel, self.routes)
        started = perf_counter_ns()
        self.tracker.future, self.tracker.risk = self.routes.forecast.predict(
            self.role, here, other, yaw, self._me_vel, self.tracker.history
        )

        cur_id = self._current_choice["id"] if self._current_choice else None
        cur_goal = self._current_choice["goal_xy"] if self._current_choice else None
        active_bans = {nm for nm, until in self._banned_lanes.items() if until > step}
        best, cands, rejected, plan_us = self.routes.plan_candidates(
            self.role,
            here,
            yaw,
            speed,
            other,
            self.tracker,
            current_id=cur_id,
            current_goal=cur_goal,
            force_inward=force_inward,
            banned_lanes=active_bans,
        )
        move = None
        if self.contest is not None and not in_recovery and not force_inward and self.active is None:
            move = self.contest.choose(step, here, yaw, speed, other, self.tracker, cands)
        plan_us = (perf_counter_ns() - started) / 1e3
        self.plan_times_us.append(plan_us)

        if in_recovery:
            self._post_choice = best
            self.decisions.append(
                {
                    "step": step,
                    "time_s": round(step * 0.02, 2),
                    "role": self.role,
                    "state": "RECOVER_UPDATE",
                    "me": np.round(here, 2).tolist(),
                    "other": np.round(other, 2).tolist(),
                    "chosen_id": best["id"],
                    "next_hop": np.round(best["next_hop"], 2).tolist(),
                    "margin_s": round(float(best["min_margin"]), 3),
                    "switch_reason": "post_recovery_plan",
                    "plan_us": round(plan_us, 1),
                    "n_cands": len(cands),
                    "rejected": rejected[:4],
                }
            )
            return

        switch_reason = "init"
        chosen = best
        if force_inward:
            switch_reason = "inward_unstall_replan"
            self._pending_id, self._pending_streak = None, 0
            self._last_switch_step = step
        elif move is not None:
            chosen, detail = move
            switch_reason = detail["action"]
            if chosen["id"] != cur_id:
                self._last_switch_step = step
                self._prev_chosen_id = cur_id
            self._pending_id, self._pending_streak = None, 0
            if detail["action"] in ("avoid", "switch"):
                detail["brake"] = self.contest.brake(step, here, yaw, self._me_vel, chosen["goal_xy"])
            self.tactics.append(dict(detail, step=step, route=chosen["id"], chosen=True, prior=best["id"]))
        elif self._current_choice is not None:
            cur_match = next((c for c in cands if c["id"] == cur_id), None)
            # Keep the current floor route through minor changes in goal labels.
            if cur_match is None and cur_id and cur_id.startswith("flat"):
                flat_cands = [c for c in cands if c["kind"] == "flat"]
                if flat_cands:
                    cur_match = flat_cands[0]
            if cur_match is None:
                switch_reason = "urgent_blocked_or_rejected"
                self._pending_id, self._pending_streak = None, 0
                self._last_switch_step = step
            elif cur_match["id"] == best["id"]:
                chosen = cur_match
                switch_reason = "keep_best"
                self._pending_id, self._pending_streak = None, 0
            else:
                gain = best["score"] - cur_match["score"]
                urgent = (
                    self.role == "evader"
                    and cur_match["min_margin"] < 0.25
                    and best["min_margin"] > cur_match["min_margin"] + 0.15
                )
                if urgent:
                    switch_reason = f"urgent_margin({cur_match['min_margin']:+.2f}->{best['min_margin']:+.2f})"
                    self._prev_chosen_id = cur_id
                    self._pending_id, self._pending_streak = None, 0
                    self._last_switch_step = step
                elif gain >= (
                    0.12
                    if (self.role == "chaser" and best["kind"] == "flat" and cur_match["kind"] == "flat")
                    else self.SWITCH_MARGIN_S
                ):
                    if self._pending_id == best["id"]:
                        self._pending_streak += 1
                    else:
                        self._pending_id = best["id"]
                        self._pending_streak = 1
                    is_flipback = (best["id"] == self._prev_chosen_id) and (step - self._last_switch_step) < 75
                    fast_chaser_sw = self.role == "chaser" and (
                        (best["kind"] == "flat" and cur_match["kind"] == "flat")
                        or (best["kind"] == "skill" and gain >= 1.80)
                    )
                    req_streak = 1 if fast_chaser_sw else self.SWITCH_STREAK
                    req_cd = 25 if req_streak == 1 else 50
                    if (
                        self._pending_streak >= req_streak
                        and (step - self._last_switch_step) >= req_cd
                        and not is_flipback
                    ):
                        switch_reason = f"hysteresis_switch(+{gain:.2f}s)"
                        self._prev_chosen_id = cur_id
                        self._pending_id, self._pending_streak = None, 0
                        self._last_switch_step = step
                    else:
                        chosen = cur_match
                        switch_reason = f"hold_hysteresis({self._pending_streak}/{self.SWITCH_STREAK})"
                else:
                    chosen = cur_match
                    switch_reason = f"keep_within_margin({gain:+.2f}s)"
                    self._pending_id, self._pending_streak = None, 0
        else:
            self._last_switch_step = step

        self._apply_choice(chosen, here)
        self.decisions.append(
            {
                "step": step,
                "time_s": round(step * 0.02, 2),
                "role": self.role,
                "state": self.state,
                "me": np.round(here, 2).tolist(),
                "other": np.round(other, 2).tolist(),
                "chosen_id": chosen["id"],
                "next_hop": np.round(chosen["next_hop"], 2).tolist(),
                "t_self_p90": round(float(chosen["t_self_p90"]), 2),
                "t_opp_p10": round(float(chosen["t_opp_p10"]), 2),
                "margin_s": round(float(chosen["min_margin"]), 3),
                "switch_reason": switch_reason,
                "plan_us": round(plan_us, 1),
                "n_cands": len(cands),
                "candidates": [
                    {
                        "id": c["id"],
                        "score": round(float(c["score"]), 2),
                        "margin": round(float(c["min_margin"]), 2),
                    }
                    for c in cands[:6]
                ],
                "rejected": rejected[:6],
            }
        )

    def _south_turn(self, pose, here):
        """Use the centre of the strip and leave enough space to turn at either stay."""
        x, y = here
        vx, vy = self._me_vel
        goal = np.clip(self.target[0], -2.22, 2.25)
        direction = np.sign(goal - x)
        # A short look-ahead returns a runner near the beam to open floor.
        dx = direction * min(1.42 if y < -4.48 else 0.76, abs(goal - x))
        dy = -4.86 - y - 0.25 * vy
        err = math.remainder(math.atan2(dy, dx) - pose[3], math.tau)
        turn = float(np.clip(2.5 * err, -1.76, 1.76))
        v = 1.81 if abs(err) < 0.42 else (0.93 if abs(err) < 0.89 else 0.0)
        if pose[4] < 0.945 or pose[2] < 0.67:
            return (0.0, 0.0, 0.0), 0.76, False
        coast = x + 0.77 * vx
        if abs(coast) > 2.27 and x * vx > 0:
            v = min(v, 0.55 if abs(vx) < 0.6 else 0.0)
        if y > -4.42 and math.sin(pose[3]) > 0.17:
            v = -0.33
        if y < -5.27 and math.sin(pose[3]) < -0.21:
            v = -0.32
        if abs(err) > 1.95 and abs(vx) > 0.53:
            turn = math.copysign(1.67, math.cos(pose[3]) * (-4.85 - y))
        return (v, 0.0, turn), 0.76, False

    def _east_turn(self, pose, here):
        """Brake before the sloping brace. Leave space to turn back to the bench or run across."""
        x, y = here
        goal = np.maximum(self.target, [4.35, -4.55])
        if y > -3.48 and goal[1] < -3.65:
            goal = np.array([5.18, -3.98])
        elif y < -3.48 and goal[1] > -3.3 and x < 4.92:
            goal = np.array([5.25, -3.80])
        if math.dist(goal, here) < 0.68:
            goal = np.array([5.22, -2.75]) if y < -3.6 else np.array([4.56, -4.50])
        self.target = goal
        cmd, h, jump = walk(pose, goal, floor=self.routes.floor, bounds=self.routes.bounds, vel_xy=self._me_vel)
        coast = here + 0.72 * self._me_vel
        near = coast[0] < 4.18 or coast[1] < -4.85
        speed = min(cmd[0], 1.48 if y > -3.3 else 1.20)
        if near and (self._me_vel[0] < -0.22 or self._me_vel[1] < -0.22):
            speed = min(0.0, speed)
        return (speed, cmd[1], cmd[2]), h, jump

    def _take_corner(self, step, pose, other, *, settled=False):
        if "brace-west" not in self.routes.special or self.active.name != "bench-south":
            return False
        x, y, z, yaw, up = pose
        on_line = 5.04 < x < 5.57 and -2.76 < y < -2.32
        # A wide exit must finish braking before starting the approach.
        wide = settled and self.role == "chaser" and 5.55 < x < 5.78 and -3.06 < y < -2.44
        if not ((on_line or wide) and -2.08 < yaw < -0.64 and z >= 0.7 and up >= 0.95):
            return False
        # The nearest alternative for a pursuer is to follow through the bench.
        # The sloping tube connects the two southern corridors on the far side.
        ox, oy = other
        west = self.routes.special["brace-west"]
        exit_gap = math.dist(west.lane.end, other)
        blocked = exit_gap < 2.27 or (ox > 3.36 and oy < -2.62)
        if self.role == "chaser":
            take = ox < 3.4 and oy < -3.91
            # Start squaring up when the rival reaches the mark, even before they land.
            # A quick follower can arrive while the evader is still lining up the jump.
            gap = math.dist(other, west.lane.start)
            predicted = other + 0.45 * self.tracker.vel
            at_mark = gap < 0.44 or (gap < 0.80 and math.dist(predicted, west.lane.start) < 0.48)
            entering = oy < -4.20 and ox < west.lane.start[0] and self.tracker.vel[0] < -0.15
            take = take or entering or (at_mark and self.tracker.vel[0] < 0.20)
            if step < self.south_until and step >= self._banned_lanes.get(west.name, 0):
                # Cover the return through the gate only while that threat remains visible.
                take = take or (abs(ox - west.lane.end[0]) < 0.68 and oy < -0.95)
        else:
            take = not blocked and (ox > 3.82 or oy > 1.12) and step < 1310
        self.tactics.append(
            {"step": step, "route": "brace-west", "chosen": bool(take), "exit_distance": round(exit_gap, 3)}
        )
        return take

    def _follow_corner(self, step, pose, speed, other):
        route = self.routes.special[getattr(self.corner, "route", "brace-west")]
        cmd = self.corner.approach(pose, speed)
        if route.name == "far-west" and cmd is None and other[0] > -3.62:
            cmd = recover(route.lane)
        retreat = route.name == "far-west" and (other[0] > -0.92 or other[1] > -1.12)
        if retreat or self.corner.time > 321 or (self.role == "evader" and math.dist(other, route.lane.end) < 1.47):
            self.corner = None
            self.next = step + 1
            self.state = "IDLE"
            return recover(route.lane)
        if cmd is not None:
            return cmd
        self.corner = None
        self.shortcut.commit(self, route, step, 0.0)
        return self.shortcut.command(self, step, pose, speed, other)

    def _protect_turn(self, step, here, pose):
        """Budget the lateral drift of running turns before a post, tray or line."""
        vx, vy = self._me_vel
        x, y = here
        yaw = pose[3]
        if self.contest:
            # Finish the reversal down the western aisle before drifting towards the edge.
            if (
                self.contest.returning
                and x < 1.10 - self.routes.bounds[0]
                and y > self.routes.bounds[1] - 1.85
                and math.sin(yaw) < -0.68
                and vx < -0.18
            ):
                turn = math.remainder(-math.pi / 2 - yaw, math.tau)
                return (0.23, 0.22, float(np.clip(1.65 * turn + 0.55, -0.52, 1.72))), 0.76, False
            # A turn across the upper sideline needs room for one more stride.
            gap = self.routes.bounds[1] - y
            if (
                x > self.routes.bounds[0] - 1.0
                and 0.0 < gap < 1.15
                and vy > 0.60
                and gap - 0.70 * vy < 0.26
                and math.sin(yaw) > 0.45
            ):
                return (-0.55, 0.20, 1.35), 0.76, False
            return self.contest.free_turn(step, here, yaw)
        if vx < 1.35 or vy > -0.38:
            return None
        tray = self.routes.floor.parts.get("rt_top")
        if tray is not None:
            x0, y0 = tray[0][0], tray[1][1]
            dt = (x0 - x) / vx
            if 0.12 < dt < 0.80 and y > y0 and y + dt * vy < y0 + 0.38:
                return (-0.32, 0.42, 2.04), 0.76, False
        return None

    def _cut_south(self, step, pose, here, other):
        """Reach the south gate via bench and brace when the ground graph points away."""
        bridge = self.routes.special.get("brace-west")
        if bridge is None or step < self._banned_lanes.get(bridge.name, 0):
            return
        finish = np.asarray(bridge.lane.end)
        # The rival is still moving through the far approach, not heading back here.
        if abs(other[1] - finish[1]) > 0.70 or abs(other[0] - finish[0]) > 1.28 or self.tracker.vel[0] > 0.38:
            return
        for _, _, c in self.routes.crossing_items:
            if c.name != "bench-south" or step < self._banned_lanes.get(c.name, 0):
                continue
            mark = np.asarray(c.lane.start)
            distance = here[1] - mark[1]
            if not (
                1.15 < distance < 2.65
                and abs(here[0] - mark[0]) < 0.48
                and self._me_vel[1] < -0.55
                and math.sin(pose[3]) < -0.8
                and self.routes.chord_room(here, mark) > 0.29
            ):
                return
            # Allow for the run in, both measured crossings, the turn and a landing stride.
            estimate = distance / 1.50 + c.p90_s + 2.10 + bridge.p90_s + 0.65
            a, b = self.routes.nearest(here), self.routes.nearest(finish)
            if estimate >= min(30.0 - step * 0.02, self.routes.cost[a, b] - 0.6):
                return
            self.approach = c
            self.target = mark
            self.state = "APPROACH"
            # Let the measured approach align. Reconsider the second crossing on exit.
            self.next = step + 95
            self.south_until = step + 320
            self.tactics.append(dict(step=step, route=c.name, action="cut_south", chosen=True))
            return

    def _follow_under(self, step, pose, here, other):
        """Pass a sprint to the measured approach before the runner disappears under the bench."""
        if here[0] < 4.40 or other[0] < 4.40:
            return
        for _, _, c in self.routes.crossing_items:
            lane = c.lane
            if lane.board != "bn_top" or step < self._banned_lanes.get(c.name, 0):
                continue
            forward = lane.direction
            mark = np.asarray(lane.start)
            remaining = (mark - here) @ forward
            advance = (other - mark) @ forward
            if (
                0.0 < remaining < 2.25
                and abs(here[0] - mark[0]) < 0.48
                and abs(other[0] - mark[0]) < 0.48
                and -0.08 < advance < lane.length
                and self.tracker.vel @ forward > 0.35
                and self._me_vel @ forward > 0.50
                and math.sin(pose[3]) * forward[1] > 0.80
                and self.routes.chord_room(here, mark) > 0.29
            ):
                self.approach = c
                self.target = mark
                self.state = "APPROACH"
                self.tactics.append(dict(step=step, route=c.name, action="follow_under", chosen=True))
                return

    def _finish(self, step, here, other, pose):
        """Aim through a reachable cut, with a short arm extension only inside braking range."""
        if self.role != "chaser":
            return None
        gap = math.dist(here, other)
        if gap > 4.5 or self.routes.chord_room(here, other) < 0.29:
            return None

        if step - self._lead_at >= 5:
            self._lead_at = step
            future, _risk = self.routes.forecast.predict(
                self.role, here, other, pose[3], self._me_vel, self.tracker.history
            )
            # Long enough to intercept a fast evader, short enough to follow a sudden reversal.
            dist = np.linalg.norm(future - here, axis=1)
            times = np.array([0.3, 0.8, 1.6, 2.6, 4.0])
            k = int(np.argmax(dist <= 0.38 + 2.25 * times))
            if not k and dist[0] > 1.06:
                k = 3
            k = min(k, 1 if gap < 1.0 else (2 if gap < 2.5 else 3))
            self._lead = other
            for i in range(k, -1, -1):
                aim = future[i].copy()
                # Hold the inside of a bend when the rival is running along a line.
                pad = min(0.83, 0.36 + 0.14 * gap)
                aim = np.clip(aim, -6.0 + pad, 6.0 - pad)
                if self.routes.chord_room(here, aim) >= 0.36 and self.routes.chord_room(other, aim) >= 0.26:
                    self._lead = aim
                    break

        point = self._lead if gap > 0.70 else other + 0.14 * self.tracker.vel
        if gap < 1.10:
            point = 0.5 * (point + other + 0.15 * self.tracker.vel)
        self.target = point
        outward = np.sign(here) * self._me_vel
        reserve = np.min(6.025 - np.abs(here) - 0.78 * np.maximum(0.0, outward))
        if gap < 1.08 and reserve > 0.68 and pose[4] > 0.965 and pose[2] > 0.67:
            dx, dy = other - here + 0.14 * (self.tracker.vel - self._me_vel)
            c, s = math.cos(pose[3]), math.sin(pose[3])
            x, y = dx * c + dy * s, dy * c - dx * s
            if x > 0.10 and abs(y) < 0.57:
                self.control.reach_xy = x, y
        command = walk(pose, point, floor=self.routes.floor, bounds=self.routes.bounds, vel_xy=self._me_vel)
        if reserve < 0.20 and max(outward) > 0.85:
            # The straight gait carries momentum into the turn. Brake on the
            # outward axis before pivoting, particularly at converging sidelines.
            axis = int(np.argmin(6.025 - np.abs(here) - 0.78 * np.maximum(outward, 0.0)))
            forward = (math.cos(pose[3]), math.sin(pose[3]))[axis]
            brake = -0.64 if forward * np.sign(here[axis]) > 0.50 and outward[axis] > 0.85 else 0.0
            return (brake, 0.0, 0.0), 0.76, False
        return command

    def command(self, step, pose, speed, other):
        self.control.reach_xy = None
        if self.contest is not None and step % 5 == 0:
            self.contest.observe(step, pose, other)
        if step == 0 or self.shortcut.run_up or self.active and self.active.name in self.routes.special:
            t0 = perf_counter_ns()
            self.tracker.observe(step, np.asarray(other))
            action = self.shortcut.command(self, step, pose, speed, np.asarray(other))
            if step in (0, 46):
                self.plan_times_us.append((perf_counter_ns() - t0) / 1000.0)
            if action is not None:
                return action
        here = np.asarray(pose[:2], dtype=np.float64)
        other = np.asarray(other, dtype=np.float64)
        if self._prev_me is not None:
            self._me_vel = 0.6 * self._me_vel + 0.4 * ((here - self._prev_me) / 0.02)
        self._prev_me = here.copy()
        if self._prev_yaw is not None:
            self._yaw_rate = (
                0.6 * self._yaw_rate + 0.4 * abs(math.remainder(float(pose[3]) - self._prev_yaw, math.tau)) / 0.02
            )
        self._prev_yaw = float(pose[3])
        self.tracker.observe(step, other)

        floor = getattr(self.routes, "floor", None)
        bounds = getattr(self.routes, "bounds", (6.0, 6.0))
        cur_line = min(bounds[0] + 0.025 - abs(float(here[0])), bounds[1] + 0.025 - abs(float(here[1])))

        # The target can vanish behind a rail while we are running along a
        # sideline. Budget braking distance before choosing a new waypoint.
        if self.role == "chaser" and not self.active and self.approach is None and cur_line < 1.15:
            heading = math.cos(pose[3]), math.sin(pose[3])
            # In a corner, a turning gait may still slide in the previous direction.
            # Brake and side-step towards open floor before completing the turn.
            margin = np.asarray(bounds) + 0.025 - np.abs(here)
            if max(margin) < 0.82:
                inward = -np.sign(here)
                outward = -self._me_vel * inward
                reserve = margin - 0.73 * outward
                if min(reserve) < 0.27 and max(outward) > 0.38:
                    turn = math.remainder(math.atan2(inward[1], inward[0]) - pose[3], math.tau)
                    ahead = float(np.clip(0.81 * math.cos(turn), -0.38, 0.65))
                    side = float(np.clip(0.73 * math.sin(turn), -0.56, 0.56))
                    return (ahead, side, float(np.clip(2.25 * turn, -1.82, 1.82))), 0.76, False
            for axis in (0, 1):
                edge = bounds[axis] + 0.025 - abs(here[axis])
                side = bounds[1 - axis] + 0.025 - abs(here[1 - axis])
                sign = math.copysign(1.0, here[axis])
                speed_out = sign * self._me_vel[axis]
                if side < 1.15 and speed_out > 0.78 and sign * heading[axis] > 0.57:
                    if edge < 0.61 + 0.77 * speed_out:
                        return (-0.68, 0.0, 0.0), 0.76, False

        if self.role == "chaser" and not self.active and here[1] < -3.97 and -3.25 < here[0] < 3.32:
            # The western pocket is disconnected in the clearance graph. Stay clear of the
            # diagonal until the target has crossed, then jump it from the measured mark.
            western = self.routes.special.get("far-west")
            # Begin braking through a full stride before reaching the post.
            closing = (
                here[0] < -0.28
                and other[0] < -1.14
                and other[1] < -4.08
                and here[0] + 0.83 * self._me_vel[0] < -2.40
            )
            beyond = other[0] < -3.65 and other[1] < -1.34
            if western and (closing or beyond) and self.corner is None:
                self.approach = None
                self.corner = West(western.lane, self._me_vel)
                self.tactics.append({"step": step, "route": "far-west", "chosen": True})
            if self.corner is None and other[0] < -3.22:
                self.target = np.array([-2.24, -4.91])
                return self._south_turn(pose, here)

        if self.corner is not None:
            return self._follow_corner(step, pose, speed, other)

        # Approach a crossing only while its exit stays clear.
        if not self.active:
            if self.approach is None and speed < 0.22:
                self._slow_ticks += 1
            else:
                self._slow_ticks = 0

            # Recheck the opponent at every tick until commitment.
            if self.approach is not None and self.role == "evader":
                ib = self.routes.nearest(self.approach.lane.end)
                t_opp_ex = self.tracker.early_time_p10(other, ib, self.routes)
                if math.dist(other, self.approach.lane.end) < 1.85 or t_opp_ex < self.approach.p90_s + 0.25:
                    self.plan(here, other, pose[3], step=step, speed=speed)
                    self.next = step + agents.DECIDE_EVERY

            if self._slow_ticks >= 18 and self.approach is None and step > 20:
                self._slow_ticks = 0
                need_inward = cur_line < 1.15
                # A safe turn can be slow. Let the planner recheck the return route
                # before switching direction again. The velocity guard in walk stays on.
                if need_inward and self.contest and self.contest.retreat and cur_line > 0.80:
                    g = self.contest.retreat[1]
                    edge = np.min(bounds - np.abs(here + self._me_vel * 0.65))
                    if self.routes.line_dist[g] >= 0.95 and edge > 0.78:
                        need_inward = False
                self.plan(here, other, pose[3], step=step, speed=speed, force_inward=need_inward)
                self.next = step + agents.DECIDE_EVERY
            elif step >= self.next:
                self.plan(here, other, pose[3], step=step, speed=speed)
                self.next = step + agents.DECIDE_EVERY

            if self.role == "chaser" and self.approach is None:
                self._follow_under(step, pose, here, other)
                if self.approach is None and here[0] > 4.4 and 1.7 < here[1] < 3.4:
                    self._cut_south(step, pose, here, other)

            if self.target is None:
                return (0.0, 0.0, 0.0), 0.76, False

            if self.approach is None:
                safe = self._protect_turn(step, here, pose)
                if safe is not None:
                    return safe
                # The left tray and the table form a 1.5 m aisle. Keep the
                # stopping point inside the aisle when cutting west at speed.
                if (
                    self.role == "chaser"
                    and -2.08 < here[0] < -0.52
                    and -0.67 < here[1] < 0.69
                    and other[0] < -2.02
                    and self._me_vel[0] < -0.42
                    and self._me_vel[1] > 0.54
                    and here[1] + 0.54 * self._me_vel[1] > 0.36
                    and 1.57 < pose[3] < 2.98
                ):
                    return (0.0, 0.37, 2.24), 0.76, False
                # At full sprint, turn before the loading bay post enters braking distance.
                if (
                    self.role == "chaser"
                    and 1.2 < here[0] < 1.98
                    and 4.2 < here[1] < 4.67
                    and other[1] > 4.6
                    and math.dist(here, other) < 0.78
                ):
                    vx, vy = self._me_vel
                    if vx > 2.03 and vy < -0.43 and here[1] + (3.05 - here[0]) * vy / vx < 4.52:
                        return (0.0, 0.39, 1.9), 0.76, False
                intercept = self._finish(step, here, other, pose)
                if intercept is not None:
                    return intercept
                stop_mode = bool(self._current_choice and self._current_choice.get("stop_at_goal"))
                if self._current_choice is not None and self._current_choice["kind"] == "flat" and not stop_mode:
                    goal = self._current_choice["goal_xy"]
                    if (step % 5 == 0 or math.dist(here, self.target) < 0.75) and math.dist(here, goal) > 0.35:
                        path = self.routes.path(here, goal, flat=True)
                        if path:
                            self.target = self._los_waypoint(here, path)
                if math.dist(here, self.target) < 0.26:
                    if self.role == "chaser":
                        return walk(pose, other, stop=False, floor=floor, bounds=bounds, vel_xy=self._me_vel)
                    self.plan(here, other, pose[3], step=step, speed=speed)
                    self.next = step + agents.DECIDE_EVERY
                    if self.target is None or math.dist(here, self.target) < 0.26:
                        return walk(
                            pose, np.array([0.0, 0.0]), stop=False, floor=floor, bounds=bounds, vel_xy=self._me_vel
                        )
                if here[1] < -3.97 and -3.25 < here[0] < 3.32:
                    if self.contest and step >= self._banned_lanes.get("right-north", 0):
                        action = self.contest.prepare_exit(pose, other, self._me_vel, self.tracker)
                        if action is not None:
                            if not self.contest.lining:
                                self.tactics.append(dict(action="line", step=step, route="right-north", chosen=True))
                            self.contest.lining = True
                            return action
                        self.contest.lining = False
                    return self._south_turn(pose, here)
                if here[0] > 3.42 and here[1] < -2.1 and self.role == "evader":
                    return self._east_turn(pose, here)
                if (
                    self.contest is not None
                    and step < self.contest.braking_until
                    and self._current_choice is not None
                    and self._current_choice["id"] == "flat_release"
                    and cur_line > 0.75
                ):
                    return (-0.24, 0.0, self.contest.turn_rate), 0.76, False
                if self.contest is not None:
                    point = self.contest.disguise(here, other, self.target)
                    if point is not None:
                        if not self.contest.shown:
                            self.tactics.append(dict(action="shade", step=step, route="west", chosen=True))
                            self.contest.shown = True
                        return walk(pose, point, stop=False, floor=floor, bounds=bounds, vel_xy=self._me_vel)
                return walk(pose, self.target, stop=stop_mode, floor=floor, bounds=bounds, vel_xy=self._me_vel)

            # Brake before the mark and settle in the measured entry region.
            lane_app = self.approach.lane
            if self._approach_lane_name != self.approach.name:
                self._approach_lane_name = self.approach.name
                self._approach_ticks = 0
                self._approach_slow = 0
                self._align_settled = 0
                self._passed_runway = False
                self._in_align = False

            start_xy = np.asarray(lane_app.start, dtype=np.float64)
            forward = np.asarray(lane_app.direction, dtype=np.float64)
            left_vec = np.array([-forward[1], forward[0]], dtype=np.float64)
            rel = here - start_xy
            along = float(rel @ forward)
            lat_err = float(rel @ left_vec)
            v_along = float(self._me_vel @ forward)
            d_entry = math.dist(here, start_xy)
            error = math.remainder(math.atan2(forward[1], forward[0]) - pose[3], math.tau)
            kind = lane_app.kind

            # Leave room for the drift of a standing turn.
            if cur_line < 0.64 and kind == "duck" and d_entry > 0.25:
                a = int(np.argmax(np.abs(here)))
                out = math.copysign(1.0, here[a])
                face = out * (math.cos(pose[3]), math.sin(pose[3]))[a]
                if face > 0.26 or out * self._me_vel[a] > 0.12:
                    steer_to = math.remainder(
                        math.atan2(start_xy[1] - pose[1], start_xy[0] - pose[0]) - pose[3], math.tau
                    )
                    return (
                        (-0.47 if face > 0.34 else 0.0, 0.0, float(np.clip(2.4 * steer_to, -1.78, 1.78))),
                        0.76,
                        False,
                    )

            # Give up a blocked approach before we stall.
            if d_entry <= 0.95:
                self._approach_ticks += 1
            else:
                self._approach_ticks = 0
            if speed < 0.15 and self._align_settled == 0:
                self._approach_slow += 1
            else:
                self._approach_slow = 0
            near = d_entry < 0.65 and abs(error) < 1.25
            slow_lim = 95 if (kind == "step" and d_entry < 0.45) else 90
            if self._approach_slow >= slow_lim or self._approach_ticks >= (300 if near else 210):
                self._banned_lanes[self.approach.name] = step + 220
                self._approach_slow = 0
                self._approach_ticks = 0
                self._approach_lane_name = None
                self.approach = None
                self.plan(here, other, pose[3], step=step, speed=speed)
                self.next = step + agents.DECIDE_EVERY
                if self.approach is None and self.target is not None:
                    return walk(pose, self.target, stop=False, floor=floor, bounds=bounds, vel_xy=self._me_vel)
                return (0.0, 0.0, 0.0), 0.76, False

            self._passed_runway = True

            ready_to_commit = False
            if step == 0 and d_entry <= 0.22 and abs(error) <= 0.24:
                ready_to_commit = True
            elif kind == "duck":
                if (-0.28 <= along <= 0.24) and abs(lat_err) <= 0.13 and abs(error) <= 0.24 and v_along >= -0.05:
                    ready_to_commit = True
            elif kind == "roll":
                v_lat = abs(float(np.dot(self._me_vel, left_vec)))
                if (
                    (-0.18 <= along <= 0.14)
                    and abs(lat_err) <= 0.09
                    and abs(error) <= 0.12
                    and v_along >= -0.05
                    and speed <= 0.25
                    and v_lat <= 0.12
                ):
                    ready_to_commit = True

            # A southbound duck has less than a metre to stop after the exit.
            if kind == "duck" and lane_app.end[1] < -4.9 and speed > 0.24:
                ready_to_commit = False

            # A returning runner may still have lateral momentum from a tight U-turn.
            if kind == "duck" and lane_app.board == "bn_top":
                slide = abs(float(self._me_vel @ left_vec))
                settled = (
                    v_along < 0.76
                    and slide < 0.20
                    and self._yaw_rate < 0.75
                    and pose[4] > 0.989
                    and pose[2] > 0.705
                )
                if self.role == "evader" and forward[1] > 0.0:
                    # A fast crouch needs a short approach to reach the far side.
                    settled &= along > -0.058 or speed < 0.39
                # Keep facing through the bench. Side-step onto the centreline instead of spinning in place.
                if (
                    (
                        (self.role == "evader" and forward[1] > 0)
                        or (
                            self.role == "chaser"
                            and forward[1] < 0
                            and self._approach_ticks > 75
                            and lat_err < -0.12
                        )
                    )
                    and -0.89 < along < 0.34
                    and abs(error) < 0.48
                    and 0.084 < abs(lat_err) < 0.48
                    and not ready_to_commit
                ):
                    side = float(np.clip(-1.8 * lat_err, -0.42, 0.42))
                    ahead = float(np.clip(-1.7 * (along + 0.09) - 0.25 * v_along, -0.30, 0.73))
                    turn = float(np.clip(2.8 * error, -1.2, 1.2))
                    return (ahead, side, turn), 0.76, False
                if not settled and d_entry < 0.45 and abs(error) < 0.41:
                    self._align_settled = 0
                    return (0.0, 0.0, 0.0), 0.76, False
                ready_to_commit &= settled and abs(error) <= 0.16
                # Bleed speed on the entry straight and aim ahead of the mark.
                if (
                    -3.55 <= along < -0.25
                    and abs(lat_err) < 0.58
                    and abs(error) < 0.55
                    and self.routes.chord_room(here, start_xy) > 0.29
                ):
                    target = start_xy + max(0.0, 1.42 + along) * forward
                    if forward[1] < 0.0:
                        target[0] += 0.067
                    yaw_ref = math.atan2(target[1] - pose[1], target[0] - pose[0])
                    turn = float(np.clip(2.95 * math.remainder(yaw_ref - pose[3], math.tau), -1.28, 1.28))
                    ahead = 2.70 if along < -1.67 else (1.15 if along < -1.25 else 0.59)
                    if v_along > 1.22 and along > -1.18:
                        ahead = 0.0
                    return (ahead, 0.0, turn), 0.76, False

            if not ready_to_commit:
                if kind == "step":
                    if lane_app.direction[1] < 0:
                        # Allow for lateral drift during the turn onto the deck.
                        dock_pt = np.array([3.42, float(start_xy[1]) + 0.11], dtype=np.float64)
                        in_box = (-0.24 <= along <= 0.015) and (-0.16 <= lat_err <= 0.14)
                        stay_box = (-0.30 <= along <= 0.14) and (-0.25 <= lat_err <= 0.20)
                    else:
                        if float(here[0]) < 2.95 and float(here[1]) < -2.02:
                            dock_pt = np.array([3.14, -2.02], dtype=np.float64)
                        else:
                            dock_pt = np.array([3.32, -2.07], dtype=np.float64)
                        in_box = (-0.08 <= along <= 0.10) and (-0.06 <= lat_err <= 0.14)
                        stay_box = (-0.16 <= along <= 0.16) and (-0.14 <= lat_err <= 0.22)
                elif kind == "roll":
                    in_box = (-0.18 <= along <= 0.14) and (abs(lat_err) <= 0.095)
                    stay_box = (-0.24 <= along <= 0.18) and (abs(lat_err) <= 0.13)
                    dock_pt = start_xy
                else:
                    in_box = (-0.26 <= along <= 0.22) and (abs(lat_err) <= 0.13)
                    stay_box = (-0.32 <= along <= 0.26) and (abs(lat_err) <= 0.18)
                    dock_pt = start_xy

                if in_box:
                    self._in_align = True
                elif not stay_box:
                    self._in_align = False

                if not self._in_align:
                    self._align_settled = 0
                    # Gentle reverse micro-step if overshot forward beyond box while roughly aligned
                    if along > 0.035 and abs(lat_err) <= 0.26 and abs(error) <= 0.65:
                        return (-0.45, 0.0, float(np.clip(2.0 * error, -1.0, 1.0))), 0.76, False
                    d_mk = math.dist(here, dock_pt)
                    brake_handoff = max(1.45, 0.65 * speed + 0.25)
                    if d_mk > brake_handoff:
                        path = self.routes.path(here, dock_pt, flat=True)
                        wp = self._los_waypoint(here, path) if path else dock_pt
                        return walk(
                            pose,
                            wp,
                            stop=False,
                            floor=floor,
                            bounds=bounds,
                            vel_xy=self._me_vel,
                            approaching_lane=(d_mk < 3.80),
                        )
                    ang = math.remainder(math.atan2(dock_pt[1] - pose[1], dock_pt[0] - pose[0]) - pose[3], math.tau)
                    v_to = float(np.dot(self._me_vel, (dock_pt - here) / max(d_mk, 1e-6)))
                    stop_k = 0.64 if kind == "step" else 0.56
                    stop_b = 0.05 if kind == "step" else 0.03
                    if v_to > 0.16 and d_mk <= stop_k * v_to + stop_b:
                        wz = float(np.clip(2.4 * error, -1.6, 1.6)) if (d_mk < 0.35 and speed < 0.45) else 0.0
                        return (0.0, 0.0, wz), 0.76, False
                    if abs(ang) > 0.50:
                        if speed > 0.32:
                            return (0.0, 0.0, 0.0), 0.76, False
                        vx_p = (
                            -0.22 if (kind == "step" and along < -0.02 and d_mk < 0.55 and abs(ang) > 0.75) else 0.0
                        )
                        wz = float(np.clip(2.6 * ang, -2.0, 2.0))
                        return (vx_p, 0.0, wz), 0.76, False
                    ah = float(np.clip(1.25 * (d_mk - 0.15 * max(0.0, v_to)), 0.50, 1.20))
                    if d_mk < 0.60:
                        ah = min(ah, 0.62)
                    if cur_line < 0.48:
                        return walk(
                            pose,
                            dock_pt,
                            stop=True,
                            floor=floor,
                            bounds=bounds,
                            vel_xy=self._me_vel,
                            approaching_lane=True,
                        )
                    return (ah, 0.0, float(np.clip(2.5 * ang, -1.8, 1.8))), 0.76, False

                self.state = "ALIGN"
                yaw_tol = 0.085 if kind == "step" else (0.14 if kind == "roll" else 0.22)
                settle_req = 16 if kind == "step" else 2
                if speed > 0.30:
                    self._align_settled = 0
                    return (0.0, 0.0, 0.0), 0.76, False
                if abs(error) > yaw_tol:
                    self._align_settled = 0
                    wz = float(np.clip(2.8 * error, -2.0, 2.0))
                    vx_c = -0.24 if (kind == "step" and abs(error) > 0.14) else 0.0
                    return (vx_c, 0.0, wz), 0.76, False
                if kind == "step" and lane_app.direction[1] < 0:
                    if along > 0.015:
                        self._align_settled = 0
                        return (-0.42, 0.0, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                    if along < -0.07:
                        self._align_settled = 0
                        return (0.42, 0.0, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                    if lat_err > -0.015:
                        self._align_settled = 0
                        return (0.0, -0.32, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                    if lat_err < -0.105:
                        self._align_settled = 0
                        return (0.0, 0.32, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                elif kind == "step" and lane_app.direction[1] > 0:
                    # Use the measured entry limits on this side of the deck.
                    if along > 0.08:
                        self._align_settled = 0
                        return (-0.42, 0.0, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                    if along < -0.04:
                        self._align_settled = 0
                        return (0.42, 0.0, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                    if lat_err < -0.04:
                        self._align_settled = 0
                        return (0.0, 0.32, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                    if lat_err > 0.10:
                        self._align_settled = 0
                        return (0.0, -0.32, float(np.clip(2.0 * error, -0.8, 0.8))), 0.76, False
                if speed > (0.078 if kind == "step" else 0.24) or (kind == "step" and self._yaw_rate > 0.21):
                    self._align_settled = 0
                    return (0.0, 0.0, 0.0), 0.76, False
                if step > 0 and self._align_settled < settle_req:
                    self._align_settled += 1
                    return (0.0, 0.0, 0.0), 0.76, False
                ready_to_commit = True

            # A turn off the brace can leave sideways speed even after the feet line up.
            # Keep the projected entry inside the measured 18 cm lateral range.
            if kind == "duck" and lane_app.start[1] < -4.9:
                lateral = lat_err + 0.50 * (self._me_vel @ left_vec)
                if abs(lateral) > 0.18:
                    self._align_settled = 0
                    side = float(np.clip(-1.8 * lateral, -0.40, 0.40))
                    turn = float(np.clip(2.5 * error, -1.20, 1.20))
                    return (0.0, side, turn), 0.76, False

            self._align_settled = 0
            self._approach_slow = 0
            self._approach_ticks = 0
            self._approach_lane_name = None
            self._passed_runway = False
            self._in_align = False

            # Check the exit once more before take-off.
            if self.role == "evader":
                d_ex = math.dist(other, self.approach.lane.end)
                blocked = d_ex < 1.9
                if not blocked:
                    ib = self.routes.nearest(self.approach.lane.end)
                    buf_s = 1.45 if kind == "duck" else 0.65
                    blocked = (
                        self.tracker.early_time_p10(other, ib, self.routes) - (self.approach.p90_s + buf_s)
                    ) < 0.10
                if blocked:
                    self.plan(here, other, pose[3], step=step, speed=speed)
                    self.next = step + agents.DECIDE_EVERY
                    if self.approach is None and self.target is not None:
                        return walk(pose, self.target, stop=False, floor=floor, bounds=bounds, vel_xy=self._me_vel)
                    return (0.0, 0.0, 0.0), 0.76, False

            self.active, self.landed = self.approach, None
            self.state = "COMMITTED"
            self._post_choice = None
            self.control.roll_t = 0.0
            self.log.append({"lane": self.active.name, "start": step, "arrival": None, "recovered": False})

        lane = self.active.lane
        if self.landed is None:
            elapsed_act = step - self.log[-1]["start"]
            step_stuck_flat = (
                lane.kind == "step"
                and elapsed_act >= 180
                and pose[2] >= 0.65
                and pose[2] < 0.82
                and pose[4] >= 0.85
                and abs(float((here - np.asarray(lane.start)) @ np.array([-lane.direction[1], lane.direction[0]])))
                > 0.35
            )
            if elapsed_act >= 450 or step_stuck_flat:
                self._banned_lanes[self.active.name] = step + 250
                self.active, self.approach, self.next, self.state = None, None, step + 1, "IDLE"
                return recover(lane)
            if (here - lane.start) @ lane.direction < lane.length or pose[2] < 0.65 or self.control.mode != "loco":
                return steer(self.control, lane, pose, speed)
            self.landed = self.log[-1]["arrival"] = step
            self.state = "RECOVER"

        if step >= self.next:
            self.plan(here, other, pose[3], step=step, speed=speed, in_recovery=True)
            self.next = step + agents.DECIDE_EVERY
        rec_ticks = step - self.landed
        # A chaser can leave the bench too wide for the immediate turn.
        # Recheck at walking speed so a direct sprint never runs through the brace.
        late = (
            rec_ticks > 30
            and self.role == "chaser"
            and self.active.name == "bench-south"
            and here[0] > 5.55
            and self.control.mode == "loco"
            and speed <= 0.24
            and pose[4] >= 0.96
        )
        if (rec_ticks == 30 or late) and self._take_corner(step, pose, other, settled=late):
            self.log[-1]["recovered"] = True
            self.active = self.approach = self.landed = None
            self._post_choice = self._current_choice = None
            self.corner = Corner()
            self.state = "APPROACH"
            return self._follow_corner(step, pose, speed, other)
        if lane.board == "bn_top" and here[0] > 5.43 and self._me_vel[0] > 0.22:
            return (-0.37, 0.0, -1.15 if lane.direction[1] < 0 else 1.15), 0.76, False
        south_duck = lane.kind == "duck" and lane.direction[1] < 0
        min_rec = 36 if lane.kind == "step" else (68 if lane.kind == "roll" else (30 if south_duck else 20))
        spd_cap = 0.28 if lane.kind == "step" else (0.20 if lane.kind == "roll" else (0.24 if south_duck else 0.55))
        upright_stable = pose[2] >= 0.69 and pose[4] >= 0.96 and speed <= spd_cap and self.control.mode == "loco"
        if (rec_ticks >= min_rec and upright_stable) or rec_ticks >= 72:
            self.log[-1]["recovered"] = bool(
                pose[2] >= 0.65 and pose[4] >= 0.85 and (here - lane.start) @ lane.direction >= lane.length - 0.20
            )
            self.active = None
            self.approach = None
            self.state = "CONTINUE"
            if self._post_choice is not None:
                self._apply_choice(self._post_choice, here)
                self._post_choice = None
                self.next = step + agents.DECIDE_EVERY
            else:
                self.next = step + 1
            if self.approach is None and self.target is not None:
                return walk(pose, self.target, stop=False, floor=floor, bounds=bounds, vel_xy=self._me_vel)
        return recover(lane)
