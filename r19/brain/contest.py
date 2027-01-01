"""Reconsider an escape while a pursuer can still choose between cuts."""

import math

import numpy as np


def unit(v):
    return v / max(0.1, math.hypot(*v))


class Contest:
    """Work only with the map, the two visible positions and their histories."""

    skills = True
    probe = False
    lure = False
    corner = True

    def __init__(self, routes):
        self.r = routes
        self.race = routes.cost.copy()
        self.lines = []
        self.lanes = {c.name: c.lane for _, _, c in routes.crossing_items}
        self.lining = self.shown = False
        self.standing = True
        self.anchor = None
        self.since = self.unstick = 0
        self.entered = {}
        self.previous = None
        self.velocity = np.zeros(2)
        self.seen = set()
        self.crossing = None
        self.pending = self.retreat = self.fork = None
        self.cooldown = self.arc_until = -1
        self.bend_out = False
        self.braking_until = -1
        self.turn_rate = 0.0
        self.west = -500
        self.returning = False
        self.posts = [
            (lo[:2] + hi[:2]) * 0.5
            for lo, hi in routes.floor.parts.values()
            if lo[2] < 0.15 and hi[2] > 0.45 and max(hi[:2] - lo[:2]) < 0.15
        ]
        for c in [c for _, _, c in routes.crossing_items] + list(routes.special.values()):
            lane = c.lane
            a, b = routes.nearest(lane.start), routes.nearest(lane.end)
            self.lines.append((c, b, np.array(lane.start), lane.direction))
            # A palm vault requires its own launch stance. Account for it only on approach.
            if lane.kind == "brace":
                via = self.race[:, a, None] + c.p90_s + 0.85 + self.race[b]
                np.minimum(self.race, via, out=self.race)

    def observe(self, step, pose, xy):
        """Track directed motion inside a lane, even during our own manoeuvre."""
        here = np.array(pose[:2])
        if self.previous is not None:
            self.velocity = (here - self.previous) * 10.0
        self.previous = here
        self.standing = len(pose) < 3 or pose[2] >= 0.70
        if self.anchor is None or math.dist(self.anchor, here) > 0.18:
            self.anchor, self.since = here, step
        self.crossing = None
        if not self.skills:
            return
        for c, b, start, direction in self.lines:
            d = xy - start
            along = float(d @ direction)
            side = abs(d[0] * direction[1] - d[1] * direction[0])
            length = c.lane.length
            if side > 0.60 or not -0.52 < along <= length + 0.48:
                self.entered.pop(c.name, None)
            elif along < 0.20 * length:
                self.entered[c.name] = step
            elif c.name in self.entered and step - self.entered[c.name] < 350:
                if along >= 0.30 * length:
                    self.crossing = (b, c.p90_s * max(0.0, 1.0 - along / length))
                if along >= 0.84 * length:
                    self.seen.add(c.name)

    def arrivals(self, other):
        """Floor only and a rival with the same calibrated crossings as us."""
        r = self.r
        b = r.nearest(other)
        floor = r.flat[b]
        if not self.skills:
            return floor, floor
        fast = self.race[b]
        if self.crossing is not None:
            end, remaining = self.crossing
            fast = np.minimum(fast, remaining + self.race[end])
        for c, end, start, direction in self.lines:
            if c.lane.kind == "palm" and math.dist(other, start) < 0.48:
                fast = np.minimum(fast, c.p90_s + self.race[end])
            elif c.lane.kind == "duck":
                delta = other - start
                progress = delta @ direction
                if -0.4 <= progress < c.lane.length and math.hypot(*(delta - progress * direction)) < 0.49:
                    delay = max(0.0, c.p90_s * (1.0 - progress / c.lane.length) - 0.32)
                    fast = np.minimum(fast, delay + self.race[end])
        return floor, fast

    def blocked_turn(self, here, yaw, velocity, goal):
        """Leave enough room for the outside shoulder before a running reversal."""
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        back = goal - here
        if velocity @ forward <= 1.0 or back @ forward >= -0.85 * math.hypot(*back):
            return 0.0
        side = np.array([-forward[1], forward[0]])
        coast = here + 0.70 * velocity
        shoulder = coast + math.copysign(0.44, back @ side) * side
        if self.r.chord_line_dist(here, coast) <= 0.72:
            return 0.0
        if not any(math.dist(shoulder, post) < 0.32 for post in self.posts):
            return 0.0
        return -math.copysign(1.65, back @ side)

    def brake(self, step, here, yaw, velocity, goal):
        # Start the reversal on the side opposite the post.
        rate = self.blocked_turn(here, yaw, velocity, goal)
        if not rate:
            return False
        self.turn_rate = rate
        self.braking_until = step + 22
        return True

    def bend(self, here, path, velocity, tracker):
        """Lead a close chase around the northeast post on the way to the low bench."""
        if not self.corner or not tracker.history or not self.lines:
            return None
        step, rival = tracker.history[-1]
        centre = np.asarray(self.r.bounds) - 2.0
        dx, dy = here - centre
        if dx <= 0.07 or dy <= 0.25 or self.r.points[path[-1], 1] >= centre[1] - 1.40:
            return None
        if velocity[0] < -0.45 or here[0] <= rival[0] or rival[1] <= centre[1] or math.dist(here, rival) >= 2.80:
            return None
        # Enter the arc from a run. Never join it from a late, nearly stationary turn.
        if step > self.arc_until:
            if dx > 0.75 or velocity[0] < 0.80:
                return None
            self.arc_until = step + 110
        # Leave 68 cm to the boundary. The point is about a metre ahead along the arc.
        theta = math.atan2(dy, dx) - 0.75
        point = centre + 1.32 * np.array([math.cos(theta), math.sin(theta)])
        return point if self.r.chord_room(here, point) >= 0.33 else None

    def responses(self, here, other, tracker, entry, landing):
        """Forecast a short step for a follower, an interceptor, a guard and the motion net."""
        bearing = unit(landing - other)
        toward = unit(here - other)
        forward = unit(entry - other)
        moves = np.array([toward, forward, bearing, unit(tracker.future[1] - other)])
        alignment = moves @ unit(tracker.vel)
        weights = tracker.weights * np.exp(2.2 * min(1.0, tracker.speed) * alignment)
        weights /= weights.sum()
        # Keep a nonzero weight on every mode even after a convincing run.
        weights = 0.8 * weights + 0.05
        return other + 0.80 * moves, weights

    def escape(self, here, other, yaw, speed, tracker, entry, replies=None):
        """Find a different first turn with a second way out and enough time to turn."""
        r, n = self.r, self.r.count
        a, b = r.nearest(here), r.nearest(other)
        back = unit(here - entry)
        me = r.flat[a, :n]
        progress = (r.points[:n] - here) @ back
        if replies is None:
            progress = np.linalg.norm(r.points[:n] - entry, axis=1) - math.dist(here, entry)
        ok = (
            (me >= 1.1)
            & (me < 4.4)
            & (r.line_dist[:n] > 0.85)
            & (r.room[:n] >= 0.42)
            & (progress >= (0.45 if replies is None else 1.45))
            & (r.hub_score[:n] > 0.15)
        )
        g = np.flatnonzero(ok)
        if not len(g):
            return None
        floor, fast = self.arrivals(other)
        chance = 0.90 if self.seen else 0.5
        their = np.minimum(floor[g], 15.0) * (1 - chance) + np.minimum(fast[g], 15.0) * chance
        # Keep the return viable even if the chaser cuts straight back now.
        safe = np.minimum(fast[g], 15.0) - 1.10 * me[g] - 1.2
        grade = np.minimum(their - me[g], 6) + 0.85 * progress[g] + 0.65 * r.hub_score[g]
        for k in np.argsort(-grade)[:6]:
            if safe[k] < 0.35:
                continue
            goal = int(g[k])
            alt = r._flat_route_eval(a, goal, b, here, yaw, speed, other, tracker)
            if not alt["valid"] or alt["min_margin"] < 0.50:
                continue
            # Model the chaser's next turn separately for every possible response.
            if replies is None:
                values = np.array([fast[goal] - alt["t_self_p90"] - 0.60])
            else:
                # A fifth response anticipates the return even before we show the opening.
                reader = other + 0.8 * unit(r.points[goal] - other)
                nodes = [r.nearest(x) for x in (*replies, reader)]
                nodes = [i if r.flat[b, i] <= 1.2 else b for i in nodes]
                table = self.race if self.skills else r.flat
                values = np.minimum(12.0, table[nodes, goal]) - alt["t_self_p90"] - 0.60
                values[-1] = min(values[-1], safe[k])
            if values.min() < 0.20:
                continue
            alt.update(id="flat_release", kind="flat", crossing=None, next_hop=r.points[goal])
            return alt, values
        return None

    def redirect(self, step, here, yaw, speed, other, tracker, plan):
        lane = plan["crossing"].lane
        start, end = np.array(lane.start), np.array(lane.end)
        distance = math.dist(here, start)
        if not (1.65 < distance < 6.1 and (other - start) @ lane.direction > 0.0):
            return None
        if self.crossing or ((other - start) @ tracker.vel > 0.6 and math.dist(other, start) > 3.5):
            return None
        if math.dist(other, end) >= distance or math.dist(other, start) >= distance + 0.60:
            return None
        replies, weights = self.responses(here, other, tracker, start, end)
        turn = self.escape(here, other, yaw, speed, tracker, start, replies)
        if turn is None:
            return None
        alt, values = turn
        # A platform user can cut onto the approach from the far side of the opening.
        # This is an optimistic bound for the rival, never a walkable edge for us.
        reader_point = other + 0.8 * unit(alt["goal_xy"] - other)
        replies = np.vstack((replies, reader_point))
        race = np.linalg.norm(replies - start, axis=1) / 1.55 + 0.72 - plan["checkpoints"][0][1]
        # A reader can redirect toward the alternative. Never count on a free turn.
        reader = 0.25 if self.seen else 0.18
        prior = np.append((1 - reader) * weights, reader)
        recourse = np.maximum(values - 0.65, race)
        advantage = float(prior @ (values - race))
        if advantage < 0.40 or float(values.min()) < float(race.min()) + 0.20:
            return None
        info = {
            "lane": plan["id"],
            "cut": round(float(prior[1:3].sum()), 3),
            "weights": np.round(prior, 3).tolist(),
            "gain": round(advantage, 2),
            "worst": round(float(values.min()), 2),
            "skilled": sorted(self.seen),
        }
        if self.pending is not None:
            when, threat, point, rival = self.pending
            if step - when <= 37 and threat == plan["id"]:
                advanced = math.dist(rival, end) - math.dist(other, end)
                shown = math.dist(point, start) - distance
                if step - when < 18:
                    return plan, dict(info, action="show")
                self.pending = None
                if advanced > 0.24 and shown > 0.14:
                    info.update(advance=round(advanced, 2), shown=round(shown, 2))
                    return self.release(step, alt, dict(info, action="switch"))
                if advanced < -0.20:
                    return None
        # Reserve time for the whole reversal against a straight sprint, including the tag radius.
        back = alt["goal_xy"] - here
        angle = abs(math.remainder(math.atan2(back[1], back[0]) - yaw, math.tau))
        # Keep moving while a distant follower is closing on us, away from the entrance.
        closing = tracker.vel @ unit(here - other)
        approach = tracker.vel @ unit(start - other)
        if (
            distance > 3.8
            and closing > 0.5
            and approach < 0.1
            and self.blocked_turn(here, yaw, self.velocity, alt["goal_xy"])
        ):
            return None
        reset = 0.50 + angle / 1.95 + 0.28
        free = (math.dist(here, other) - 0.65) / 2.35
        if (
            self.probe
            and step >= self.cooldown
            and distance > 3.8
            and free > reset
            and math.dist(other, end) > 2.25
            and recourse.min() > 0.55
            and weights[1:3].sum() > 0.35
            and (end - other) @ tracker.vel > 0.25
        ):
            self.pending = step, plan["id"], here.copy(), other.copy()
            self.cooldown = step + 160
            return plan, dict(info, action="show")
        return self.release(step, alt, dict(info, action="avoid"))

    def release(self, step, alt, info):
        self.retreat = step, alt["goal_idx"]
        self.bend_out = info["action"] in ("avoid", "switch")
        self.pending = None
        return alt, info

    def second_exit(self, step, here, yaw, other, plans):
        """Do not line up for a slow turn at the exact landing of a rival's next jump."""
        best = plans[0]
        if self.fork:
            when, lane = self.fork
            picked = next((p for p in plans if p["id"] == lane), None)
            if step - when < 125 and picked is not None and picked["min_margin"] > 0.25:
                fast = self.arrivals(other)[1]
                if all(fast[i] - t > 0.20 for i, t, *_ in picked["checkpoints"][:2]):
                    return picked, {"action": "follow_branch"}
            self.fork = None
        if best["kind"] != "skill" or math.dist(here, best["goal_xy"]) > 0.55:
            return None
        lane = best["crossing"].lane
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        if lane.kind != "duck" or forward @ lane.direction > 0.65:
            return None
        floor, fast = self.arrivals(other)
        target = best["goal_idx"]
        # If momentum will bring us back behind the mark, finish the ordinary turn.
        if (here - lane.start + 0.30 * self.velocity) @ lane.direction < 0:
            return None
        if fast[target] > 5.2 or floor[target] <= fast[target] + 1.5:
            return None
        for alt in plans[1:]:
            if alt["kind"] != "skill" or alt["min_margin"] < 0.40:
                continue
            if alt["crossing"].lane.direction @ lane.direction < 0.90:
                continue
            delta = alt["goal_xy"] - here
            if not (1.8 < math.hypot(*delta) < 4.5 and unit(delta) @ forward > 0.70):
                continue
            margin = min(float(fast[i]) - t for i, t, *_ in alt["checkpoints"][:2])
            if fast[alt["goal_idx"]] > fast[target] + 0.70 and margin > 0.9:
                self.fork = step, alt["id"]
                return alt, {
                    "action": "branch",
                    "skilled": sorted(self.seen),
                    "margin": round(margin, 2),
                    "threat": round(float(fast[target]), 2),
                }
        return None

    def intercept(self, step, here, yaw, speed, other, tracker, best):
        """Keep the first turn after landing out of an incoming rival's path."""
        floor, fast = self.arrivals(other)
        for node, mine, *_ in best["checkpoints"]:
            if floor[node] < fast[node] + 1.5 or fast[node] > mine + 2.25:
                continue
            target = self.r.points[node]
            turn = self.escape(here, other, yaw, speed, tracker, target)
            if turn is not None:
                alt, _ = turn
                worst = min(fast[i] - t for i, t, *_ in alt["checkpoints"])
                heading = math.atan2(*(alt["goal_xy"] - here)[::-1])
                angle = abs(math.remainder(heading - yaw, math.tau))
                brake = 0.50 + angle / 1.95 + 0.28 * min(speed, 2.35)
                if brake + 0.65 / 2.35 < fast[node] and worst > fast[node] - mine + 0.45:
                    return self.release(
                        step,
                        alt,
                        {
                            "action": "sidestep",
                            "skilled": sorted(self.seen),
                            "threat": round(float(fast[node]), 2),
                            "margin": round(float(worst), 2),
                        },
                    )
        return None

    def free_turn(self, step, here, yaw):
        """Retreat to the open aisle if alternating turns wedge a shoulder beneath a high beam."""
        beam = self.r.floor.parts.get("tcc_beam")
        if beam is None:
            return None
        lo, hi = beam
        if step - self.since >= 60 and step >= self.unstick and self.standing:
            if not (lo[0] < here[0] < hi[0] - 0.24 and lo[1] - 0.10 < here[1] < hi[1] + 0.12):
                return None
            if self.r.floor.room_at(here[0], hi[1] + 0.60) < 0.30:
                return None
            self.unstick = step + 42
            self.since = step
        if step < self.unstick and here[1] < hi[1] + 0.28:
            turn = math.remainder(math.pi / 2 - yaw, math.tau)
            return (0.56 * math.sin(yaw), 0.48 * math.cos(yaw), float(np.clip(turn, -1.25, 1.25))), 0.76, False
        return None

    def disguise(self, here, other, target):
        """Keep both exits available until a runner on the central approach chooses a side."""
        if not self.lure:
            return None
        palm = self.r.special.get("palm-north")
        if (
            palm is None
            or here[0] >= -3.35
            or not 1.20 < here[1] < 3.20
            or abs(other[0] - palm.lane.start[0]) >= 0.48
            or other[1] >= -1.50
            or target[1] <= here[1] + 0.40
            or math.dist(here, other) <= 4.5
        ):
            return None
        point = np.array([-4.15, 1.58])
        if math.dist(point, here) > 0.45 and self.r.chord_room(here, point) >= 0.33:
            return point
        return None

    def prepare_exit(self, pose, other, velocity, tracker):
        """Face the other opening as a pursuer goes under the first one. Never start a duck."""
        left, right = self.lanes.get("left-south"), self.lanes.get("right-north")
        if left is None or right is None or "left-south" not in self.entered:
            return None
        x, y, height, yaw, upright = pose
        tx, ty = right.start
        if (
            abs(other[0] - left.start[0]) >= 0.48
            or not left.end[1] - 0.05 < other[1] < left.start[1] - 0.33
            or tracker.vel[1] >= -0.20
            or not tx - 1.0 < x < tx + 0.55
            or not ty - 0.45 < y < ty + 0.60
            or upright <= 0.93
            or height <= 0.68
        ):
            return None
        vx, vy = velocity
        gx = np.clip(2.2 * (tx - x - 0.55 * vx), -0.53, 1.48)
        gy = np.clip(2.1 * (ty - y - 0.46 * vy), -0.48, 0.48)
        co, sn = math.cos(yaw), math.sin(yaw)
        ahead = float(np.clip(gx * co + gy * sn, -0.54, 1.32))
        side = float(np.clip(gy * co - gx * sn, -0.54, 0.52))
        turn = float(np.clip(2.4 * math.remainder(math.pi / 2 - yaw, math.tau), -1.95, 1.95))
        return (ahead, side, turn), 0.76, False

    def return_west(self, step, here, yaw, speed, other, tracker):
        """Leave the west passage before the opponent can close its northern end."""
        r = self.r
        palm = r.special.get("palm-north")
        if palm is None:
            return None
        # A northbound vault leaves time to reverse before our next corner.
        crossing = self.crossing and self.crossing[0] == r.nearest(palm.lane.end)
        if (
            crossing
            and abs(other[0] - palm.lane.start[0]) < 0.45
            and -0.36 < other[1] < 2.90
            and tracker.vel[1] > 0.70
            and here[0] < -4.65
            and here[1] > 2.50
        ):
            self.west = step
        if step - self.west > 320 or here[0] > -3.40 or other[1] < -0.55 or other[0] < -1.5:
            self.west = -500
            return None
        g = r.nearest((-2.6, 0.6))
        plan = r._flat_route_eval(r.nearest(here), g, r.nearest(other), here, yaw, speed, other, tracker)
        if not plan["valid"]:
            return None
        self.retreat = None
        plan.update(id="flat_west", kind="flat", crossing=None, next_hop=r.points[g])
        action = "continue" if self.returning else "return"
        self.returning = True
        return plan, {"action": action}

    def choose(self, step, here, yaw, speed, other, tracker, plans):
        west = self.return_west(step, here, yaw, speed, other, tracker)
        if west:
            return west
        self.returning = False
        if self.skills and self.standing:
            branch = self.second_exit(step, here, yaw, other, plans)
            if branch is not None:
                return branch
        if self.retreat:
            when, g = self.retreat
            r = self.r
            a, b = r.nearest(here), r.nearest(other)
            # A reversal has to absorb both braking and the time to turn.
            # Follow the next opening once when already running into it.
            remaining = math.dist(here, r.points[g])
            if self.bend_out and step - when < 320 and remaining <= 0.90:
                forward = np.array([math.cos(yaw), math.sin(yaw)])
                if forward @ self.velocity > 0.55:
                    route = self.escape(here, other, yaw, speed, tracker, here - 2.0 * forward, [other])
                    if route is not None:
                        alt, _ = route
                        self.retreat = step, alt["goal_idx"]
                        self.bend_out = False
                        return alt, {"action": "carry"}
            if step - when < (320 if self.bend_out else 140) and remaining > 0.85:
                plan = r._flat_route_eval(a, g, b, here, yaw, speed, other, tracker)
                fast = self.arrivals(other)[1]
                if (
                    plan["valid"]
                    and plan["min_margin"] > 0.20
                    and fast[g] - plan["t_self_p90"] > 0.80
                    and all(fast[i] - t > 0.20 for i, t, *_ in plan["checkpoints"])
                ):
                    plan.update(id="flat_release", kind="flat", crossing=None, next_hop=r.points[g])
                    return plan, {"action": "continue"}
            self.retreat = None
        if self.pending and step - self.pending[0] > 37:
            self.pending = None
        best = plans[0]
        if best["kind"] != "skill":
            self.pending = None
            if self.skills and (self.seen or best["min_margin"] > 4.0):
                return self.intercept(step, here, yaw, speed, other, tracker, best)
            return None
        if best["crossing"].lane.kind == "duck":
            return self.redirect(step, here, yaw, speed, other, tracker, best)
        return None
