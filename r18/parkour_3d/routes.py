"""Dynamic opponent-aware 3D routing on the Quad with connected corridor topology,
discrete pursuit-evasion values, and qualified measured crossings.

Only the joint experiment can use these lanes. A ranked brain gets its moves from the benchmark.
"""

from __future__ import annotations

import heapq
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from crossings import COMBOS, EXCLUDED, LANES

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain.forecast import AHEAD, Forecast


@dataclass(frozen=True)
class Crossing:
    name: str
    seconds: float
    failure: float
    p90_s: float = 0.0

    def __post_init__(self):
        if self.p90_s <= 0.0:
            object.__setattr__(self, "p90_s", self.seconds)

    @property
    def lane(self):
        return LANES[self.name]


def crossings(results, enabled):
    """Use a direction only if every perturbed start cleared the obstacle and remained upright."""
    for name, lane in LANES.items():
        if name in EXCLUDED or lane.kind not in enabled:
            continue
        rows = results.get(name, {}).get("rows", [])
        count = len(rows)
        if count < 128 or len({r["seed"] for r in rows}) != count:
            continue
        losses = sum(r["result"] in ("out", "fell", "outside start") for r in rows)
        if losses > 0:
            continue
        clean_rows = [r for r in rows if r["result"] == "clean"]
        times = [r["seconds"] for r in clean_rows]
        if len(times) != count:
            continue
        if name in COMBOS:
            if lane.kind in ("palm", "flip"):
                if any(not r["over"] or not r["under"] or r["head_contacts"] for r in rows):
                    continue
                if np.percentile([r["headroom"] for r in rows], 5) < 0.08:
                    continue
            if lane.kind == "palm" and any(r["normal_Ns"] < 1.0 or not r["timed_support"] for r in rows):
                continue
            if lane.kind == "flip" and any(r["degrees"] < 315.0 or not r["inverted"] for r in rows):
                continue
        elif lane.kind == "duck":
            if any(r.get("contacts") for r in clean_rows):
                continue
            hrs = [r["headroom"] for r in clean_rows if r.get("headroom") is not None]
            if len(hrs) != count or float(np.percentile(hrs, 5)) < 0.08:
                continue
        if times and all(0 < t < 9 for t in times):
            p50 = float(np.median(times))
            p90 = float(np.percentile(times, 90))
            if count < 128:
                p90 += 0.12 * math.sqrt(24.0 / count)
            yield Crossing(name, p50, 1.0 - len(times) / count, p90)


def shortest(times, via=None, first=None):
    """Floyd–Warshall through the given vertices. An unreachable pair has first hop -1."""
    n = len(times)
    cost = times.astype(np.float32, copy=True)
    first = (
        np.where(np.isfinite(cost), np.arange(n, dtype=np.int32), -1)
        if first is None
        else first.astype(np.int32, copy=True)
    )
    if via is None:
        via = range(n)
    for k in via:
        candidate = cost[:, k, None] + cost[k]
        mask = candidate < cost
        np.copyto(first, first[:, k, None], where=mask)
        np.minimum(cost, candidate, out=cost)
    return cost.astype(np.float64), first


def both_routes(times, edges):
    """Share the walking paths until the first crossing endpoint can be an intermediate vertex."""
    n = len(times)
    split = min((min(pair) for pair in edges), default=n)
    cost, first = shortest(times, range(split))
    remaining = range(split, n)
    flat, walk = shortest(cost, remaining, first)
    for (a, b), seconds in edges.items():
        if seconds <= cost[a, b] and np.isfinite(seconds):
            cost[a, b], first[a, b] = seconds, b
    return flat, walk, *shortest(cost, remaining, first)


def _solve_minimax(
    T_ch: np.ndarray, T_ev: np.ndarray, gap: np.ndarray, tick: float = 0.90, horizon: float = 30.0
) -> np.ndarray:
    """Exact discrete-time two-player pursuit-evasion value V[c, e] (seconds until tag, capped at horizon)."""
    n = len(gap)

    def reach_table(T):
        sets = [np.flatnonzero(row <= tick + 0.03).astype(np.int32) for row in T]
        w = max((len(s) for s in sets), default=1)
        out = np.empty((n, max(w, 1)), dtype=np.int32)
        for k, s in enumerate(sets):
            if len(s):
                out[k, : len(s)] = s
                out[k, len(s) :] = k
            else:
                out[k, :] = k
        return out

    c_mv = reach_table(T_ch)
    e_mv = reach_table(T_ev)
    tag = (gap < 0.82) & (T_ch < 1.25)
    V = np.zeros((n, n), dtype=np.float32)
    rounds = round(horizon / tick)
    for _ in range(rounds):
        V[tag] = 0.0
        least = np.full_like(V, np.inf)
        for k in range(c_mv.shape[1]):
            np.minimum(least, V[c_mv[:, k]], out=least)
        most = np.zeros_like(V)
        for k in range(e_mv.shape[1]):
            np.maximum(most, least[:, e_mv[:, k]], out=most)
        V = np.minimum(most + tick, horizon)
    V[tag] = 0.0
    return V


class OpponentTracker:
    """Estimate opponent velocity, turn rate, uncertainty, and hypothesis weights from observation history only."""

    HYPOTHESES = ("direct", "cut", "guard", "inertial")

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.history: list[tuple[int, np.ndarray]] = []
        self.vel = np.zeros(2, dtype=np.float64)
        self.speed = 0.0
        self.heading = 0.0
        self.prev_heading: float | None = None
        self.turn_rate = 0.0
        self.uncertainty = 1.0
        self.weights = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64)
        self._last_preds: np.ndarray | None = None
        self._last_pred_step = -1000
        self.future = self.risk = None

    def observe(self, step: int, other_xy: np.ndarray):
        xy = np.asarray(other_xy, dtype=np.float64)
        if self.history and step - self.history[-1][0] < 5:
            return
        self.history.append((step, xy.copy()))
        if len(self.history) > 16:
            self.history.pop(0)
        ref = self.history[0]
        for s_old, p_old in reversed(self.history[:-1]):
            if (step - s_old) * self.dt >= 0.28:
                ref = (s_old, p_old)
                break
        elapsed = (step - ref[0]) * self.dt
        if elapsed >= 0.08:
            raw_v = (xy - ref[1]) / elapsed
            alpha = 0.55 if len(self.history) >= 3 else 1.0
            self.vel = alpha * raw_v + (1.0 - alpha) * self.vel
            self.speed = float(np.linalg.norm(self.vel))
            if self.speed > 0.20:
                new_h = math.atan2(self.vel[1], self.vel[0])
                if self.prev_heading is not None:
                    dh = math.remainder(new_h - self.prev_heading, math.tau)
                    self.turn_rate = 0.5 * self.turn_rate + 0.5 * abs(dh) / max(elapsed, 0.10)
                self.prev_heading = new_h
                self.heading = new_h
            else:
                self.turn_rate *= 0.7
            hist_u = max(0.0, 1.0 - (len(self.history) - 1) / 4.0)
            turn_u = min(1.0, self.turn_rate / 2.2)
            self.uncertainty = min(1.0, max(hist_u, 0.35 + 0.65 * turn_u))

    def update_hypotheses(
        self, step: int, other_xy: np.ndarray, me_xy: np.ndarray, me_vel: np.ndarray, routes: Routes
    ):
        xy = np.asarray(other_xy, dtype=np.float64)
        if self._last_preds is not None and 15 <= (step - self._last_pred_step) <= 40:
            errs = np.linalg.norm(self._last_preds - xy[None, :], axis=1)
            like = np.exp(-errs / 0.55)
            like /= max(like.sum(), 1e-9)
            self.weights = 0.68 * self.weights + 0.32 * like
            self.weights = np.clip(self.weights, 0.10, 0.70)
            self.weights /= self.weights.sum()

        dt_h = 0.50
        v_nom = max(1.55, min(2.25, self.speed if self.speed > 0.4 else 1.70))
        preds = np.empty((4, 2), dtype=np.float64)

        def step_toward(target_xy):
            d = target_xy - xy
            dist = float(np.linalg.norm(d))
            if dist < 1e-6:
                return xy.copy()
            return xy + (min(dist, v_nom * dt_h) / dist) * d

        b, a = routes.nearest(xy), routes.nearest(me_xy)
        wp0 = routes.points[int(routes.walk[b, a])] if routes.walk[b, a] >= 0 else me_xy
        preds[0] = step_toward(wp0)
        preds[1] = step_toward(me_xy + 0.8 * me_vel)
        if routes.crossing_items:
            best_ex = min((c.lane.end for _, _, c in routes.crossing_items), key=lambda p: math.dist(p, xy))
            preds[2] = step_toward(np.asarray(best_ex, dtype=np.float64))
        else:
            preds[2] = xy.copy()
        preds[3] = xy + self.vel * dt_h
        self._last_preds = preds
        self._last_pred_step = step

    def early_time_p10(self, other_xy: np.ndarray, target_idx: int, routes: Routes) -> float:
        """Calibrated P10 early arrival time for the opponent (S2) to reach touch distance (0.60 m) of target_idx."""
        b = routes.nearest(other_xy)
        target_xy = routes.points[target_idx]
        d_euc = float(np.linalg.norm(target_xy - other_xy))
        if d_euc <= 0.62:
            return 0.0
        t_grid = target_idx if target_idx < routes.count else routes.nearest(target_xy)
        t_flat = float(routes.flat[b, t_grid])
        if not math.isfinite(t_flat):
            # Opponent is separated by an impassable barrier (e.g., Frontline or center bay)
            t_flat = d_euc / 1.7 if d_euc < 1.8 else 18.0
        # Calibrate to S2's real measured speed (~1.4-2.1 m/s on Quad 12)
        v_opp_hi = max(1.95, min(2.35, 1.08 * self.speed))
        scale = min(0.98, 1.92 / v_opp_hi)
        t_base = t_flat * scale - 0.60 / v_opp_hi - 0.10
        if self.speed > 0.35 and d_euc > 0.2 and t_flat < 14.0:
            hop = int(routes.walk[b, t_grid]) if routes.walk[b, t_grid] >= 0 else t_grid
            d_vec = routes.points[hop] - other_xy
            d_vn = float(np.linalg.norm(d_vec))
            if d_vn > 0.15:
                cos_to = float(np.dot(self.vel, d_vec) / (self.speed * d_vn))
                if cos_to > 0.3:
                    t_base -= 0.16 * cos_to * min(1.0, self.speed / 2.0)
                elif cos_to < -0.25:
                    t_base += (0.55 + 0.35 * min(self.speed, 2.0)) * (-cos_to) * (1.0 - 0.35 * self.uncertainty)
        t_base -= 0.18 * self.uncertainty * min(1.0, d_euc / 3.0)
        return max(0.0, t_base)


class Routes:
    """Connected max-clearance floor graph + qualified 3D crossings + exact two-player minimax values."""

    def __init__(self, floor, lanes):
        t0 = perf_counter_ns()
        self.floor = floor
        self.forecast = Forecast(floor)
        self.bounds = tuple(getattr(floor, "bounds", (6.0, 6.0)))

        # Build max-clearance tile vertices (0.60 m tiles on floor.free) so narrow real corridors
        pts, cells = [], []
        step_cells = 6
        node_at = np.full((floor.size, floor.size), -1, dtype=np.int32)
        for i0 in range(1, floor.size - 1, step_cells):
            i1 = min(i0 + step_cells, floor.size - 1)
            for j0 in range(1, floor.size - 1, step_cells):
                j1 = min(j0 + step_cells, floor.size - 1)
                sub_free = floor.free[i0:i1, j0:j1]
                if not sub_free.any():
                    continue
                sub_room = floor.room[i0:i1, j0:j1]
                vals = np.where(sub_free, sub_room, -1.0)
                bi, bj = np.unravel_index(int(np.argmax(vals)), vals.shape)
                if vals[bi, bj] >= 0.30:
                    ci, cj = i0 + int(bi), j0 + int(bj)
                    x, y = floor.point((ci, cj))
                    if abs(x) <= self.bounds[0] - 0.45 and abs(y) <= self.bounds[1] - 0.45:
                        node_at[ci, cj] = len(pts)
                        pts.append((float(x), float(y)))
                        cells.append((ci, cj))

        self.count = len(pts)
        # A cold approach cannot be advertised as a free graph edge in a running turn.
        self.special = {c.name: c for c in lanes if c.name in COMBOS}
        lanes = [c for c in lanes if c.name not in self.special]
        self.lanes = {}
        self.crossing_items = []
        for crossing in lanes:
            a_pt, b_pt = crossing.lane.start, crossing.lane.end
            for pt in (a_pt, b_pt):
                if pt not in pts:
                    pts.append(pt)
                    cells.append(floor.index(*pt))
            ia, ib = pts.index(a_pt), pts.index(b_pt)
            self.lanes[ia, ib] = crossing
            self.crossing_items.append((ia, ib, crossing))

        self.points = np.array(pts, dtype=np.float64)
        self.room = np.array([floor.room_at(x, y) for x, y in pts], dtype=np.float64)
        self.line_dist = np.minimum(
            self.bounds[0] - np.abs(self.points[:, 0]),
            self.bounds[1] - np.abs(self.points[:, 1]),
        )

        n = len(pts)
        times = np.full((n, n), np.inf, dtype=np.float64)
        np.fill_diagonal(times, 0.0)
        free = floor.free
        rm = floor.room
        sz = floor.size
        cell_spd = np.where(rm > 0.78, 2.20, np.where(rm > 0.45, 1.65, 1.05))
        nbrs = (
            (-1, 0, 0.1),
            (1, 0, 0.1),
            (0, -1, 0.1),
            (0, 1, 0.1),
            (-1, -1, 0.14142),
            (-1, 1, 0.14142),
            (1, -1, 0.14142),
            (1, 1, 0.14142),
        )
        # Precompute safe walkable cell mask matching walk()'s clearance & boundary margins
        safe_cell = free & (rm >= 0.30)
        for ci in range(sz):
            for cj in range(sz):
                if safe_cell[ci, cj]:
                    cx, cy = floor.point((ci, cj))
                    if abs(cx) > self.bounds[0] - 0.45 or abs(cy) > self.bounds[1] - 0.45:
                        safe_cell[ci, cj] = False
        for u in range(self.count):
            si, sj = cells[u]
            dist_c = {(si, sj): 0.0}
            pq = [(0.0, si, sj)]
            while pq:
                t_cur, ci, cj = heapq.heappop(pq)
                if t_cur > dist_c[(ci, cj)]:
                    continue
                v = int(node_at[ci, cj])
                if v >= 0 and v != u and t_cur < times[u, v]:
                    times[u, v] = times[v, u] = t_cur
                if t_cur >= 1.05:
                    continue
                for di, dj, dl in nbrs:
                    ni, nj = ci + di, cj + dj
                    if not (0 <= ni < sz and 0 <= nj < sz and safe_cell[ni, nj]):
                        continue
                    if di and dj and not (safe_cell[ci, nj] and safe_cell[ni, cj]):
                        continue
                    nt = t_cur + dl / float(min(cell_spd[ci, cj], cell_spd[ni, nj]))
                    if nt < dist_c.get((ni, nj), 1e9) and nt <= 1.10:
                        dist_c[(ni, nj)] = nt
                        heapq.heappush(pq, (nt, ni, nj))

        # Connect entries and exits to nearby floor nodes.
        d_all = np.linalg.norm(self.points[:, None] - self.points, axis=2)
        for ia, ib, _ in self.crossing_items:
            for node_id, is_entry in ((ia, True), (ib, False)):
                if node_id < self.count:
                    continue
                near_fl = np.flatnonzero(d_all[: self.count, node_id] <= 0.95)
                if not len(near_fl):
                    near_fl = np.array([int(np.argmin(d_all[: self.count, node_id]))])
                linked = False
                for fl_u in near_fl:
                    mid = 0.5 * (self.points[fl_u] + self.points[node_id])
                    if floor.room_at(*mid) < 0.10 and d_all[fl_u, node_id] > 0.40:
                        continue
                    wt = float(d_all[fl_u, node_id]) / 1.35
                    if is_entry:
                        times[fl_u, node_id] = min(times[fl_u, node_id], wt)
                    else:
                        times[node_id, fl_u] = min(times[node_id, fl_u], wt)
                    linked = True
                if not linked:
                    fl_u = int(np.argmin(d_all[: self.count, node_id]))
                    wt = float(d_all[fl_u, node_id]) / 1.20
                    if is_entry:
                        times[fl_u, node_id] = min(times[fl_u, node_id], wt)
                    else:
                        times[node_id, fl_u] = min(times[node_id, fl_u], wt)

        # Per-skill realistic crossing + recovery edge cost (duck needs extra margin near bridges/bounds).
        edges = {pair: c.p90_s + (1.45 if c.lane.kind == "duck" else 0.90) for pair, c in self.lanes.items()}
        self.flat, self.walk, self.cost, self.first = both_routes(times, edges)

        self.hub_score = self._compute_hub_scores()
        self._build_minimax()
        self.build_ms = (perf_counter_ns() - t0) / 1e6

    def _compute_hub_scores(self) -> np.ndarray:
        n = self.count
        scores = np.zeros(len(self.points), dtype=np.float64)
        pts = self.points[:n]
        for i in range(n):
            ring = np.flatnonzero((self.flat[i, :n] >= 1.0) & (self.flat[i, :n] <= 2.5) & (self.room[:n] >= 0.42))
            if len(ring) < 2:
                continue
            hops = self.walk[i, ring]
            valid = hops >= 0
            if valid.sum() < 2:
                continue
            vecs = self.points[hops[valid]] - pts[i]
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            ok = norms[:, 0] > 1e-4
            if ok.sum() < 2:
                continue
            u = vecs[ok] / norms[ok]
            max_opp = float(0.5 * (1.0 - (u @ u.T).min()))
            bins = len(set((np.floor((np.arctan2(u[:, 1], u[:, 0]) + math.pi) / (math.pi / 4.0)).astype(int)) % 8))
            scores[i] = float(
                np.clip(
                    0.55 * min(max_opp / 0.85, 1.0)
                    + 0.30 * min((bins - 1) / 4.0, 1.0)
                    + 0.15 * min(self.room[i] / 1.1, 1.0),
                    0.0,
                    1.0,
                )
            )
        return scores

    def _build_minimax(self):
        """Precompute exact 30 s minimax tables V_ch (our chaser w/ skills vs flat S2) and V_ev (our evader w/ skills vs flat S2)."""
        n = len(self.points)
        # Select well-spaced subgrid (~115 nodes) preserving all crossing endpoints and every connected component
        selected: list[int] = []
        for ia, ib, _ in self.crossing_items:
            for idx in (ia, ib):
                if idx not in selected:
                    selected.append(idx)
        # Sort floor nodes by room descending so corridors stay centered
        order = np.argsort(-self.room[: self.count])
        for idx in order:
            idx = int(idx)
            p = self.points[idx]
            if not selected:
                selected.append(idx)
                continue
            # Keep node if >= 0.72 m from any selected node in the same flat component
            too_close = False
            for s in selected:
                connected = np.isfinite(self.flat[idx, s]) and np.isfinite(self.flat[s, idx])
                if connected and float(np.linalg.norm(p - self.points[s])) < 0.72:
                    too_close = True
                    break
            if not too_close:
                selected.append(idx)
                if len(selected) >= 120:
                    break
        sub = np.array(selected, dtype=np.int32)
        self.sub_idx = sub
        # Map every graph vertex to its nearest flat-connected subgrid vertex
        to_sub = np.zeros(n, dtype=np.int32)
        sub_pts = self.points[sub]
        for i in range(n):
            d_fl = self.flat[i, sub] + self.flat[sub, i]
            if np.isfinite(d_fl).any():
                to_sub[i] = int(np.argmin(d_fl))
            else:
                to_sub[i] = int(np.argmin(np.linalg.norm(sub_pts - self.points[i], axis=1)))
        self.to_sub = to_sub

        gap_s = np.linalg.norm(sub_pts[:, None] - sub_pts[None, :], axis=2).astype(np.float32)
        T_flat_opp_ch = (self.flat[np.ix_(sub, sub)] * 1.45).astype(np.float32)
        T_flat_opp_ev = (self.flat[np.ix_(sub, sub)] * 1.10).astype(np.float32)
        T_me_skill = self.cost[np.ix_(sub, sub)].astype(np.float32)
        self.V_ch = _solve_minimax(T_me_skill, T_flat_opp_ch, gap_s, tick=1.60, horizon=30.0)
        self.V_ev = _solve_minimax(T_flat_opp_ev, T_me_skill, gap_s, tick=0.90, horizon=30.0)
        self.opp_reach_1s = [np.flatnonzero(T_flat_opp_ev[k] <= 1.25).astype(np.int32) for k in range(len(sub))]
        self.opp_reach_3s = [np.flatnonzero(T_flat_opp_ev[k] <= 3.20).astype(np.int32) for k in range(len(sub))]

    def make_tracker(self) -> OpponentTracker:
        return OpponentTracker()

    def nearest(self, xy):
        return int(np.argmin(np.sum((self.points[: self.count] - xy) ** 2, axis=1)))

    def chord_room(self, p0: np.ndarray, p1: np.ndarray) -> float:
        """Minimum floor clearance along straight chord p0 -> p1."""
        dist = float(np.linalg.norm(p1 - p0))
        if dist < 0.05:
            return float(self.floor.room_at(p0[0], p0[1]))
        steps = max(3, int(dist / 0.16) + 1)
        min_r = 9.0
        for k in range(1, steps + 1):
            t = k / steps
            r = float(self.floor.room_at(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
            min_r = min(min_r, r)
        return min_r

    def chord_line_dist(self, p0: np.ndarray, p1: np.ndarray) -> float:
        """Minimum distance to outer arena boundary along straight chord p0 -> p1."""
        bx, by = self.bounds
        d0 = min(bx - abs(float(p0[0])), by - abs(float(p0[1])))
        d1 = min(bx - abs(float(p1[0])), by - abs(float(p1[1])))
        dm = min(bx - abs(0.5 * float(p0[0] + p1[0])), by - abs(0.5 * float(p0[1] + p1[1])))
        return min(d0, d1, dm)

    def path(self, here, goal, flat=False):
        a, b = self.nearest(here), self.nearest(goal)
        first = self.walk if flat else self.first
        if first[a, b] < 0:
            return []
        path = [a]
        while a != b:
            a = int(first[a, b])
            if a < 0 or a in path:
                raise ValueError("inconsistent route")
            path.append(a)
        return path

    def _step_along_flat(self, a: int, g: int, budget_s: float) -> int:
        """Advance from a toward g on flat graph up to budget_s seconds."""
        cur = a
        spent = 0.0
        for _ in range(12):
            if cur == g:
                break
            nxt = int(self.walk[cur, g])
            if nxt < 0 or nxt == cur:
                break
            dt = float(self.flat[cur, nxt])
            if not math.isfinite(dt) or (spent > 0.0 and spent + dt > budget_s):
                break
            spent += dt
            cur = nxt
            if spent >= budget_s:
                break
        return cur

    def _turn_time(self, here: np.ndarray, yaw: float, target_xy: np.ndarray, speed: float) -> float:
        d = target_xy - here
        if float(np.linalg.norm(d)) < 0.15:
            return 0.0
        err = abs(math.remainder(math.atan2(d[1], d[0]) - yaw, math.tau))
        return 0.28 * (err / math.pi) * (1.0 + 0.30 * min(speed, 2.5))

    def _flat_route_eval(
        self,
        a: int,
        g: int,
        b: int,
        here: np.ndarray,
        yaw: float,
        speed: float,
        other: np.ndarray,
        tracker: OpponentTracker,
    ) -> dict:
        """Evaluate a flat corridor route a -> g with checkpoint margins AND exact minimax survival V_ev."""
        t_flat = float(self.flat[a, g])
        if not math.isfinite(t_flat) or g < 0:
            return {"valid": False, "reason": "unreachable"}
        hops = []
        cur = a
        for _ in range(6):
            nxt = int(self.walk[cur, g])
            if nxt < 0 or nxt == cur:
                break
            hops.append(nxt)
            cur = nxt
            if cur == g:
                break
        if not hops:
            hops = [g]
        turn_t = self._turn_time(here, yaw, self.points[hops[0]], speed)
        cps = [hops[0]]
        if len(hops) >= 2:
            cps.append(hops[min(2, len(hops) - 1)])
        if g not in cps:
            cps.append(g)

        min_margin = math.inf
        cp_info = []
        for idx in cps:
            t_self_p90 = turn_t + 1.10 * float(self.flat[a, idx])
            t_opp_p10 = tracker.early_time_p10(other, idx, self)
            margin = t_opp_p10 - t_self_p90
            min_margin = min(min_margin, margin)
            cp_info.append((idx, round(t_self_p90, 2), round(t_opp_p10, 2), round(margin, 2)))

        t_self_goal = turn_t + 1.10 * t_flat
        t_opp_goal = tracker.early_time_p10(other, g, self)
        c_next = self._step_along_flat(a, g, 1.2)
        b_sub = int(self.to_sub[b])
        opp_1s = self.opp_reach_1s[b_sub]
        v_step = (
            float(self.V_ev[opp_1s, int(self.to_sub[c_next])].min())
            if len(opp_1s)
            else float(self.V_ev[b_sub, int(self.to_sub[c_next])])
        )
        v_goal = float(self.V_ev[b_sub, int(self.to_sub[g])])
        v_comb = 0.55 * v_step + 0.45 * v_goal

        line_pen = max(0.0, 0.85 - float(self.line_dist[g])) * 3.5
        score = (
            0.65 * v_comb
            + 1.25 * min(min_margin, 3.5)
            + 0.35 * min(t_opp_goal, 12.0)
            - 0.12 * min(t_self_goal, 10.0)
            + 0.50 * float(self.hub_score[g])
            + 0.18 * min(float(self.room[g]), 1.2)
            - line_pen
        )
        return {
            "valid": True,
            "goal_idx": g,
            "goal_xy": self.points[g].copy(),
            "first_wp": self.points[hops[0]].copy(),
            "t_self_p90": t_self_goal,
            "t_opp_p10": t_opp_goal,
            "min_margin": min_margin,
            "score": score,
            "checkpoints": cp_info,
        }

    def _best_post_exit_hop(self, end_idx: int, t_after_rec: float, other: np.ndarray, tracker: OpponentTracker):
        """Find the best legal 2nd-junction exit node from a crossing's landing point."""
        n = self.count
        d_from_end = self.flat[end_idx, :n]
        valid = (
            np.isfinite(d_from_end)
            & (d_from_end >= 0.6)
            & (d_from_end <= 3.0)
            & (self.room[:n] >= 0.42)
            & (self.line_dist[:n] >= 0.70)
        )
        idxs = np.flatnonzero(valid)
        if not len(idxs):
            idxs = np.flatnonzero(np.isfinite(d_from_end) & (d_from_end <= 4.0))
        if not len(idxs):
            return end_idx, t_after_rec, tracker.early_time_p10(other, end_idx, self), 0.0
        d_opp = np.linalg.norm(self.points[idxs] - other, axis=1)
        if len(idxs) > 16:
            top = np.argpartition(d_opp, -16)[-16:]
            idxs = idxs[top]
        b_sub = int(self.to_sub[self.nearest(other)])
        best = None
        for idx in idxs:
            t_me = t_after_rec + 1.10 * float(d_from_end[idx])
            t_op = tracker.early_time_p10(other, int(idx), self)
            m = t_op - t_me
            v_ex = float(self.V_ev[b_sub, int(self.to_sub[int(idx)])])
            sc = 0.55 * v_ex + 1.30 * min(m, 3.5) + 0.35 * min(t_op, 12.0) + 0.45 * float(self.hub_score[idx])
            if best is None or sc > best[0]:
                best = (sc, int(idx), t_me, t_op, m)
        return best[1], best[2], best[3], best[4]

    def _can_enter(self, crossing, here, yaw, speed):
        """Do not start a precision manoeuvre while still turning into a narrow entry."""
        lane = crossing.lane
        if lane.kind == "duck":
            return True
        forward = lane.direction
        delta = here - lane.start
        heading = abs(math.remainder(math.atan2(forward[1], forward[0]) - yaw, math.tau))
        if lane.kind == "roll":
            # The measured run-up starts from a settled pose on the approach line.
            return (
                abs(delta @ forward) <= 0.12
                and abs(delta @ [-forward[1], forward[0]]) <= 0.09
                and heading <= 0.14
                and speed <= 0.20
            )
        return self.floor.room_at(*lane.start) >= 0.30 or (
            math.hypot(*delta) <= 0.10 and heading <= 0.12 and speed <= 0.20
        )

    def _pursuit(self, a, b, here, other, yaw, speed, tracker, banned, rejected, current_id):
        """Race the opponent to each plausible intercept, including time spent lining up."""
        n = self.count
        flat = self.flat[a]
        gap = math.dist(here, other)
        line = gap <= 2.5 and self.chord_room(here, other) >= 0.32
        # Snapping an extrapolation through a wall creates fake intercepts. Reject such jumps.
        idx = [b]
        for t, point in zip(AHEAD, tracker.future):
            g = self.nearest(point)
            ok = math.dist(self.points[g], point) < 0.98 and self.flat[b, g] <= 0.034 * t + 1.15
            idx.append(g if ok else idx[-1])
        eta = np.array([0.0, 0.30, 0.80, 1.60, 2.60, 4.0])
        # Earliest point we can reach within tagging distance, or a finite lead on a long chase.
        ts = flat[idx] + 0.15
        contact = np.flatnonzero(ts <= eta + 0.36)
        k = int(contact[0]) if len(contact) else 5
        if line:
            k = 0
        elif tracker.risk[0] > 0.65:
            k = min(k, 2)
        elif tracker.speed < 0.3:
            k = min(k, 3)
        if not math.isfinite(flat[idx[k]]):
            near = np.linalg.norm(self.points[:n] - other, axis=1)
            idx[k] = int(np.argmin(np.where(np.isfinite(flat[:n]), near, np.inf)))
        g = idx[k]
        target = other.copy() if g == b else self.points[g].copy()
        direct = min(60.0, float(flat[g]))
        best = {
            "id": "chase_forecast",
            "kind": "flat",
            "crossing": None,
            "goal_idx": g,
            "goal_xy": target,
            "next_hop": target,
            "t_self_p90": direct,
            "t_opp_p10": eta[k],
            "min_margin": -direct,
            "score": -direct,
            "checkpoints": [],
        }
        choices = [best]
        if line:
            return choices
        # Compare against the same projected runner on both paths. Keep a component at its
        # present position so a wrong prediction alone cannot send us over a rail.
        weights = np.array([0.22, 0.25, 0.30, 0.23])
        goals = [b, idx[3], idx[4], idx[5]]
        regular = np.minimum(flat[goals], 40.0)
        for i, j, crossing in self.crossing_items:
            lane = crossing.lane
            name = "skill:" + crossing.name
            if crossing.name in banned or not np.isfinite(flat[i]):
                continue
            opening = math.dist(here, lane.start)
            keep = current_id == name and opening < 2.5
            if opening > (6.0 if lane.kind == "duck" else 4.75):
                continue
            angle = abs(math.remainder(math.atan2(*lane.direction[::-1]) - yaw, math.tau))
            entry = 0.0 if opening < 0.26 else float(flat[i])
            dock = 0.25 if lane.kind == "duck" else 1.05
            if opening <= 0.26 and angle < 0.20 and speed < 0.25:
                dock = 0.0
            enter = entry + dock + 0.40 * angle
            land = enter + crossing.p90_s + (0.55 if lane.kind == "duck" else 0.8)
            via = land + np.minimum(self.flat[j, goals], 40.0)
            gain = float(weights @ (regular - via))
            if lane.kind == "step":
                # Avoid a high-commitment mount if there is no time left for the next intercept.
                elapsed = tracker.history[-1][0] * tracker.dt if tracker.history else 0.0
                if float(weights @ via) + 0.55 > 30.0 - elapsed:
                    rejected.append({"id": name, "reason": "outside the remaining chase time"})
                    continue
                # A moving approach has a longer tail of failed landings than a settled start.
                if opening > 0.22 and gain < 3.8:
                    continue
            if lane.kind == "roll" and np.isfinite(flat[b]):
                continue
            if gain < (0.32 if lane.kind == "duck" else 0.72) - (1.2 if keep else 0.0):
                rejected.append({"id": name, "reason": f"gain({gain:+.2f}s)"})
                continue
            score = -direct + gain + (0.95 if keep else 0.0)
            choices.append(
                {
                    "id": name,
                    "kind": "skill",
                    "crossing": crossing,
                    "goal_idx": i,
                    "goal_xy": self.points[i].copy(),
                    "next_hop": self.points[j].copy(),
                    "t_self_p90": float(weights @ via),
                    "t_opp_p10": 0.0,
                    "min_margin": gain,
                    "score": score,
                    "checkpoints": [(i, round(enter, 2), 0.0, round(gain, 2))],
                }
            )
        return sorted(choices, key=lambda c: -c["score"])

    def _race(self, crossing, here, other, tracker, yaw, speed):
        """Can we get under cover before the pursuer reaches us along this approach?"""
        lane = crossing.lane
        front = lane.direction
        delta = np.asarray(lane.start) - here
        ahead = float(delta @ front)
        side = abs(float(delta @ [-front[1], front[0]]))
        if not -0.18 <= ahead <= 5.1 or side > min(0.78, 0.27 + 0.21 * abs(ahead)):
            return None
        angle = abs(math.remainder(math.atan2(front[1], front[0]) - yaw, math.tau))
        if angle > 1.45 or self.chord_room(here, lane.start) < 0.275:
            return None
        # Use a tag radius and the time to slow down before entering the crouch.
        behind = float((here - other) @ front)
        if behind < 0.50 and math.dist(here, other) < 3.0:
            return None
        delay = 0.46 * angle + 0.30 * max(0.0, 1.0 - speed)
        eta = max(0.0, ahead) / 2.05 + delay
        time = np.array([0.30, 0.80, 1.60, 2.60, 4.0])
        travel = np.minimum(ahead, np.maximum(0.0, time - delay) * 2.05)
        travel += np.clip(time - eta, 0.0, 0.96) * 1.26
        me = here + travel[:, None] * front
        clear = np.linalg.norm(tracker.future - me, axis=1) - 0.67
        relevant = time < eta + 1.12
        if not np.any(relevant):
            return None
        safety = float(np.min(clear[relevant]))
        # At close range a pursuer behind us cannot cut across the same straight.
        if behind > 1.10 and angle < 0.41 and speed > 1.2:
            safety = max(safety, min(0.65, 0.9 * (behind - 0.95)))
        if safety <= 0.07:
            return None
        return eta, min(safety / 1.65, 2.0)

    def _pressure(self, choices, here, tracker):
        """Value the first turn of the escape against predicted cuts at 0.8 to 2.6 seconds."""
        pressure = float(0.55 * tracker.risk[1] + 0.45 * tracker.risk[2])
        if pressure < 0.16:
            return
        a = self.nearest(here)
        for choice in choices:
            if choice["kind"] != "flat" or not choice["checkpoints"]:
                continue
            goal = choice["goal_idx"]
            nodes = [self._step_along_flat(a, goal, t) for t in (0.8, 1.6, 2.6)]
            gap = np.linalg.norm(self.points[nodes] - tracker.future[1:4], axis=1)
            danger = max(0.0, 2.1 - float(gap.min()))
            choice["score"] -= 2.8 * pressure * danger

    def _escape(self, choices, here, other):
        """Promote protected 3D crossings that break contact and force a large chaser detour (or impassable barrier)."""
        b = self.nearest(other)
        for plan in choices:
            if plan["kind"] != "skill" or plan["min_margin"] < 0.50:
                continue
            entry, exit_node, onward = (p[0] for p in plan["checkpoints"])
            d_ent = math.dist(here, self.points[entry])
            max_esc_d = 6.0 if plan["min_margin"] >= 0.90 else 4.2
            if d_ent > max_esc_d:
                continue
            # Require a way forward after landing, not just cover in a dead end.
            if np.isfinite(self.flat[exit_node, : self.count]).sum() < 10:
                continue
            goal = self.points[onward]
            if self.chord_room(other, goal) >= 0.30:
                continue
            landing = self.nearest(self.points[exit_node])
            t_opp_detour = float(self.flat[b, landing])
            if np.isfinite(t_opp_detour) and t_opp_detour < 7.5:
                continue
            # The runner can break contact and continue while forcing a >=7.5s detour (or impassable barrier).
            plan["score"] = max(plan["score"], 30.0 - 0.12 * plan["t_self_p90"])

    def plan_candidates(
        self,
        role: str,
        here: np.ndarray,
        yaw: float,
        speed: float,
        other: np.ndarray,
        tracker: OpponentTracker,
        current_id: str | None = None,
        current_goal: np.ndarray | None = None,
        force_inward: bool = False,
        banned_lanes: set[str] | None = None,
    ):
        """Compare floor and obstacle routes before retaining up to eight choices."""
        t0 = perf_counter_ns()
        banned_lanes = banned_lanes or set()
        here = np.asarray(here, dtype=np.float64)
        other = np.asarray(other, dtype=np.float64)
        a = self.nearest(here)
        b = self.nearest(other)
        b_sub = int(self.to_sub[b])
        n = self.count
        candidates = []
        rejected = []

        if role == "evader":
            pts = self.points[:n]
            mine_flat = self.flat[a, :n]
            theirs_flat = np.minimum(self.flat[b, :n], 18.0)
            dist_me = np.linalg.norm(pts - here, axis=1)
            dist_opp = np.linalg.norm(pts - other, axis=1)
            h1 = self.walk[a, :n].clip(min=0)
            h2 = self.walk[h1, np.arange(n)].clip(min=0)
            d_o_all = np.linalg.norm(self.points - other, axis=1)
            path_risk = np.maximum(1.85 - np.minimum(d_o_all[h1], d_o_all[h2]), 0.0)
            line_pen = np.maximum(1.10 - self.line_dist[:n], 0.0) * 3.8
            v_ev_nodes = self.V_ev[b_sub, self.to_sub[:n]]
            coarse = (
                0.55 * v_ev_nodes
                + np.minimum(theirs_flat - mine_flat, 6.0)
                + 0.40 * theirs_flat
                - 0.14 * mine_flat
                + 0.65 * self.hub_score[:n]
                - 5.0 * path_risk
                - line_pen
            )
            reach_mask = np.isfinite(mine_flat)
            reach_n = int(reach_mask.sum())
            in_pocket = reach_n < 10

            if in_pocket:
                pocket_nodes = np.flatnonzero(reach_mask & (self.room[:n] >= 0.42))
                if not len(pocket_nodes):
                    pocket_nodes = np.flatnonzero(reach_mask)
                if len(pocket_nodes) >= 2:
                    best_p = int(
                        max(pocket_nodes, key=lambda idx: 0.35 * float(self.room[idx]) + 1.40 * float(dist_me[idx]))
                    )
                else:
                    best_p = int(pocket_nodes[0])
                candidates.append(
                    {
                        "id": "flat_pocket_safe",
                        "kind": "flat",
                        "crossing": None,
                        "goal_idx": best_p,
                        "goal_xy": self.points[best_p].copy(),
                        "next_hop": self.points[best_p].copy(),
                        "t_self_p90": float(mine_flat[best_p]),
                        "t_opp_p10": float(theirs_flat[best_p]),
                        "min_margin": float(theirs_flat[best_p] - mine_flat[best_p]),
                        "score": 10.0,
                        "checkpoints": [],
                        "stop_at_goal": False,
                    }
                )
                ok_mask = np.zeros(n, dtype=bool)
            else:
                min_ld = 1.15 if force_inward else 0.90
                min_dm = 2.0 if reach_n >= 40 else 1.5
                ok_mask = (
                    reach_mask
                    & (dist_me >= min_dm)
                    & (dist_me <= 8.5)
                    & (dist_opp >= 1.8)
                    & (self.room[:n] >= 0.45)
                    & (self.line_dist[:n] >= min_ld)
                )
                if not ok_mask.any():
                    ok_mask = reach_mask & (dist_me >= 1.2) & (self.room[:n] >= 0.36) & (self.line_dist[:n] >= 0.70)
                if not ok_mask.any():
                    ok_mask = reach_mask & (dist_me >= 0.6)
                if not ok_mask.any():
                    ok_mask = reach_mask

            away = here - other
            away_n = float(np.linalg.norm(away))
            ref_ang = math.atan2(away[1], away[0]) if away_n > 0.2 else yaw
            node_ang = np.arctan2(pts[:, 1] - here[1], pts[:, 0] - here[0])
            rel_ang = (node_ang - ref_ang + math.pi) % (2.0 * math.pi) - math.pi

            flat_picks = []
            m_left = ok_mask & (rel_ang >= math.radians(15)) & (rel_ang <= math.radians(155))
            if m_left.any():
                flat_picks.append(("flat_left", int(np.argmax(np.where(m_left, coarse, -1e9)))))
            m_right = ok_mask & (rel_ang <= -math.radians(15)) & (rel_ang >= -math.radians(155))
            if m_right.any():
                flat_picks.append(("flat_right", int(np.argmax(np.where(m_right, coarse, -1e9)))))
            if ok_mask.any():
                m_hub = ok_mask & (self.hub_score[:n] >= 0.40) & (self.room[:n] >= 0.50)
                hub_idx = (
                    int(np.argmax(np.where(m_hub, coarse + 0.8 * self.hub_score[:n], -1e9)))
                    if m_hub.any()
                    else int(np.argmax(np.where(ok_mask, coarse, -1e9)))
                )
                flat_picks.append(("flat_hub", hub_idx))
            if (
                (not in_pocket)
                and (not force_inward)
                and current_id
                and current_id.startswith("flat")
                and current_goal is not None
            ):
                cg = self.nearest(current_goal)
                if (
                    math.dist(self.points[cg], here) >= 1.4
                    and np.isfinite(mine_flat[cg])
                    and self.line_dist[cg] >= 0.85
                ):
                    flat_picks.append(("flat_continue", cg))

            seen_flat_goals = set()
            for cid, g_idx in flat_picks:
                if g_idx in seen_flat_goals:
                    continue
                seen_flat_goals.add(g_idx)
                ev = self._flat_route_eval(a, g_idx, b, here, yaw, speed, other, tracker)
                if not ev["valid"]:
                    rejected.append({"id": cid, "reason": ev["reason"]})
                    continue
                if self.line_dist[g_idx] < 0.65:
                    rejected.append({"id": cid, "reason": "line_risk"})
                    continue
                candidates.append(
                    {
                        "id": cid,
                        "kind": "flat",
                        "crossing": None,
                        "goal_idx": g_idx,
                        "goal_xy": ev["goal_xy"],
                        "next_hop": ev["goal_xy"],
                        "t_self_p90": ev["t_self_p90"],
                        "t_opp_p10": ev["t_opp_p10"],
                        "min_margin": ev["min_margin"],
                        "score": ev["score"],
                        "checkpoints": ev["checkpoints"],
                    }
                )

            # Evaluate every qualified crossing before trimming the candidate list.
            ranked_lanes = []
            for ia, ib, crossing in self.crossing_items:
                if crossing.lane.kind == "step" and not self._can_enter(crossing, here, yaw, speed):
                    rejected.append({"id": f"skill:{crossing.name}", "reason": "unsafe_entry"})
                    continue
                if crossing.name in banned_lanes:
                    rejected.append({"id": f"skill:{crossing.name}", "reason": "temp_banned"})
                    continue
                t_app = float(self.flat[a, ia])
                d_entry = math.dist(here, crossing.lane.start)
                if d_entry <= 0.35:
                    t_app = 0.0
                if not math.isfinite(t_app) or t_app > 8.5:
                    rejected.append({"id": f"skill:{crossing.name}", "reason": "entry_far_or_unreachable"})
                    continue
                ranked_lanes.append((t_app + 0.08 * d_entry, ia, ib, crossing))
            ranked_lanes.sort(key=lambda x: x[0])

            for _, ia, ib, crossing in ranked_lanes:
                cid = f"skill:{crossing.name}"
                lane = crossing.lane
                d_entry = math.dist(here, lane.start)
                race = None
                if lane.kind == "duck":
                    race = self._race(crossing, here, other, tracker, yaw, speed)
                if race is not None:
                    t_entry, entry_app_margin = race
                elif d_entry <= 0.28:
                    lane_yaw = math.atan2(lane.direction[1], lane.direction[0])
                    dy = abs(math.remainder(lane_yaw - yaw, math.tau))
                    t_entry = 0.18 * (dy / math.pi) + (0.20 if speed > 0.35 else 0.0)
                    entry_app_margin = tracker.early_time_p10(other, ia, self) - t_entry
                else:
                    turn_t = self._turn_time(here, yaw, np.asarray(lane.start), speed)
                    t_dock = 0.80 if lane.kind == "step" else 0.40
                    t_entry = turn_t + 1.05 * float(self.flat[a, ia]) + t_dock
                    cur_h = a
                    entry_app_margin = tracker.early_time_p10(other, ia, self) - t_entry
                    for _ in range(3):
                        nh = int(self.walk[cur_h, ia])
                        if nh < 0 or nh == cur_h:
                            break
                        cur_h = nh
                        m_h = tracker.early_time_p10(other, cur_h, self) - (
                            turn_t + 1.05 * float(self.flat[a, cur_h])
                        )
                        entry_app_margin = min(entry_app_margin, m_h)
                    if entry_app_margin < 0.25:
                        rejected.append({"id": cid, "reason": f"approach_blocked({entry_app_margin:+.2f}s)"})
                        continue

                t_exit = t_entry + crossing.p90_s
                t_rec = t_exit + 0.45
                t_opp_exit = tracker.early_time_p10(other, ib, self)
                exit_margin = t_opp_exit - t_exit
                rec_margin = t_opp_exit - t_rec
                d_opp_exit = math.dist(other, lane.end)

                if (
                    d_opp_exit < 1.90
                    or exit_margin < 0.35
                    or (d_opp_exit < 4.5 and rec_margin < 0.10)
                    or rec_margin < -0.45
                ):
                    rejected.append({"id": cid, "reason": f"exit_guarded(d={d_opp_exit:.2f}m,m={rec_margin:+.2f}s)"})
                    continue

                next_idx, t_next_me, t_next_opp, next_margin = self._best_post_exit_hop(ib, t_rec, other, tracker)
                min_margin = min(entry_app_margin, exit_margin, rec_margin, next_margin)
                # Unified minimax survival after landing & continuing
                opp_after = self.opp_reach_3s[b_sub]
                v_land = (
                    float(self.V_ev[opp_after, int(self.to_sub[next_idx])].min())
                    if len(opp_after)
                    else float(self.V_ev[b_sub, int(self.to_sub[next_idx])])
                )
                v_ex_now = float(self.V_ev[b_sub, int(self.to_sub[next_idx])])
                v_comb = 0.55 * v_land + 0.45 * v_ex_now

                dock_keep = 1.40 if (current_id == cid and d_entry <= 1.80 and min_margin >= 0.15) else 0.0
                far_step_cost = (
                    0.35
                    if (lane.kind == "step" and d_entry > 2.50 and min_margin < 0.85 and current_id != cid)
                    else 0.0
                )
                skill_score = (
                    0.65 * v_comb
                    + 1.25 * min(min_margin, 3.5)
                    + 0.35 * min(t_next_opp, 12.0)
                    - 0.12 * min(t_next_me, 10.0)
                    + 0.50 * float(self.hub_score[next_idx])
                    + 0.18 * min(float(self.room[next_idx]), 1.2)
                    + dock_keep
                    - far_step_cost
                )
                if race is not None and rec_margin > 0.75 and next_margin > 0.25:
                    disconnected = not np.isfinite(self.flat[b, self.nearest(lane.end)])
                    if disconnected and d_entry <= 4.65:
                        skill_score = max(skill_score, 30.0 - 0.18 * t_entry + 0.28 * entry_app_margin)
                candidates.append(
                    {
                        "id": cid,
                        "kind": "skill",
                        "crossing": crossing,
                        "goal_idx": ia,
                        "goal_xy": np.asarray(lane.start, dtype=np.float64),
                        "next_hop": self.points[next_idx].copy(),
                        "t_self_p90": t_rec,
                        "t_opp_p10": t_opp_exit,
                        "min_margin": min_margin,
                        "score": skill_score,
                        "checkpoints": [
                            (
                                ia,
                                round(t_entry, 2),
                                round(tracker.early_time_p10(other, ia, self), 2),
                                round(entry_app_margin, 2),
                            ),
                            (ib, round(t_rec, 2), round(t_opp_exit, 2), round(rec_margin, 2)),
                            (next_idx, round(t_next_me, 2), round(t_next_opp, 2), round(next_margin, 2)),
                        ],
                    }
                )

            if not candidates:
                far_idx = int(np.argmax(np.where(np.isfinite(mine_flat), dist_opp, -1e9)))
                candidates.append(
                    {
                        "id": "flat_fallback",
                        "kind": "flat",
                        "crossing": None,
                        "goal_idx": far_idx,
                        "goal_xy": self.points[far_idx].copy(),
                        "next_hop": self.points[far_idx].copy(),
                        "t_self_p90": float(mine_flat[far_idx]),
                        "t_opp_p10": float(theirs_flat[far_idx]),
                        "min_margin": -1.0,
                        "score": -1.0,
                        "checkpoints": [],
                    }
                )
            if not force_inward:
                self._escape(candidates, here, other)
                self._pressure(candidates, here, tracker)
            candidates.sort(key=lambda c: c["score"], reverse=True)
            best = candidates[0]

        else:
            if force_inward:
                in_ok = np.isfinite(self.flat[a, :n]) & (self.line_dist[:n] >= 1.15) & (self.room[:n] >= 0.45)
                if in_ok.any():
                    d_to_o = np.where(
                        in_ok,
                        np.minimum(self.flat[b, :n], 25.0) + 0.35 * np.linalg.norm(self.points[:n] - other, axis=1),
                        np.inf,
                    )
                    in_idx = int(np.argmin(d_to_o))
                    best = {
                        "id": "chase_inward_recover",
                        "kind": "flat",
                        "crossing": None,
                        "goal_idx": in_idx,
                        "goal_xy": self.points[in_idx].copy(),
                        "next_hop": other.copy(),
                        "t_self_p90": float(self.flat[a, in_idx]),
                        "t_opp_p10": 0.0,
                        "min_margin": -float(self.flat[a, in_idx]),
                        "score": -float(self.flat[a, in_idx]),
                        "checkpoints": [],
                    }
                    return best, [best], rejected, (perf_counter_ns() - t0) / 1000.0

            candidates = self._pursuit(a, b, here, other, yaw, speed, tracker, banned_lanes, rejected, current_id)
            best = candidates[0]

        plan_us = (perf_counter_ns() - t0) / 1000.0
        return best, candidates[:8], rejected, plan_us
