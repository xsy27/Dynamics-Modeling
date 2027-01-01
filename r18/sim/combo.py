"""Measure composite routes in V2 physics, including the complete 76-tick run-out."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import spine as env
from impact import Passage


def build(src):
    env.build(src, src / "policies/palm")
    global crossings
    import crossings


def trial(args):
    name, seed, save = args
    w, a, c, bot = env.w, env.a, env.c, env.robot
    lane = crossings.COMBOS[name]
    front = lane.direction
    left = np.array([-front[1], front[0]])
    sideways, along, yaw = np.random.default_rng(seed).uniform(-1.0, 1.0, 3) * crossings.ENTRY[lane.kind]
    angle = math.atan2(front[1], front[0]) + yaw
    start = np.asarray(crossings.marks(name)) + sideways * left + along * front
    w.clear()
    w.place(bot, *start, angle, seed=seed)
    w.settle()
    c.reset()
    p = w.pose(bot)
    if a.referee.hips_out(p, env.line):
        return dict(seed=seed, result="outside start", seconds=None, headroom=None)
    foot = a.referee.Footing()
    metrics = Passage(w, bot) if lane.kind in ("palm", "flip") else None
    above, hits = False, set()
    done = None
    result = "late"
    zmin, umin = 1.0, 1.0
    q = [w.data.qpos.copy()]
    modes = []

    def measure(scene):
        if metrics:
            metrics.sample()
        else:
            hits.update(a.referee.touched(scene, bot, env.floor))

    for step in range(450):
        if done is None:
            cmd = crossings.steer(c, lane, p, w.speed(bot))
        else:
            cmd = crossings.recover(lane, pose=p)
        w.step({bot: cmd}, judge=measure)
        measure(w)
        if save:
            q.append(w.data.qpos.copy())
            modes.append(c.mode)
        p = w.pose(bot)
        x, y, z, _, u = p
        delta = np.asarray((x, y)) - lane.start
        progress, lateral = float(delta @ front), float(delta @ left)
        zmin, umin = min(z, zmin), min(u, umin)
        if foot.look(step, p):
            result = "fell"
            break
        if a.referee.hips_out(p, env.line):
            result = "out"
            break
        if lane.kind == "brace" and abs(progress - lane.front) < 0.065:
            rail = lane.height + (y - lane.start[1]) * 0.98 / (1.60 if lane.board == "fl_L_brace" else 1.56)
            above |= z > rail + 0.15 and abs(lateral) < 0.39
        if done is None and progress >= lane.length and z >= 0.65 and c.mode == "loco":
            done = step + 1
        if done is not None and step + 1 >= done + 76:
            result = "clean"
            if (
                z < 0.65
                or u < 0.85
                or progress < lane.length - 0.20
                or abs(lateral) > {"brace": 0.47, "palm": 0.48, "flip": 0.52}[lane.kind]
            ):
                result = "unstable"
            break
    details = (
        metrics.report() if metrics else dict(contacts=sorted(hits), headroom=None, over=bool(above), under=False)
    )
    if result == "clean":
        if not details["over"] or metrics and not details["under"]:
            result = "missed"
        elif metrics and (details["head_contacts"] or (details["headroom"] or 0.0) < 0.04):
            result = "head"
        elif metrics and set(details["contacts"]) - {"tcn_plank"} or not metrics and hits:
            result = "contact"
        elif lane.kind == "palm":
            hands = {"left_hand_collision", "right_hand_collision"}
            if not set(details["support"]) <= hands or (details["toe_m"] or 0.0) <= 0.0:
                result = "other support"
            elif sum(details["hand_s"]) < 0.025 or details["normal_Ns"] < 1.0 or not details["timed_support"]:
                result = "no support"
        elif lane.kind == "flip" and (not details["inverted"] or details["degrees"] < 315.0):
            result = "no inversion"
    if save:
        np.savez_compressed(save / f"{seed}.npz", qpos=q, mode=modes)
    return dict(
        seed=seed,
        result=result,
        seconds=None if done is None else round(done * w.dt, 3),
        start=[*start, angle],
        finish=np.round(p, 4).tolist(),
        ticks=step + 1,
        min_z=round(zmin, 4),
        min_upright=round(umin, 4),
        **details,
    )


def main(a):
    src = a.source.resolve()
    sys.path.insert(0, str(src / "parkour_3d"))
    import crossings

    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files = {
        p.name: digest(p)
        for p in sorted((src / "parkour_3d").glob("*.py"))
        if p.name not in ("runner.py", "routes.py")
    }
    raw = json.loads(a.base.read_text())
    if raw.get("source_files") != files:
        raise ValueError("Source changed since the standard lane trial")
    policies = ["agile_wct_v11", "parkour_v108_squat_run", "parkour_v12_pad_cross", "parkour_v104_front_roll_a"]
    if raw["policies"] != [crossings.fingerprint(src / "policies" / p) for p in policies]:
        raise ValueError("Standard weights changed")
    raw["experts"] = {k: crossings.fingerprint(src / "policies" / k) for k in crossings.EXPERTS}
    raw["observer"] = {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("impact.py")]}
    names = a.only or [k for k in crossings.COMBOS if k not in crossings.EXCLUDED]
    assert 4000 <= a.first < a.first + a.n <= 100000
    with ProcessPoolExecutor(a.workers, initializer=build, initargs=(src,)) as ex:
        for name in names:
            save = a.out.parent / a.out.stem / name if a.save else None
            if save:
                save.mkdir(exist_ok=True, parents=True)
            rows = list(ex.map(trial, [(name, seed, save) for seed in range(a.first, a.first + a.n)]))
            times = [r["seconds"] for r in rows if r["result"] == "clean"]
            room = [r["headroom"] for r in rows if r["headroom"] is not None]
            stats = dict(
                outcomes=dict(Counter(r["result"] for r in rows)),
                trials=len(rows),
                success=len(times),
                median_time_s=round(float(np.median(times)), 3) if times else None,
                p05_clearance_m=round(float(np.percentile(room, 5)), 4) if room else None,
            )
            print(name, stats, flush=True)
            raw["lanes"][name] = dict(stats, rows=rows)
    a.out.write_text(json.dumps(raw, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=76700)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--save", action="store_true")
    p.add_argument("--only", nargs="+")
    main(p.parse_args())
