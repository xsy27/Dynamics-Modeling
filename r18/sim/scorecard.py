"""Count both roles from every start and export the two tables in the preview."""

import csv
import json
from collections import Counter

import numpy as np

from match import ARENA, POLICIES, ROBOTS, referee, svm, terrain
import scoring

NAMES = {"rules_s2": "Rules + S2", "mpcmap_s2": "Map MPC + S2", "mpcmap_platforms": "Map MPC + Platforms"}
SKILLS = {"duck": "duck", "brace": "hurdle", "palm": "vault and duck"}
MODES = ("floor", "skills")
FIELDS = ("start", "opponent", "role", "skill", "begin_s", "arrival_s", "physical_check", "recovery")


def write(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def trial(observed, event, steps):
    """Keep the physical crossing and the later recovery test separate."""
    if observed["lane"] != event["lane"] or observed["start"] != event["start"]:
        raise ValueError("Controller and passage observer disagree")
    kind = observed["kind"]
    physical = observed["under"] if kind == "duck" else observed["over"]
    if kind == "palm":
        physical = physical and observed["under"] and observed["passage"]["timed_support"]
    arrival, release = event["arrival"], observed["release"]
    if arrival is None:
        result = "no_arrival"
    elif release is None:
        result = "end_before_check" if steps <= arrival + 76 else "missing"
    else:
        result = "stable" if release["stable"] else "unstable"
    return dict(
        skill=SKILLS[kind],
        begin_s=f"{event['start']/50:.2f}",
        arrival_s="" if arrival is None else f"{arrival/50:.2f}",
        physical_check=int(physical),
        recovery=result,
    )


def check_motion(record, path, line):
    """Recompute falls and exits from the saved root poses."""
    offset = 36 * ROBOTS.index(record["role"])
    n = record["steps"]
    with np.load(path) as archive:
        poses, actions = archive["qpos"], archive["target"]
        if poses.shape != (n + 1, 72) or actions.shape != (n, 29):
            raise ValueError(f"Unexpected trace dimensions in {path}")
        if not np.isfinite(poses).all() or not np.isfinite(actions).all():
            raise ValueError(f"Nonfinite trace in {path}")
    body = poses[1:, offset : offset + 7]
    upright = 1 - 2 * np.sum(body[:, 4:6] ** 2, axis=1)
    footing, events = referee.Footing(), {}
    for tick, (p, u) in enumerate(zip(body, upright, strict=True)):
        if footing.look(tick, (p[0], p[1], p[2], 0.0, u)):
            events.setdefault("fall", tick)
        if referee.hips_out(p, line):
            events.setdefault("exit", tick)
    if events != record["events"]:
        raise ValueError(f"Pose history disagrees with the recorded incidents in {path}")


def compare(directory, keys):
    policy = svm.Release(svm.ASSETS, str(POLICIES[0]))
    world, _ = svm.build(policy, ARENA, ROBOTS, "training")
    line = tuple(half + terrain.LINE for half in terrain.extent(world.model))
    games, passages, starts = [], [], {}
    scores = {m: Counter() for m in MODES}
    for seed, rival, role in keys:
        common = dict(start=seed, opponent=NAMES[rival], role=role)
        other = "chaser" if role == "evader" else "evader"
        pair = common.copy()
        for mode in MODES:
            path = directory / mode / f"{rival}_{role}_{seed}.json"
            r = json.loads(path.read_text())
            if (r["seed"], r["opponent"], r["role"], r["flat"]) != (seed, rival, role, mode == "floor"):
                raise ValueError(f"Wrong game for {path}")
            if r["starts"] != starts.setdefault(seed, r["starts"]):
                raise ValueError(f"Different initial conditions at start {seed}")
            check_motion(r, path.with_suffix(".npz"), line)
            if mode == "floor" and r["attempts"]:
                raise ValueError(f"Unexpected technical route in {path}")
            for t, a in zip(r["observation"]["trials"], r["attempts"], strict=True):
                passages.append(dict(**common, **trial(t, a, r["steps"])))
            outcome = r["outcome"]
            pair[mode + "_outcome"] = outcome
            pair[mode + "_s"] = f"{scoring.free(r, 30.0):.3f}"
            s = scores[mode]
            s["wins"] += int(scoring.caught(r) == (role == "chaser"))
            s["tags"] += int(role == "chaser" and outcome == "tag")
            s["escapes"] += int(role == "evader" and outcome == "evaded")
            s["opponent_losses"] += int(outcome.startswith(other + " "))
            s["falls"] += int("fall" in r["events"] or outcome == role + " fell")
            s["exits"] += int("exit" in r["events"] or outcome == role + " out")
        games.append(pair)
    write(directory / "matched-games.csv", games, list(games[0]))
    # Keep the published per-opponent order for comparing CSV files directly.
    order = {label: i for i, label in enumerate(NAMES.values())}
    passages.sort(key=lambda r: order[r["opponent"]])
    write(directory / "passages.csv", passages, FIELDS)
    report = dict(
        starts=len(starts),
        pairs=len(games),
        attempts=len(passages),
        recovery=Counter(p["recovery"] for p in passages),
        passed=sum(p["physical_check"] and p["recovery"] == "stable" for p in passages),
    )
    margins = {}
    for mode in MODES:
        # The product in run.py orders games by start, opponent, then chaser and evader.
        times = np.array([float(r[mode + "_s"]) for r in games]).reshape(len(starts), -1, 2)
        chase, escape = times.mean(axis=(0, 1))
        margins[mode] = (times[:, :, 1] - times[:, :, 0]).mean(axis=1)
        gap, tally = margins[mode].mean(), scores[mode]
        report[mode] = dict(
            tally,
            chase_s=round(float(chase), 3),
            evasion_s=round(float(escape), 3),
            margin_s=round(float(gap), 3),
        )
        print(
            f"{mode:6}  {tally['wins']}/{len(games)} wins, chase {chase:.3f} s, evasion {escape:.3f} s, margin {gap:+.3f} s"
        )
    delta = margins["skills"] - margins["floor"]
    report["gain_s"] = round(float(delta.mean()), 3)
    if len(delta) > 1:
        rng = np.random.default_rng(421)
        samples = np.concatenate([rng.choice(delta, (100, len(delta))).mean(axis=1) for _ in range(100)])
        report["gain_ci95_s"] = np.quantile(samples, [0.025, 0.975]).round(3).tolist()
    (directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Gain {delta.mean():+.3f} s. Passed {report['passed']}/{len(passages)} passage and recovery checks.")
