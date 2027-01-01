"""Run the local R19.11 games on the 12 m Quad. Only development starts are accepted."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import games
from build import HERE, R18, VERSIONS, build

TABLES = HERE / "results"
ROLES = ("chaser", "evader")
PEERS = ("r19", "r18", "r18-floor", "keep-ground", "keep-vault")
BOTH = ("rules_s2", "rules_sprint", "mpcmap_sprint", "r18", "r18-floor")
READERS = ("cut_sprint", "patient_sprint")
DEMO = [
    ("r19", "r19", "evader", 95032),
    ("lure", "r19", "evader", 95032),
    ("lure", "keep-ground", "evader", 95032),
    ("r19", "r19", "chaser", 92263),
    ("r19", "r18", "chaser", 99860),
]


def check():
    for directory in (R18, HERE):
        for line in (directory / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split("  ", 1)
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Check the release file {name}")
    for name, expected in json.loads((TABLES / "upstream.json").read_text()).items():
        p = games.WCT_ROOT / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Check {name} in the pinned upstream checkout")
    print("Release and upstream files match.")


def schedule(a):
    if a.group == "demo":
        return DEMO
    if a.group == "self":
        return [
            ("r19", "r19", "chaser", seed)
            for first, n in [(92100, 256), (93000, 256), *((s, 64) for s in range(97600, 98000, 100))]
            for seed in range(first, first + n)
        ]
    if a.group == "forks":
        return [
            (actor, other, "evader", s)
            for s in (*range(94120, 94152), *range(95000, 95064))
            for actor in ("r19", "lure", "floor-belief")
            for other in (("r19",) if actor == "floor-belief" else ("r19", "keep-ground", "keep-vault"))
        ]
    if a.group == "compare":
        return [
            (actor, other, role, seed)
            for seed in range(94120, 94152)
            for other in (*BOTH, *READERS)
            for role in ROLES
            if other in BOTH or role == "evader"
            for actor in ("r18", "r19")
        ]
    if a.group == "readers":
        return [
            ("lure", other, "evader", seed)
            for seed in range(94120, 94152)
            for other in ("rules_s2", "rules_sprint", *READERS)
        ]
    if not (4000 <= a.first < 100000 and 0 < a.count <= 100000 - a.first):
        raise ValueError("Choose development starts from 4000 to 99999")
    if a.opponent in READERS and a.role != "evader":
        raise ValueError("The interception tests are for evaders")
    return [(a.version, a.opponent, a.role, s) for s in range(a.first, a.first + a.count)]


def one(task):
    from verify import signature

    out, key, start = task
    version, other, role, seed = key
    src = out / "controllers" / version
    cal = src / "qualification.json"
    dest = out / version / other
    dest.mkdir(exist_ok=True, parents=True)
    if other in PEERS:
        opp = out / "controllers" / ("r18" if other == "r18-floor" else other)
        args = (
            src,
            cal,
            False,
            opp,
            opp / "qualification.json",
            other == "r18-floor",
            role,
            seed,
            start,
            30.0,
            dest,
        )
        row = games._run_dual_game(args)
        prefix = "dual"
    else:
        args = (src, cal, other, role, seed, start, False, 30.0, dest, None)
        row = games._run_single_game(args)
        prefix = other
    file = dest / f"{prefix}_{role}_{seed}.npz"
    return (*key, row["outcome"], row["seconds"], signature(file))


def simulate(jobs, dest, workers, compare):
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    variants = {v for v, _, _, _ in jobs} | {op for _, op, _, _ in jobs if op in PEERS}
    for name in sorted(variants - {"r18-floor"} | ({"r18"} if "r18-floor" in variants else set())):
        build(dest / "controllers" / name, name)
    seeds = sorted({s for *_, s in jobs})
    starts = {}
    for s in seeds:
        if str(s) not in starts:
            end = s
            while end + 1 in seeds:
                end += 1
            starts.update(games.dev_starts(s, end - s + 1))
    print(f"Playing {len(jobs)} games from {len(seeds)} starts.", flush=True)
    tasks = [(dest, key, starts[str(key[-1])]) for key in jobs]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(one, tasks))
    names = ("version", "opponent", "role", "seed", "outcome", "seconds", "sha256")
    with (dest / "traces.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)
    wins = Counter()
    for v, other, role, s, verdict, seconds, _ in rows:
        caught = verdict in ("tag", "evader fell", "evader out")
        wins[v] += int(caught == (role == "chaser"))
        if len(rows) <= 12:
            print(v, other, role, s, verdict, seconds)
    print("Wins by tested controller", dict(wins))
    if compare:
        with (TABLES / "traces.csv").open() as f:
            expected = {(v, o, r, int(s)): (y, float(t), h) for v, o, r, s, y, t, h in list(csv.reader(f))[1:]}
        bad = [row[:4] for row in rows if expected.get(row[:4]) != row[4:]]
        if bad:
            raise ValueError(f"{len(bad)} different scores or trajectories. First difference at {bad[0]}")
        print(f"Scores and all recorded arrays match for {len(rows)} games.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("check", "demo", "compare", "self", "forks", "readers", "play"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--version", choices=VERSIONS, default="r19")
    p.add_argument("--opponent", choices=(*games.OPPONENTS, *PEERS), default="r19")
    p.add_argument("--role", choices=ROLES, default="evader")
    p.add_argument("--first", type=int, default=95032)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    check()
    if a.group != "check":
        if a.out is None or a.workers <= 0:
            p.error("Provide a new output directory and a positive worker count")
        simulate(schedule(a), a.out, a.workers, a.group != "play")


if __name__ == "__main__":
    main()
