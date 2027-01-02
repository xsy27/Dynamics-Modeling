"""Repeat the R19.11 comparison with a slower opponent feed. Internal decisions are unchanged."""

import argparse
import csv
import multiprocessing as mp
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cadence import RATES, Track, due

RELEASE = Path(os.environ.get("AGILE_RELEASE", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(RELEASE / "r19"))
import run as original
from run import games


def play(task):
    """Apply an observation boundary to the tested side only. The opponent is identical in each pair."""
    root, hz, method, name, role, seed, start = task
    out = root / f"{method}-{hz}"
    load = games._load_isolated_stack
    sensors = []

    def masked(tag, src):
        mods = load(tag, src)
        if tag == "B":
            return mods
        channel = Track(hz, method)
        sensors.append(channel)

        class Masked(mods["runner"].Runner):
            def command(self, step, pose, speed, other):
                obs = other if due(step, hz) else None
                return super().command(step, pose, speed, channel.update(step, obs))

        mods["runner"].Runner = Masked
        return mods

    games._load_isolated_stack = masked
    try:
        row = original.one((out, ("r19", name, role, seed), start))
    finally:
        games._load_isolated_stack = load
    (track,) = sensors
    return (hz, method, *row, track.count, track.t + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rates", type=int, nargs="+", choices=RATES, default=[50, 2])
    parser.add_argument("--method", choices=("hold", "linear"), default="hold")
    parser.add_argument("--count", type=int, default=32, choices=range(1, 33))
    parser.add_argument("--opponents", nargs="+", choices=(*original.BOTH, *original.READERS),
                        default=(*original.BOTH, *original.READERS))
    a = parser.parse_args()
    original.check()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = range(94120, 94120 + a.count)
    starts = games.dev_starts(seeds.start, len(seeds))
    for hz in a.rates:
        root = out / f"{a.method}-{hz}" / "controllers"
        for v in ("r18", "r19"):
            original.build(root / v, v)
    with (original.TABLES / "traces.csv").open() as f:
        ref = {(r["opponent"], r["role"], int(r["seed"])): r["sha256"] for r in csv.DictReader(f)
               if r["version"] == "r19"}
    tasks = [(out, hz, a.method, other, role, s, starts[str(s)]) for s in seeds for other in a.opponents
             for role in original.ROLES if role == "evader" or other in original.BOTH for hz in a.rates]
    print(len(tasks), "games for", a.rates, a.method, flush=True)
    wins, incidents = Counter(), Counter()
    with (out / "traces.csv").open("w", newline="") as f, ProcessPoolExecutor(
        a.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("hz", "method", "version", "opponent", "role", "seed", "outcome", "seconds",
                         "sha256", "samples", "steps"))
        for i, row in enumerate(pool.map(play, tasks), start=1):
            hz, _, _, other, role, seed, end, _, fingerprint, n, steps = row
            if hz == 50 and ref[other, role, seed] != fingerprint:
                raise RuntimeError(f"Changed frozen trajectory at {other}, {role}, {seed}")
            assert n == 1 + (steps - 1) * hz // 50
            wins[hz] += int((end in ("tag", "evader out", "evader fell")) == (role == "chaser"))
            incidents[hz] += int(end in (role + " out", role + " fell"))
            writer.writerow(row)
            f.flush()
            if i % 96 == 0 or i == len(tasks):
                print(i, "wins", dict(wins), "falls or exits", dict(incidents), flush=True)


if __name__ == "__main__":
    main()
