"""Run the R18 preview on CPU. See README.md for setup and example commands."""

import argparse
import itertools
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "sim"))

RIVALS = ("rules_s2", "mpcmap_s2", "mpcmap_platforms")


def games(out, first, count, rivals, workers, validate):
    import match
    import scorecard
    import verify

    starts = match.dev_starts(first, count)
    keys = list(itertools.product(range(first, first + count), rivals, match.ROBOTS))
    jobs = []
    for route in ("floor", "skills"):
        (out / route).mkdir()
        for seed, opponent, role in keys:
            jobs.append((opponent, role, seed, starts[str(seed)], route == "floor", out / route))
    print(f"Playing {len(jobs)} games on {len(starts)} starts with {workers} workers.", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(match.play, jobs))
    scorecard.compare(out, keys)
    if validate:
        verify.traces(out, [p.with_suffix(".npz") for p in results])
        verify.tables(out, keys)


def course(out, first, count, workers, validate):
    import obstacle_course
    import verify

    directory = out / "course"
    rows = obstacle_course.run(directory, first, count, workers)
    if validate:
        verify.course(directory, rows)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    cmds.add_parser("check", help="Check file hashes, lane measurements and model outputs")
    for name, desc in [
        ("demo", "Four games and the seven-stage course from the films, with verification"),
        ("compare", "Reproduce all 96 pairs, with verification"),
        ("measure", "Recheck the 11 measured directions, 256 trials each"),
        ("play", "Play a custom batch on development starts, with and without shortcuts"),
        ("course", "Run the seven-stage course"),
    ]:
        p = cmds.add_parser(name, help=desc)
        p.add_argument("out", type=Path, help="New directory for the trajectories and results")
        p.add_argument("--workers", type=int, default=4)
        if name in ("play", "course"):
            p.add_argument("--first", type=int, default=95287 if name == "course" else 80512)
            p.add_argument("--n", type=int, default=1, help="Number of consecutive starts")
            p.add_argument(
                "--verify", action="store_true", help="Require an exact match with the original traces"
            )
        if name == "play":
            p.add_argument("--opponents", nargs="+", choices=RIVALS, default=RIVALS)
    a = parser.parse_args()
    if a.action == "check":
        return a
    if a.workers < 1 or a.out.exists():
        parser.error("Use at least one worker and a new output directory.")
    if a.action in ("play", "course"):
        if not 4000 <= a.first < a.first + a.n <= 100000:
            parser.error("Use a positive count and development starts from 4000 through 99999.")
        lo, hi = (95000, 95384) if a.action == "course" else (80500, 80516)
        if a.verify and not lo <= a.first < a.first + a.n <= hi:
            parser.error(f"Reference starts for this test are {lo} through {hi-1}.")
    if a.action == "play" and len(a.opponents) != len(set(a.opponents)):
        parser.error("List each opponent once.")
    return a


def main():
    a = parse()
    if not os.environ.get("WCT_ROOT"):
        raise SystemExit("Set WCT_ROOT to the upstream Benchmark_WCT directory. See README.md.")
    import check

    if a.action in ("check", "demo", "compare", "measure") or getattr(a, "verify", False):
        check.verify()
    if a.action == "check":
        return
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    if a.action == "demo":
        games(a.out, 80512, 1, ["mpcmap_platforms"], a.workers, True)
        course(a.out, 95287, 1, 1, True)
    elif a.action == "compare":
        games(a.out, 80500, 16, RIVALS, a.workers, True)
    elif a.action == "measure":
        from measure import measure

        measure(a.out, a.workers)
    elif a.action == "play":
        games(a.out, a.first, a.n, a.opponents, a.workers, a.verify)
    elif a.action == "course":
        course(a.out, a.first, a.n, a.workers, a.verify)
    print("Results in", a.out)


if __name__ == "__main__":
    main()
