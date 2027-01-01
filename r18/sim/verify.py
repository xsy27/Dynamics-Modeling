"""Compare a finished replay with measurements of the original run, outside the game loop."""

import csv
import hashlib
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def signature(archive):
    """Hash array contents, independent of NPZ timestamps, file order and compression."""
    h = hashlib.sha256()
    with np.load(archive, allow_pickle=False) as record:
        for name in sorted(record.files):
            a = record[name]
            h.update(f"{name} {a.dtype.str} {a.shape}\n".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def traces(directory, paths):
    expected = json.loads((REFERENCE / "traces.json").read_text())
    bad = []
    for path in paths:
        key = path.relative_to(directory).as_posix()
        if expected.get(key) != signature(path):
            bad.append(key)
    if bad:
        raise ValueError(
            f"{len(bad)} traces differ from the release or lack a reference. First mismatch at {bad[0]}"
        )
    print(f"All arrays match in {len(paths)} trajectories.")


def course(directory, trials):
    expected = json.loads((REFERENCE / "course.json").read_text())
    for t in trials:
        values = [t["status"], t["clean"], t["seconds"]]
        if expected.get(str(t["seed"])) != values:
            raise ValueError(f"Course results differ at start {t['seed']}")
    paths = [directory / f"{t['seed']}.npz" for t in trials]
    traces(directory.parent, paths)


def tables(directory, keys):
    """Compare the indicated subset, including every attempt in each game."""
    from scorecard import NAMES

    def group(path):
        rows = defaultdict(list)
        with path.open() as stream:
            for row in csv.DictReader(stream):
                key = (int(row["start"]), row["opponent"], row["role"])
                rows[key].append(row)
        return rows

    selected = {(s, NAMES[n], r) for s, n, r in keys}
    for name in ("matched-games.csv", "passages.csv"):
        records = group(REFERENCE.parents[1] / name)
        expected = {k: records[k] for k in selected if k in records}
        actual = group(directory / name)
        if expected != actual:
            raise ValueError(f"Results differ from the public {name}")
    print(f"All {len(selected)} pairs and their passage checks match the published tables.")
