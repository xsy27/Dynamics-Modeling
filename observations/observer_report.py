"""Check each game and compare slower feeds with the recorded R19.11 trajectories. Standard library only."""

import argparse
import csv
from pathlib import Path
from statistics import mean

RIVALS = ("rules_s2", "rules_sprint", "mpcmap_sprint", "r18", "r18-floor", "cut_sprint", "patient_sprint")
ROLES = ("chaser", "evader")
CAUGHT = {"tag", "evader out", "evader fell"}
OUTCOMES = CAUGHT | {"evaded", "chaser out", "chaser fell"}
HERE = Path(__file__).resolve().parent
STARTS = range(94120, 94152)


def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def game(row):
    return row["opponent"], row["role"], int(row["seed"])


def check(folder, rates, method):
    data = {}
    for r in rows(folder / "traces.csv"):
        hz, steps, n = (int(r[k]) for k in ("hz", "steps", "samples"))
        key = hz, *game(r)
        if (key in data or r["version"] != "r19" or r["method"] != method or r["outcome"] not in OUTCOMES
                or n != 1 + (steps - 1) * hz // 50 or not 1 <= steps <= 1500
                or not 0 <= float(r["seconds"]) <= 30 or len(bytes.fromhex(r["sha256"])) != 32):
            raise ValueError(f"Bad row at {key}")
        data[key] = r
    wanted = {(hz, rival, role, seed) for hz in rates for rival in RIVALS for role in ROLES for seed in STARTS
              if role == "evader" or rival not in RIVALS[-2:]}
    if data.keys() != wanted:
        raise ValueError(f"Unexpected or missing rows, beginning with {sorted(wanted ^ data.keys())[0]}")
    return data


def won(r):
    return (r["outcome"] in CAUGHT) == (r["role"] == "chaser")


def time_free(r):
    return float(r["seconds"]) if r["outcome"] in CAUGHT else 30.0


def describe(data, base, hz, opponents):
    selected = [r for (rate, rival, _, _), r in data.items() if rate == hz and rival in opponents]
    roles = [[r for r in selected if r["role"] == role] for role in ROLES]
    same = [won(base[50, *game(r)]) for r in selected]
    wins = [won(r) for r in selected]
    gained = sum(new and not old for old, new in zip(same, wins))
    lost = sum(old and not new for old, new in zip(same, wins))
    accidents = sum(r["outcome"] in (r["role"] + " out", r["role"] + " fell") for r in selected)
    fields = [selected[0]["method"], hz, sum(wins), len(wins), gained, lost, accidents]
    for group, result in zip(roles, ("tag", "evaded")):
        fields.extend((sum(map(won, group)), sum(r["outcome"] == result for r in group),
                       f"{mean(map(time_free, group)):.2f}" if group else "-"))
    return fields


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "hold")
    p.add_argument("--linear", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    rates = [50, 20, 10, 5, 2]
    base = check(a.folder, rates, "hold")
    if a.reference:
        reference = {game(r): r for r in rows(a.reference) if r["version"] == "r19"}
        for (hz, *key), row in base.items():
            if hz == 50 and any(row[k] != reference[tuple(key)][k] for k in ("sha256", "outcome", "seconds")):
                raise ValueError(f"Changed trajectory for {key}")
    sources = [(base, rates)]
    if a.linear:
        sources.append((check(a.linear, (10, 5, 2), "linear"), (10, 5, 2)))
    print("feed Hz wins games gained lost accidents | chase-wins tags seconds | escape-wins full-escapes seconds")
    for data, hz_list in sources:
        for hz in hz_list:
            print(*describe(data, base, hz, RIVALS))
            if a.detail:
                for rival in RIVALS:
                    print(" ", rival, *describe(data, base, hz, [rival]))
    for data, _ in sources:
        for key, r in data.items():
            if r["outcome"] in (r["role"] + " out", r["role"] + " fell"):
                print(r["method"], *key, r["outcome"], r["seconds"])


if __name__ == "__main__":
    main()
