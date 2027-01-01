"""Recount the published local comparisons. Uses only the Python standard library."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
NORMAL = {"tag", "evaded"}
CAUGHT = {"tag", "evader fell", "evader out"}
NAMES = {"peer": "r18", "peer_floor": "r18-floor"}


def rows(file):
    with (ROOT / file).open(newline="") as src:
        yield from csv.DictReader(src)


def require(test, where):
    if not test:
        raise ValueError(f"Inconsistent data at {where}")


def won(end, role):
    require(end in CAUGHT | {"evaded", "chaser out", "chaser fell"}, end)
    return int((role == "chaser") == (end in CAUGHT))


def trace_index():
    data = {}
    for r in rows("traces.csv"):
        key = (r["version"], r["opponent"], r["role"], int(r["seed"]))
        require(key not in data and len(bytes.fromhex(r["sha256"])) == 32, key)
        data[key] = r["outcome"], float(r["seconds"])
    return data


def score(data):
    starts = set(range(94120, 94152))
    keys = set()
    tally = defaultdict(Counter)
    for g in rows("games.csv"):
        group = g["opponent"]
        role = g["role"]
        key = group, role, int(g["seed"])
        require(key not in keys and key[-1] in starts, key)
        keys.add(key)
        clean = all(g[k + "_outcome"] in NORMAL for k in ("old", "new"))
        require(int(clean) == int(g["clean"]), key)
        groups = [group, "all"]
        if clean:
            groups.append("no incidents")
        if group != "qwen_sprint":
            groups.append("CPU subset")
        for prefix, version in (("old", "r18"), ("new", "r19")):
            end, seconds = data[version, NAMES.get(group, group), role, key[-1]]
            require((end, seconds) == (g[prefix + "_outcome"], float(g[prefix + "_time"])), key)
            require(won(end, role) == int(g[prefix + "_win"]), key)
            for label in groups:
                tally[label][version] += won(end, role)
                tally[label]["games"] += int(prefix == "new")
                tally[label]["incidents"] += int(prefix == "new" and end in {role + " fell", role + " out"})
    require(
        len(keys) == 448
        and all({k[2] for k in keys if k[:2] == label} == starts for label in {k[:2] for k in keys}),
        "pairs",
    )
    print(f"{'Opponent / subset':22} {'R18':>6} {'R19.11':>8} {'Games':>6}")
    for key, g in sorted(tally.items()):
        print(f"{key:22} {g['r18']:6} {g['r19']:8} {g['games']:6}")
    summary = json.loads((ROOT / "aggregate.json").read_text())
    for version, side in (("r18", "before"), ("r19", "after")):
        require(tally["all"][version] == summary[side]["wins"], side)
    print("R19.11 falls and exits", tally["all"]["incidents"])
    for kind, s in summary["after"]["skills"].items():
        actions = [a for a in rows("actions.csv") if a["kind"] == kind]
        crossed = sum(int(a["physical"]) for a in actions)
        stable = sum(int(a["physical"]) for a in actions if a["result"] == "stable")
        require(all((a["opponent"], a["role"], int(a["seed"])) in keys for a in actions), kind)
        require((len(actions), crossed, stable) == (s["attempts"], s["crossed"], s["stable_crossing"]), kind)
        print(kind, "attempts, crossings, stable checks", len(actions), crossed, stable)


def forks(data, start, n):
    totals = Counter()
    for r in rows(f"forks-{start}.csv"):
        seed = int(r["seed"])
        for actor, side in (("r19", "base"), ("lure", "lure")):
            for opponent, choice in (("r19", "auto"), ("keep-vault", "vault"), ("keep-ground", "ground")):
                end, _ = data[actor, opponent, "evader", seed]
                col = side + "_" + choice
                require(end == r[col + "_end"] and won(end, "evader") == int(r[col]), seed)
        restore = int(r["lure_" + r["base_choice"]])
        gain = int(r["lure_auto"]) - restore
        require(gain == int(r["choice_gain"]) and restore == int(r["restored"]), seed)
        totals["switched"] += r["base_choice"] != r["lure_choice"]
        totals["choice gain"] += gain
        totals["ground estimate"] += won(data["floor-belief", "r19", "evader", seed][0], "evader")
        for key in ("base_auto", "lure_auto"):
            totals[key] += int(r[key])
    require({int(r["seed"]) for r in rows(f"forks-{start}.csv")} == set(range(start, start + n)), start)
    print("Evader wins and first-choice effect", start, n, dict(totals))


if __name__ == "__main__":
    index = trace_index()
    score(index)
    forks(index, 94120, 32)
    forks(index, 95000, 64)
    self_games = Counter(end for (v, o, r, _), (end, _) in index.items() if (v, o, r) == ("r19", "r19", "chaser"))
    require(sum(self_games.values()) == 768, "self-play")
    print("Self-play", dict(self_games))
