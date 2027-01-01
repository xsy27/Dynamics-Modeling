"""Crossing qualification for new lanes, using the original physical trial and referee."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from agile import ROOT
import combo
import numpy as np


def run(job):
    source, lane, seeds = job
    import single as a
    import crossings

    name = a.ROBOT
    p = source / "policies"
    loco = p / "agile_wct_v11"
    w, _ = a.svm.build(
        a.svm.Release(a.svm.ASSETS, str(loco)), str(a.WCT / "arena/wct_quad_v4.xml"), (name,), "training"
    )
    ctl = a.MultiSkillController(
        loco,
        crouch_dir=p / "parkour_v108_squat_run",
        step_jump_dir=p / "parkour_v12_pad_cross",
        front_roll_dir=p / "parkour_v104_front_roll_a",
    )

    def think(data, cmd):
        v, h, j = cmd
        return ctl.step_control(w.model, data, w.pilots[name].at, v, cmd_z=h, use_step_jump=j)

    w.pilots[name].think = think
    parts = a.terrain.arena(w.model, (name,))[0]
    line = tuple(b + a.terrain.LINE for b in a.terrain.extent(w.model))
    rows = []
    for s in seeds:
        r = a.trial(w, ctl, parts, line, crossings.LANES[lane], s, False)
        rows.append(dict(seed=s, **r))
    return lane, rows


def standard(a):
    assert a.first >= 4000 and a.first + a.n <= 100000
    src = a.source.resolve()
    from hashlib import sha256

    import crossings

    keys = ["agile_wct_v11", "parkour_v108_squat_run", "parkour_v12_pad_cross", "parkour_v104_front_roll_a"]
    policies = [crossings.fingerprint(src / "policies" / k) for k in keys]
    raw = {"policies": policies, "original": False, "lanes": {}}
    files = [p for p in (src / "parkour_3d").glob("*.py") if p.name not in ("runner.py", "routes.py")]
    raw["source_files"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    seeds = list(range(a.first, a.first + a.n))
    requested = a.only or [
        k
        for k in crossings.LANES
        if k not in getattr(crossings, "EXCLUDED", {"plate-east"}) and k not in getattr(crossings, "COMBOS", {})
    ]
    jobs = [(src, k, seeds[i : i + 8]) for k in requested for i in range(0, len(seeds), 8)]
    groups = {k: [] for k in requested}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, rows in ex.map(run, jobs):
            groups[k].extend(rows)
    for k, rows in groups.items():
        good = [r["seconds"] for r in rows if r["result"] == "clean"]
        room = [r["headroom"] for r in rows if r["headroom"] is not None]
        z = dict(
            outcomes=dict(Counter(r["result"] for r in rows)),
            trials=len(rows),
            success=len(good),
            median_time_s=round(float(np.median(good)), 3) if good else None,
            p05_clearance_m=round(float(np.percentile(room, 5)), 4) if room else None,
        )
        print(k, z, flush=True)
        raw["lanes"][k] = dict(z, rows=rows)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(raw, indent=1))


def measure(out, workers):
    """Use the same 256 starts per direction as the frozen R18 qualifying runs."""
    first = 92000
    trial = argparse.Namespace(
        source=ROOT, first=first, n=256, workers=workers, only=None, save=False, out=out / "standard.json"
    )
    standard(trial)
    trial.base = trial.out
    trial.out = out / "qualification.json"
    combo.main(trial)
    expected = json.loads((ROOT / "qualification.json").read_text())
    actual = json.loads(trial.out.read_text())
    if actual != expected:
        changes = [k for k, v in expected["lanes"].items() if actual["lanes"].get(k) != v]
        raise ValueError(f"Qualification changed. Directions with different measurements: {changes}")
    print("All 2,816 measurements match in 11 directions.")
