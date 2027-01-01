"""Reject missing or changed controllers, disabled lanes and unmeasured crossings."""

import hashlib
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from match import ROOT, WCT_ROOT, lanes

LIVE = {
    "bench-south",
    "bench-north",
    "right-south",
    "right-north",
    "left-south",
    "left-north",
    "palm-north",
    "brace-west",
    "far-west",
}


def digest(root):
    root = Path(root).resolve()
    if root.is_file():
        return hashlib.sha256(root.read_bytes()).hexdigest()
    h = hashlib.sha256()
    for d in ("brain", "parkour_3d", "policies"):
        for p in sorted((root / d).rglob("*")):
            if p.suffix in (".py", ".npz", ".onnx", ".json"):
                h.update(str(p.relative_to(root)).encode())
                h.update(p.read_bytes())
    return h.hexdigest()


def verify():
    manifest = ROOT / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected, file = line.split("  ", 1)
        if not (ROOT / file).is_file() or digest(ROOT / file) != expected:
            raise ValueError(f"Release file changed: {file}")
    upstream = json.loads((ROOT / "reference/upstream.json").read_text())
    for name, expected in upstream.items():
        path = WCT_ROOT / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"RobotWCT file missing or changed: {name}. See README.md for the tested version.")
    print(f"{len(upstream)} upstream files match.")
    index = json.loads((ROOT / "models.json").read_text())
    if len(index["brain"]) != 2 or len(index["models"]) != 13:
        raise ValueError("Incomplete model list")
    for item in index["brain"] + index["models"]:
        path = ROOT / item["path"]
        if digest(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Model changed: {path}")
    for item in index["models"]:
        meta = (ROOT / item["path"]).with_name("meta.json")
        if digest(meta) != item["meta_sha256"]:
            raise ValueError(f"Policy metadata changed: {meta}")
    for item in index["brain"]:
        with np.load(ROOT / item["path"]) as z:
            size = sum(z[k].size for k in z if k.startswith(("w", "b")))
            if size != item["parameters"] or not all(np.isfinite(z[k]).all() for k in z):
                raise ValueError("Invalid network tensors")
    report = json.loads((ROOT / "qualification.json").read_text())
    active = {k.name for k in lanes()}
    if active != LIVE:
        raise ValueError(f"Unexpected crossing set: {sorted(active ^ LIVE)}")
    for name, lane in report["lanes"].items():
        trials = lane["rows"]
        counts = Counter(t["result"] for t in trials)
        if counts != lane["outcomes"] or counts["clean"] != lane["success"] or len(trials) != lane["trials"]:
            raise ValueError(f"Inconsistent qualification in {name}")
        if any(t["result"] == "clean" and not (0 < t["seconds"] < 30.0) for t in trials):
            raise ValueError(f"Invalid duration in {name}")
        if len({t["seed"] for t in trials}) != len(trials) or not all(
            4000 <= t["seed"] < 100000 for t in trials
        ):
            raise ValueError(f"Invalid development seeds in {name}")
        print(f"{name:14} {lane['success']:4}/{len(trials)}  {'active' if name in active else 'disabled'}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    policies = sorted((ROOT / "policies").glob("*/policy.onnx"))
    if len(policies) != 12:
        raise ValueError("Missing ONNX policy")
    for p in [*policies, ROOT / "course/summit/policy.onnx"]:
        actor = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        arg = actor.get_inputs()[0]
        data = np.zeros((1, arg.shape[-1]), dtype=np.float32)
        val = actor.run(None, {arg.name: data})[0]
        if val.size != 29 or not np.isfinite(val).all():
            raise ValueError(f"Invalid joint output from {p.parent.name}")
    signal = digest(ROOT)
    if (
        signal != index["runtime_sha256"]
        or digest(ROOT / "qualification.json") != index["qualification_sha256"]
    ):
        raise ValueError("The runtime or lane measurements differ from the tested version")
    print(f"Stack {signal}")
    print(f"{len(policies)} ONNX models plus one course expert, {len(active)} active crossings")


if __name__ == "__main__":
    verify()
