"""Assemble R19.11 using the identical R18 weights and lane measurements."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
R18 = HERE.parent / "r18"
VERSIONS = json.loads((HERE / "results/versions.json").read_text())
LANES = "f00aa895f4f971b7a373fd53d7c05cb0e4f3311dfafb439bc02da491d1918913"
TREES = ("brain", "parkour_3d", "policies")


def digest(root):
    h = hashlib.sha256()
    for folder in TREES:
        for p in sorted((root / folder).rglob("*")):
            if p.suffix in (".py", ".npz", ".onnx", ".json"):
                h.update(p.relative_to(root).as_posix().encode())
                h.update(p.read_bytes())
    return h.hexdigest()


def build(out, variant="r19"):
    if variant not in (*VERSIONS, "full"):
        raise ValueError(f"Unknown version {variant}")
    if (
        digest(R18) != VERSIONS["r18"]
        or hashlib.sha256((R18 / "qualification.json").read_bytes()).hexdigest() != LANES
    ):
        raise ValueError("Check the R18 runtime and lane measurements")
    out = Path(out).resolve()
    if any(out.is_relative_to(R18 / name) for name in TREES):
        raise ValueError("Choose an output directory outside the source trees")
    out.mkdir(parents=True, exist_ok=False)
    for name in TREES:
        shutil.copytree(R18 / name, out / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(R18 / "qualification.json", out / "qualification.json")
    if variant != "r18":
        for filename in ("brain/contest.py", "brain/shortcut.py", "parkour_3d/runner.py"):
            shutil.copyfile(HERE / filename, out / filename)
        p = out / "brain/contest.py"
        if variant == "floor-belief":
            p.write_text(p.read_text() + "\nContest.skills = False\n")
        elif variant in {"lure", "full"}:
            flag = "lure" if variant == "lure" else "probe"
            p.write_text(p.read_text().replace(f"    {flag} = False", f"    {flag} = True"))
        elif variant in {"keep-ground", "keep-vault"}:
            patch = HERE / "tests" / (variant + ".patch")
            subprocess.run(
                ["patch", "--quiet", "--batch", "--fuzz=0", "-p1", "-i", str(patch)], cwd=out, check=True
            )
    if variant in VERSIONS and digest(out) != VERSIONS[variant]:
        raise ValueError(f"Unexpected files for {variant}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant", choices=VERSIONS, default="r19")
    args = parser.parse_args()
    print(args.variant, digest(build(args.out, args.variant)))
