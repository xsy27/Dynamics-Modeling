# R18 · Run the preview

A local two-robot experiment for [RobotWCT V2](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/a6716eadb0aa80b89c7116f3c84d0671260cc6bb/Benchmark_WCT). Run the four games from the split-screen film and the seven-obstacle course with one command. The simulation runs on CPU.

[How the controller works](MODEL_CARD.md) · [Weights and hashes](models.json) · [Results and films](../README.md) · [V11 submission](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/34)

## Set up

Use Linux x86-64, Git and Python 3.11. Keep the two CSV files in the parent directory. Run these commands **from this `r18/` directory**. The virtual environment and upstream checkout below are local to this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you already have RobotWCT set up at `a6716ead`, set `WCT_ROOT` to its absolute `Benchmark_WCT` path and skip the next block. Otherwise fetch the necessary directories and use upstream's own installer for its robot assets.

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git upstream
git -C upstream sparse-checkout set --cone Benchmark_WCT/arena Benchmark_WCT/benchmark \
  Benchmark_WCT/humanoid Benchmark_WCT/examples Benchmark_WCT/policy \
  Benchmark_WCT/policies/wct_platforms Benchmark_WCT/data/wct_moves_robust_s2 \
  Benchmark_WCT/data/wct_platforms
git -C upstream fetch --depth 1 origin a6716eadb0aa80b89c7116f3c84d0671260cc6bb
git -C upstream checkout --detach FETCH_HEAD
export WCT_ROOT="$PWD/upstream/Benchmark_WCT"
python "$WCT_ROOT/humanoid/fetch_svm.py"
```

## Try the two films

```bash
python run.py check
python run.py demo runs/demo
```

The demo runs the floor and obstacle routes in both roles against Map MPC with Platforms at 80512. It then runs the continuous course at 95287. Expect time to tag to change from 20.510 to 14.045 s and time free from 16.460 to 30.000 s. The course takes 41.46 s in simulation. These are selected examples.

The program checks the recorded state and command arrays, the game results and every passage observation in the public tables. It reads the reference traces' hashes after the runs. The planner receives neither the results nor the starts' identifiers. There are no remote model calls. The example MPC brain runs in a local process.

## Reproduce the measurements

Use a new output directory each time. The default is four workers. Lower `--workers` to reduce memory use. A single worker is enough for all commands.

```bash
python sim/test_preview.py
python run.py compare runs/pairs --workers 4
python run.py measure runs/lanes --workers 4
python run.py course runs/course --first 95000 --n 384 --workers 4 --verify
```

| Command | Scope | Expected on the tested machine |
|---|---|---|
| `compare` | 16 starts × 3 opponents × 2 roles × 2 route settings | 52 wins with floor routes, 95 with all routes, each out of 96 |
| `measure` | 11 directions × 256 perturbed approaches | 9 enabled, 2 disabled |
| `course` above | 384 initial poses on one fixed course | 384 clean finishes, median 45.32 s |

`compare` writes `matched-games.csv`, `passages.csv` and `summary.json`. The summary gives the gain in margin and its 95% interval, resampling starts with both roles and all opponents together. Each game has a JSON record and an NPZ archive containing poses, commands, policy modes and joint targets. `measure` writes a separate `qualification.json` and compares every measurement with the original. It leaves the route list used by the planner untouched.

`check` verifies the release, model and upstream file hashes and exercises every actor. `demo`, `compare` and `measure` include that check. The original traces were recorded on a Ryzen Threadripper PRO 7975WX with AVX-512. Floating-point differences on other machines can affect a contact or a later decision. Verification reports any difference and keeps the new records for inspection. It has no effect on official replays.

## Try other starts

```bash
python run.py play runs/new-games --first 81200 --n 2 --opponents rules_s2 mpcmap_platforms
python run.py course runs/new-course --first 95400 --n 1
```

Use development starts from 4000 through 99999. `play` accepts `rules_s2`, `mpcmap_s2` and `mpcmap_platforms`. With no opponent list it uses all three. It always plays both roles with both route settings. Add `--verify` only for the published starts, 80500–80515 for games and 95000–95383 for the course. The other starts have no reference hashes.

## Optional rendering

The films are in the [parent directory](../README.md). To render your own, install FFmpeg with libx264 and DejaVu Sans, and provide the Unitree G1 visual XML and adjacent meshes from mjlab 1.6.0. Set `G1_XML` to the absolute path of `mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml`. The camera follows recorded joint positions. Rendering only requires a MuJoCo graphics backend. For a headless machine with EGL, set `MUJOCO_GL=egl`.

```bash
for role in chaser evader
do
    file="mpcmap_platforms_${role}_80512.npz"
    python render/pair.py "runs/demo/floor/$file" "runs/demo/skills/$file" "runs/demo/$role.mp4"
done
python render/course.py runs/demo/course/95287.npz runs/demo/seven.mp4
```

## Scope

R18 combines a brain and controller. It reads a calibrated Quad map, its own pose and speed, and the opponent's position at 50 Hz. The opponent chooses a goal at 2 Hz. Both robots actuate at 50 Hz while the world waits for decisions. These local results do not qualify for either leaderboard. The official V11 entry uses the fixed rules on both sides. V11 alone has no certified platform crossing.

The preview includes inference, measurement, verification and rendering code. It omits training datasets, optimizer states, external opponents and third-party robot assets. See the [model card](MODEL_CARD.md) and [notice](../NOTICE).
