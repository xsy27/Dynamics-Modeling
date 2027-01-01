# R19.11 · Joint pursuit and evasion

[Film](https://raw.githubusercontent.com/xsy27/Dynamics-Modeling/media/pr-34/r19-quad.mp4) · [Motion policies](../r18/policies) · [Planner networks](../r18/brain) · [Weight hashes and training provenance](../r18/models.json) · [Model card](../r18/MODEL_CARD.md) · [Paired games](results/games.csv)

R19.11 uses the same learned models as R18. The changes are in [opponent tracking and escape choices](brain/contest.py), [the first vault decision](brain/shortcut.py) and [approach, braking and landing](parkour_3d/runner.py). The controller compares ground and obstacle routes, allows the opponent to turn back, and checks the predicted exit again after the first crossing. The timing estimates are heuristic. The runner never receives a seed, the opponent name, its planned action, referee events or a future pose.

## Try the recorded games

Keep the adjacent `r18/` directory. From `r19/` use Linux x86-64, GNU patch and Python 3.11. No GPU or language model is needed for the five examples. On an existing RobotWCT install, set `WCT_ROOT` to the absolute path of `Benchmark_WCT` at [c9848778](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/c9848778e6e10b139086d666a5734007f98018c8/Benchmark_WCT) with the SVM assets installed. Use the same Python versions as [R18](../r18/requirements.txt).

```bash
python report.py
python run.py check
python run.py demo runs/demo
```

The first command only reads the included tables. The demo records a fresh pair of G1 bodies, joint states and controller actions for each game, then checks scores and array hashes. The film opens with the two interceptions at simulation time 17 s. It then compares the first two 95032 games. One side freezes when its game ends.

| Start | What changes | Result on the development machine |
|---|---|---|
| 99860 | R19.11 chases R18 | Tag at 28.72 s |
| 92263 | Both use R19.11 | Tag at 29.81 s |
| 95032 | Default escape against R19.11 | Tag at 24.53 s |
| 95032 | Same chaser, experimental inside cut | Free at 30 s |
| 95032 | Same cut, force the chaser's first choice to stay on the floor | Tag at 24.87 s |

This is a selected example. The last game isolates the chaser's opening decision. It can still duck under the bench or change course afterwards. In the inside-cut escape, the chaser's left shin briefly touches the floor between 3.54 and 3.84 s after the vault. The referee recorded no fall.

## Set up from scratch

Run the following in `r19/`, then use the commands above. RobotWCT supplies the arena, the robot and the baseline programs. The archive contains the two small planner networks, 12 motion actors for the joint system and a separate actor for the R18 training course. No third-party model weights are bundled.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../r18/requirements.txt
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git upstream
git -C upstream sparse-checkout set --cone Benchmark_WCT/arena Benchmark_WCT/benchmark   Benchmark_WCT/humanoid Benchmark_WCT/examples Benchmark_WCT/policy   Benchmark_WCT/policies/wct_platforms Benchmark_WCT/policies/wct_platforms_sprint   Benchmark_WCT/data/wct_moves_robust_s2 Benchmark_WCT/data/wct_platforms Benchmark_WCT/data/wct_platforms_sprint
git -C upstream fetch --depth 1 origin c9848778e6e10b139086d666a5734007f98018c8
git -C upstream checkout --detach FETCH_HEAD
export WCT_ROOT="$PWD/upstream/Benchmark_WCT"
python "$WCT_ROOT/humanoid/fetch_svm.py"
```

## Reproduce the comparisons

Use a new output directory for every command. There are four workers by default. `--workers 1` works too. `build.py` assembles the published runtime in a new directory and checks it against the [tested hashes](results/versions.json). It uses R19.11 by default. The unchanged weights, motion implementations and [nine enabled directions](../r18/qualification.json) come from the R18 directory.

```bash
python test_contest.py
python build.py runs/controller
python run.py compare runs/compare --workers 8
python run.py forks runs/forks --workers 8
python run.py readers runs/readers --workers 8
python run.py self runs/self --workers 8
python run.py play runs/other --version r19 --opponent r18 --role chaser --first 96000 --count 2
```

- `compare` runs both versions in the 384 paired CPU conditions, 768 games in total. These include two fixed rules opponents, Map MPC, floor-only and multi-skill R18, and two local [interception policies](readers.py). R18 won 308/384 and R19.11 won 334/384. The other 64 conditions per version in the overall table involved a separately hosted Qwen3.5-2B game model. The results include them. The CPU command omits those games. No model service, replies or prompts are included.
- `forks` plays 672 games. For each of 96 starts, compare the default, `floor-belief` and `lure` evaders against one R19.11 chaser. Also play default and lure against each of the two forced opening choices. Only the chaser's first vault choice is constrained, subject to a feasible run-up. [32 starts](results/forks-94120.csv) · [64 starts](results/forks-95000.csv).
- `readers` plays the optional inside cut against four chasers at the same 32 starts. Compare with the default evader in `compare`. Against an early interceptor escapes fell from 22 to 19. Against the patient interceptor they rose from 20 to 21. The default leaves the inside cut off.
- `self` runs both sides on R19.11. Of 768 games, 216 ended in a tag, 552 in a full escape and none in a fall or exit. On the 256 new starts there were only 64 tags. Chasing a rival with the same skills is still difficult.
- `play` accepts other development starts from 4000 to 99999. It does not require a reference trajectory. For all other commands the hashes are checked after the games. A mismatch on different hardware is possible. The output files remain available for inspection. The reference machine used a Ryzen Threadripper PRO 7975WX with AVX-512.

## Reading the results

These are development tests on one calibrated 12 m Quad with the V2 referee. The joint controller sees its own pose and velocity and the rival's XY at 50 Hz. Ordinary opponents set goals at 2 Hz. Both robots actuate at 50 Hz. Simulation waits for decisions. These games have no official ranking. The [V11 league draft](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/34) uses fixed rules on both sides and a different, blind controller interface.

Each of 32 starts (94120–94151) has six chase and eight evasion conditions. They were first used after freezing R19.10 and reused for this R19.11 regression. A tag or evader fall or exit counts for the chaser. A full escape or a chaser fall or exit counts for the evader. Role conditions share starts and can share a physical game. The other tests below do not add to the denominator.

| Opponent | R18 wins | R19.11 wins |
|---|---:|---:|
| Fixed rules with S2 or Sprint | 122/128 | 124/128 |
| Map MPC with Sprint | 57/64 | 59/64 |
| Fine-tuned Qwen with Sprint | 60/64 | 62/64 |
| R18 limited to ground routes | 60/64 | 62/64 |
| Multi-skill R18 | 32/64 | 47/64 |
| Two local interceptors, evasion only | 37/64 | 42/64 |
| **Total** | **368/448** | **396/448** |

The biggest change was chasing multi-skill R18, from 3 to 16 wins in 32 starts. Chasing Qwen was slower, from 8.14 to 9.45 s with misses scored at 30 s, and lost a win. Dropping every pair where either robot had a fall or exit in either version gives 363 to 390 wins out of 441. R19.11 itself recorded no falls or exits. [All role results](results/games.csv) · [By-start bootstrap intervals](results/aggregate.json) · [Exact starting poses](results/starts.json).

With the same R19.11 pursuer, enabling the new estimate of the pursuer's ability to cross obstacles raised escapes from 14 to 23 out of 32, and from 28 to 42 out of 64 (95000–95063). Both sides could always execute their skills. The additional inside cut yielded 24 and 48 escapes. It changed the pursuer's opening choice on eight and seven starts respectively. Compared with restoring its old choice while keeping the cut, those changes cost one win in the first group and added five in the second. Four of those five were wins on the default route too. Only 95032 turned a loss into a win that depended on the change of chase.

In the [566 skill starts](results/actions.csv), 528 physically cleared the obstacle. 444 had both a crossing and a passing recovery check 1.52 s after arrival. Seventy lacked confirmed arrival and 52 were cut short before the check. Passing requires root height at least 0.65 m, upright component at least 0.85 and no more than 0.20 m of backtracking at the check. It allows transient ground contacts.

Self-play used 92100–92355 and 64 starts each from 97600, 97700, 97800 and 97900 for regression, plus 93000–93255 for the new check. Start 99860 is a separate demonstration. [Trajectory fingerprints](results/traces.csv) cover the games reported here. The fingerprint uses the recorded arrays, independent of file timestamps and compression. The comparisons read these fingerprints only after simulation.

## Optional film

Set `G1_XML` to the visual mesh XML described in [R18 rendering](../r18/README.md#optional-rendering). After `demo`, use `python replay.py runs/demo my-film.mp4` with FFmpeg, DejaVu Sans and a MuJoCo graphics backend. The published MP4 was re-encoded at CRF 20. Only the camera is smoothed.
