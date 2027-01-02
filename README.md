# R19.11 · What if the chaser can follow you over the obstacle?

[**How often must the robot see its opponent?**](observations/README.md) · A CPU check of R19.11 at five observation rates, 2 January 2027.

[**Run five games on CPU**](r19/README.md) · [**Watch the replay**](https://raw.githubusercontent.com/xsy27/Dynamics-Modeling/media/pr-34/r19-quad.mp4) · [Planner](r19/brain/contest.py) · [Controller](r19/parkour_3d/runner.py) · [Weights](r18/models.json) · [Paired games](r19/results/games.csv)

In the first two chases, orange ducks under a bench, checks where blue is heading and crosses a diagonal brace to cut off the return. The second tag comes with 0.19 s left. The film then compares two escapes from the same start. When orange follows blue through the first opening, blue slips back through the second.

| Local Quad v4 result | R18 | R19.11 |
|---|---:|---:|
| All 448 role and opponent conditions | 368 (82.1%) | 396 (88.4%) |
| Against fixed rules on S2 and Sprint | 122/128 | 124/128 |
| Against a multi-skill R18 | 32/64 | 47/64 |
| As chaser against a multi-skill R18 | 3/32 | 16/32 |

The rows below the total are subsets. This comparison uses the same motion policies on both versions. The planner can now anticipate a rival taking the same shortcut. With one R19.11 chaser fixed, estimating its crossing ability raised escapes from 14 to 23 in 32 games. The inside cut in the film is an optional experiment. It hurt against an early interceptor, so it is off by default.

[PR #34](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/34) enters the blind Agile WCT V11 cerebellum alone. This branch is a separate local study of a joint controller on one calibrated arena. It is outside both rankings. R19.11 shares the weights in `r18/`. Keep both folders together. See [the protocol and limitations](r19/README.md#reading-the-results) and [licences](NOTICE).

To check the tables with the Python standard library, run `python r19/report.py`. To verify the whole download on Linux, run `sha256sum --quiet -c SHA256SUMS` here.

---

## Previous release · R18

[**Run R18 on CPU**](r18/README.md) · [Model card](r18/MODEL_CARD.md) · [Weights and checksums](r18/models.json)

[Two chases from the same start · 53 s](https://raw.githubusercontent.com/xsy27/Dynamics-Modeling/media/pr-34/r18-compare.mp4) · [Seven obstacles in one run · 41 s](https://raw.githubusercontent.com/xsy27/Dynamics-Modeling/media/pr-34/relay-seven.mp4) · [Paired results](matched-games.csv) · [Passage checks](passages.csv)

This was the first public look at an experimental brain and controller built around Agile V11. [RobotWCT draft #34](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/34) submits the blind V11 controller alone. R18 uses extra policies and access to the map. Its results are outside both leaderboards. This branch includes the inference code and weights for both layers, the tests and the films.

[![The orange chaser supports itself on the table, lands and ducks under the ramp.](vault-and-duck.gif)](https://raw.githubusercontent.com/xsy27/Dynamics-Modeling/media/pr-34/r18-compare.mp4)

At development start **80512**, the orange chaser takes a table and a ramp in one movement. It tags the evader at **14.045 s**. Going around takes **20.510 s**. In the second half the robots swap roles. Blue ducks under a bench, clears a diagonal brace and passes under the same table in both directions. It stays free for **30 s**. The floor route ends in a tag at **16.460 s**. The film shows a selected example against Map MPC with Platforms. The left side shows floor routes only.

## Reproduce the preview

After [setup](r18/README.md#set-up), run these commands from `r18/`. The first reproduces the two films' trajectories. The second plays both route settings in all 96 pairs.

```bash
python run.py demo runs/demo
python run.py compare runs/pairs
```

## Paired test

The planner compares time to intercept with time to reach and clear each obstacle. Two small networks predict the opponent's motion and estimate the value of an opening route. For the control run we removed the obstacle routes and kept the rest of R18 in place.

We used [RobotWCT V2 at a6716ead](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/a6716eadb0aa80b89c7116f3c84d0671260cc6bb/Benchmark_WCT) on the 12 m Quad v4 in a local simulation. The chaser starts inside. Each of 16 development starts (80500–80515) was played in both roles against Rules with S2, Map MPC with S2 and Map MPC with Platforms. S2 means `wct_moves_robust_s2`. Platforms means `wct_platforms`. Games last up to 30 s with standard body contact. The simulation waits for decisions.

**The two sides receive different information.** R18 uses a calibrated map and observes its pose, speed and the other robot's position at 50 Hz. Opposing brains set a goal every 0.5 s. Both robots run their motor controllers at 50 Hz. This comparison measures the effect of enabling routes within R18. It cannot rank the brains or controllers.

| Routes | Wins | Tags by R18 | Full escapes | Opponent out | Chasing | Evading | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Floor only | 52/96 | 47 | 4 | 1 | 16.050 s | 19.663 s | +3.613 s |
| Floor and obstacles | 95/96 | 46 | 47 | 2 | 14.486 s | 29.721 s | +15.235 s |

[Each row](matched-games.csv) pairs two games with the same start, opponent and R18 role. Times are seconds free for the evader. A tag or the evader going out ends the clock. Margin is mean time free as evader minus mean time conceded as chaser. The gain was **11.622 s**, with **10.058 s** from evasion. Resampling the 16 starts 10,000 times, keeping roles and opponents together, gives a 95% bootstrap interval of +9.578 to +13.651 s.

R18 had no falls or exits in these pairs. It lost as evader against Map MPC with Platforms at 80502 after 16.605 s. Of [144 attempts](passages.csv), 124 passed the passage and recovery checks. Eleven lacked a recorded arrival, seven ended before the check, and two missed the recovery threshold.

The passage check tests the relevant over or under motion. For a vault into a duck it also checks hand support near the crossing. Recovery is tested 1.52 s after arrival. The pelvis must be at least 0.65 m high, with an upright component of at least 0.85 and no more than 0.20 m short of the exit along the route.

## Separate training course

The second film shows one continuous simulation. A hand vault leads into a low ramp, a 33 cm platform, a low beam, a diagonal hurdle, a forward flip over a 60 cm table and a hand vault over a 1.04 m table. A script selects skills by stage and geometry. The flip and high vault are confined to this course.

Start 95287 was the fastest of 384 trials (95000–95383), at 41.46 s. All 384 finished within the course checks, with a median of 45.32 s. The course stayed fixed. Only the initial pose varied, by up to 4.5 cm and 3.5 cm along the two axes and 0.035 radians in heading.

---

Simulation footage and results by [xsy27](https://github.com/xsy27), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Made with [RobotWCT](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/a6716eadb0aa80b89c7116f3c84d0671260cc6bb/Benchmark_WCT) and the [Unitree G1](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/a6716eadb0aa80b89c7116f3c84d0671260cc6bb/Benchmark_WCT/LICENSES/BSD-3-Clause-Unitree.txt). Code and weights are under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [SHA256SUMS](SHA256SUMS).
