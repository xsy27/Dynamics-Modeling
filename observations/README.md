# How often must a robot see the other one?

R19.11 lost 19 chases when it saw its opponent twice a second instead of 50 times. Its escapes changed by one.
The fixed rules opponents account for none of the lost chases. Against Map MPC with Sprint the chaser dropped from
32 wins to 25, against R18 from 16 to 9, and against R18 without crossings from 30 to 25.

These are repeated **development** starts on the 12 m Quad. Only the tested side's feed changes. Every 20 ms its runner
still gets its own pose and speed and can react, replan or complete a move. This experiment does not put both brains on a
half-second decision clock. The simulation waits. Neither ranking uses these games.

| Rival XY | Chases won / 160 | Tags | Seconds to catch | Escapes won / 224 | Free for 30 s | Seconds free | Own falls / exits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 Hz | 142 | 141 | 15.11 | 192 | 190 | 28.42 | 0 / 0 |
| 20 Hz | 141 | 140 | 15.13 | 191 | 188 | 28.45 | 0 / 0 |
| 10 Hz | 140 | 139 | 15.16 | 191 | 188 | 28.44 | 0 / 1 |
| 5 Hz | 142 | 141 | 15.50 | 198 | 193 | 28.80 | 0 / 1 |
| 2 Hz | 123 | 122 | 17.44 | 193 | 192 | 28.67 | 0 / 0 |
| 10 Hz with extrapolation | 144 | 143 | 14.93 | 194 | 192 | 28.45 | 0 / 0 |
| 5 Hz with extrapolation | 143 | 142 | 15.83 | 186 | 184 | 28.25 | 0 / 0 |
| 2 Hz with extrapolation | 134 | 133 | 16.46 | 191 | 188 | 28.36 | 1 / 0 |

The first five rows hold the last sample between observations. The last three estimate motion from the last two samples.
They cap the speed at 3 m/s and advance for the age of the last sample multiplied by (1 − 0.65 × age in seconds).
An observation is due on the first control tick at or after its deadline, starting at tick zero. At 20 Hz the gaps
alternate between three and two ticks. No unseen position is used for extrapolation.

The 10 Hz and 5 Hz exits happened at 22.64 s in the same escape against the patient interceptor, start 94131.
With extrapolation the 2 Hz chaser fell against Map MPC at 24.46 s, start 94130. We kept every game.
A tag or an evader fall or exit wins a chase. The other outcomes win the escape. Both time columns follow the V2
clock over **all** games in the role, including 30 s if the chaser fails. Separate counts show actual tags and full escapes.

## Which games?

On 2 January 2027 we used the [R19.11 CPU comparison](../r19/README.md#reading-the-results), 94120–94151. For every
start the opponents were fixed rules with S2 or Sprint, Map MPC with Sprint, R18 and R18 with crossings switched off.
The two additional interception programs only chase. The ordinary and interception opponents set goals at 2 Hz.
R18 gets fresh positions at 50 Hz. We leave each opponent's own clocks unchanged. These 384 conditions share 32
starts. They are not independent samples. The earlier 448-condition comparison also included Qwen with Sprint.
The chaser starts inside at (0.30, −2.60). The arena, G1 physics, V2 referee and ordinary opponents come from
[RobotWCT at e39acb32](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/e39acb3288fa17ebf6b571687343522516ecf62d/Benchmark_WCT).
The released simulator inputs matched those pinned by R19.11. All 384 full-rate trajectory hashes matched the original run
on the same AMD Ryzen Threadripper PRO 7975WX with AVX-512.

## Check or repeat

From this folder the first command needs only Python 3.11. It checks all 3,072 entries, counts the observations
and compares each full-rate trajectory fingerprint, outcome and time to [the original table](../r19/results/traces.csv).

```bash
python observer_report.py --reference ../r19/results/traces.csv --linear linear --detail
```

For new simulations follow the [CPU setup](../r19/README.md#set-up-from-scratch), set `WCT_ROOT` to the
`Benchmark_WCT` folder and use new output directories. Keep this folder beside `r18` and `r19`.

```bash
python test_observations.py
python frozen.py runs/hold --rates 50 2 5 10 20
python frozen.py runs/linear --rates 2 5 10 --method linear
python observer_report.py runs/hold --reference ../r19/results/traces.csv --linear runs/linear
diff hold/traces.csv runs/hold/traces.csv
diff linear/traces.csv runs/linear/traces.csv
```

The runner saves the local trajectories. The two [held](hold/traces.csv) and [extrapolated](linear/traces.csv) tables
record their SHA-256 fingerprints, outcomes, times, sample counts and control ticks. Hardware or library differences can
change a trajectory. A 50 Hz mismatch stops the run and leaves its files available for inspection.
