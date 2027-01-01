# R18 · Model card

R18 is a simulation controller for the Unitree G1 on the 12 m Quad v4, plus a separate demonstration on a fixed training course. It has been evaluated in MuJoCo. It has no validation on physical hardware.

[Run the preview](README.md) · [File sizes, sources and hashes](models.json) · [Paired results](../matched-games.csv) · [Shortcut checks](../passages.csv)

## From observations to a route

Every 20 ms [the runner](parkour_3d/runner.py) receives the robot's pose and speed and the other robot's position. The map and approach geometry are known. [The route planner](parkour_3d/routes.py) compares going around with qualified shortcuts, including time to line up, clear the obstacle and leave the exit. The chaser looks for intercepts. The evader estimates how soon the chaser can reach the entrances and exits. Close to a boundary the controller can brake and turn back in.

| Network | Architecture | Parameters | Use |
|---|---|---:|---|
| [Motion forecast](brain/forecast.npz) | 60 → 96 → 96 → 13 | 16,429 | Predict five future positions and three tag risks |
| [Opening value](brain/opening.npz) | 17 → 16 → 10 → 2 | 480 | Estimate the time saved by an opening vault relative to two alternatives |

The [forecast](brain/forecast.py) uses observed motion and local free space. Its position horizons are 0.3, 0.8, 1.6, 2.6 and 4.0 s. It was fitted on 280,421 samples from development starts 75000–75138, with 42,621 validation samples from 75139–75159. The [opening model](brain/open_value.py) takes four opponent positions through 0.9 s. Its targets came from playing three opening routes on matched starts, with 473 complete comparisons and validation grouped by start. [The decision rule](brain/shortcut.py) combines that estimate with alignment and travel time.

Both models together occupy 72,092 bytes, including normalization. Neither receives an opponent name, seed, future trajectory, verdict or score table.

## From a route to joint targets

[The controller](parkour_3d/parkour_skills.py) runs ONNX policies on CPU. It uses local robot state, command history and, for the relevant skills, simulated terrain measurements. It changes policies on the same G1 and blends joint targets on return to running. The 13 exported actors total 20,780,663 bytes. They are selected by phase. Some are retained for calibration and are inactive in the two-player games.

| Directory | Role |
|---|---|
| [agile_wct_v11](policies/agile_wct_v11) | Locomotion. Same ONNX graph as the V11 draft, with the joint system's command table |
| [parkour_v108_squat_run](policies/parkour_v108_squat_run) | Low running through narrow passages |
| [parkour_v12_pad_cross](policies/parkour_v12_pad_cross) | Step policy used in measuring the deck approach |
| [parkour_v104_front_roll_a](policies/parkour_v104_front_roll_a) | Original rotation policy |
| [palm](policies/palm) and [landing](policies/landing) | Hand vault and transition into a low passage |
| [brace](policies/brace) | Clear a diagonal brace |
| [sled](policies/sled) | Ascend and descend the 33 cm deck on the course |
| [flight](policies/flight) and [rise](policies/rise) | Forward flip and recovery on the course |
| [high](policies/high) and [summit](policies/summit) | Vaults at increased heights |
| [course/summit](course/summit) | Final 1.04 m vault, adapted to the approach after six obstacles |

The V11 actor was trained by PPO from a locally trained V9 lineage. The other exports come from the project's own simulation runs, using mjlab 1.6.0, RSL-RL 5.5.2 and MuJoCo 3.16.0. The final course expert was initialized from the general summit actor and trained on states reached after the preceding six stages. For the four older exports, `matching_checkpoint` identifies a training checkpoint with matching actor layers. Different checkpoints can share an actor. For each additional expert the manifest identifies the training run and checkpoint used for export. ONNX initializer counts include normalization arrays.

## Qualifications and limits

[Each direction](qualification.json) was tested in 256 single-robot trials on development starts 92000–92255. The [admission rule](parkour_3d/routes.py) checks distinct starts, physical passage, clearance or support where relevant, and recovery. Six low passages, two westward hurdles and one hand vault into a duck are enabled in games. The deck approach failed with a fall at 92086. The eastward brace approach made contact at 92255. Both are disabled. These tests are separate from the benchmark's `doors.py` certification.

The [training course](sim/obstacle_course.py) uses stage and geometry to schedule skills. It starts the robot once. Its forward flip and 1.04 m vault are confined to that course. The initial perturbations are small. Collision with another robot, new obstacle geometry or a different approach angle can change the outcome.

For the paired test R18 runs with and without these shortcuts on the same starts. It has faster access to opponent positions than the opposing brains. The scores describe the change within R18. V11 alone and both official boards are separate. [All results, including misses](../README.md) are reported with the conditions under which they were measured.

## Licence

Code and the contributor's model weights are provided under [Apache-2.0](../LICENSE). Records and media are under [CC BY 4.0](../LICENSES/CC-BY-4.0.txt). External software and assets retain their respective licences. See [NOTICE](../NOTICE).
