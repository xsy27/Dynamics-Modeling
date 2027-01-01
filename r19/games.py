"""Local two-body development matches with unmodified V2 referee and paired starts."""

from __future__ import annotations

import importlib.util
import json
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np

from readers import Reader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r18/sim"))
from agile import WCT_ROOT, svm  # isort: split

# Import the simulator after the local pilot has installed RobotWCT paths.

import agents
import brief
import game
import navigate
import players
import referee
import terrain
from probe import Probe

ROBOTS = ("chaser", "evader")
S2 = "policy", "data/wct_moves_robust_s2"
SPRINT = "policies/wct_platforms_sprint", "data/wct_platforms_sprint"
OPPONENTS = {
    "rules_s2": ("rules", *S2),
    "rules_sprint": ("rules", *SPRINT),
    "mpcmap_sprint": ("mpcmap", *SPRINT),
    "cut_sprint": ("cut", *SPRINT),
    "patient_sprint": ("patient", *SPRINT),
}


def dev_starts(first: int, n: int) -> dict[str, list]:
    """Draw the evader from free floor and keep the chaser at the inside start."""
    seeds = range(first, first + n)
    if n < 1 or first < 4000 or seeds.stop > 100000:
        raise ValueError("use development starts only, outside calibration")
    release = svm.Release(svm.ASSETS, str(WCT_ROOT / "policy"))
    world, _ = svm.build(release, WCT_ROOT / "arena/wct_quad_v4.xml", ROBOTS, "training")
    parts, pipes = terrain.arena(world.model, ROBOTS)
    floor = navigate.ArenaMap(parts, [], tubes=pipes, bounds=terrain.extent(world.model), radius=0.30)
    chaser = game.STARTS["inside"]
    result = {}
    for seed in seeds:
        xy = game.evader_place(floor, world, seed, chaser[:2])
        yaw = float(np.random.default_rng([seed, 2]).uniform(-180, 180))
        result[str(seed)] = [list(chaser), [float(xy[0]), float(xy[1]), yaw]]
    return result


def _load_isolated_stack(tag: str, source_dir: Path):
    """Load parkour_3d modules for `source_dir` in an isolated namespace so two different snapshots can run side-by-side."""
    p3d = source_dir / "parkour_3d"
    brain_dir = source_dir / "brain"

    # Isolate both planners, including the modules below the brain namespace.
    saved_path = list(sys.path)
    saved_mods = {}
    local_names = (
        "quad_lanes",
        "crossings",
        "parkour_skills",
        "routes",
        "runner",
        "brain",
        "brain.forecast",
        "brain.contest",
        "brain.open_value",
        "brain.shortcut",
        "brain.elbow",
    )
    for nm in local_names:
        if nm in sys.modules:
            saved_mods[nm] = sys.modules.pop(nm)
    sys.path[:0] = [str(p3d), str(source_dir), str(brain_dir)]
    loaded = {}
    try:
        for nm in ("quad_lanes", "crossings", "parkour_skills", "routes", "runner"):
            fp = p3d / f"{nm}.py"
            if fp.is_file():
                spec = importlib.util.spec_from_file_location(nm, fp)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[nm] = mod
                spec.loader.exec_module(mod)
                loaded[nm] = mod
        # Retain this runner and its own imports after restoring the module table.
        for nm, mod in loaded.items():
            sys.modules[f"_iso_{tag}_{nm}"] = mod
    finally:
        for nm in local_names:
            sys.modules.pop(nm, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path
    return loaded


def _measured_lanes(
    routes_mod, crossings_mod, lanes_json: Path, policies: list[Path], disable_kind: str | None = None
):
    report = json.loads(lanes_json.read_text())
    if report.get("original") is not False or report["policies"] != [
        crossings_mod.fingerprint(p) for p in policies
    ]:
        raise ValueError(f"lanes.json fingerprint mismatch for {lanes_json}")
    enabled = {"duck", "step", "roll"}
    if hasattr(crossings_mod, "EXPERTS"):
        from hashlib import sha256

        root = policies[0].parent
        actual = {k: crossings_mod.fingerprint(root / k) for k in crossings_mod.EXPERTS}
        folder = root.parent / "parkour_3d"
        files = {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in folder.glob("*.py")
            if p.name not in ("runner.py", "routes.py")
        }
        if actual != report.get("experts") or files != report.get("source_files"):
            raise ValueError("Skill qualification does not match the deployed controller")
        enabled.update(lane.kind for lane in crossings_mod.COMBOS.values())
    if disable_kind:
        enabled.discard(disable_kind)
    return list(routes_mod.crossings(report["lanes"], enabled))


def _make_benchmark_player(brain_name: str, other: str, seconds: float, floor, parts, world, rng):
    program = None
    if brain_name == "mpcmap":
        program = players.Command(shlex.join([sys.executable, str(WCT_ROOT / "examples/mpc_map_brain.py")]), other)
        player = brief.BriefPlayer(
            program, other, seconds, agents.describe(floor, parts, world.model), floor, same_controller=False
        )
    elif brain_name in ("cut", "patient"):
        if other != "chaser":
            raise ValueError("These two opponents are chasers only")
        player = Reader(brain_name == "patient")
    elif brain_name in game.PLAYERS:
        player = game.PLAYERS[brain_name][other](
            floor, rng, {"seconds": seconds, "arena": agents.describe(floor, parts, world.model)}
        )
    else:
        raise ValueError(f"unknown opponent brain: {brain_name}")
    return player, program


def _run_single_game(job):
    source_dir, lanes_json, opp_id, role, seed, starts_pair, flat, seconds, out_dir, disable_kind = job
    source_dir, lanes_json, out_dir = Path(source_dir), Path(lanes_json), Path(out_dir)
    brain, policy, data = OPPONENTS[opp_id]
    other = "evader" if role == "chaser" else "chaser"

    stack = _load_isolated_stack("cand", source_dir)
    pol_dir = source_dir / "policies"
    policies = [
        pol_dir / "agile_wct_v11",
        pol_dir / "parkour_v108_squat_run",
        pol_dir / "parkour_v12_pad_cross",
        pol_dir / "parkour_v104_front_roll_a",
    ]
    lanes = (
        []
        if flat
        else _measured_lanes(stack["routes"], stack["crossings"], lanes_json, policies, disable_kind=disable_kind)
    )

    release = svm.Release(svm.ASSETS, str(policies[0]))
    sees = []
    world, _ = svm.build(release, WCT_ROOT / "arena/wct_quad_v4.xml", ROBOTS, "training", sees=sees)
    opp_policy = WCT_ROOT / policy
    opp_data = WCT_ROOT / data
    world.hand_over(other, svm.Release(svm.ASSETS, str(opp_policy)))

    parts, pipes = terrain.arena(world.model, ROBOTS)
    bounds = terrain.extent(world.model)
    line = tuple(half + terrain.LINE for half in bounds)
    floor_plain = navigate.ArenaMap(parts, [], tubes=pipes, bounds=bounds, radius=0.30)

    control = stack["parkour_skills"].MultiSkillController(
        policies[0], crouch_dir=policies[1], step_jump_dir=policies[2], front_roll_dir=policies[3]
    )
    runner = stack["runner"].Runner(control, stack["routes"].Routes(floor_plain, lanes), role)
    pilot = world.pilots[role]
    ctrl_us = []
    plan_us = []

    def think(data, command):
        velocity, height, use_step = command
        t0 = time.thread_time_ns()
        target = control.step_control(world.model, data, pilot.at, velocity, cmd_z=height, use_step_jump=use_step)
        ctrl_us.append((time.thread_time_ns() - t0) / 1000.0)
        return target

    for k, (robot, (x, y, angle)) in enumerate(zip(ROBOTS, starts_pair)):
        world.place(robot, x, y, math.radians(angle), seed=10 * seed + k)
    world.settle()
    pilot.think = think
    control.reset()

    doors = navigate.proven_doors(opp_data / "quad12/doors.json", parts)
    opp_floor = navigate.ArenaMap(parts, doors, tubes=pipes, bounds=bounds, radius=0.30)
    driver = navigate.Driver(
        opp_floor, line, navigate.Motion.read(opp_data / "motion.json", "wct_quad_v4"), spot_turns=True
    )
    rng = np.random.default_rng([seed, ROBOTS.index(other)])
    player, program = _make_benchmark_player(brain, other, seconds, opp_floor, parts, world, rng)

    watch = Probe(world, role, runner, parts, referee)

    def caught(scene):
        watch.physics()
        return None if referee.is_down(scene.pose("chaser")) else referee.touching(scene)

    feet = {r: referee.Footing() for r in ROBOTS}
    own_foot = referee.Footing()
    events = {}
    positions = [world.data.qpos.copy()]
    commands_rec, modes_rec, targets_rec = [], [], []
    goal, mark = None, 0
    steps = round(seconds / world.dt)
    try:
        for step in range(steps):
            pose, rival = world.pose(role), world.pose(other)
            ask = step % agents.DECIDE_EVERY == 0
            if ask:
                last = game.outcome_of(driver, mark, goal, rival[:2]) if step else "start"
                mark = len(driver.log)
                gap = float(opp_floor.reach(*rival[:2])[opp_floor.index(*pose[:2])])
                obs = agents.observe(world, opp_floor, parts, other, role, step, steps, last, gap)
                goal, driver.gait, _, driver.after = agents.read(player.act(obs), opp_floor, obs)
            speed = world.speed(role)
            ts = time.thread_time_ns()
            my_cmd = runner.command(step, pose, speed, rival[:2])
            plan_us.append((time.thread_time_ns() - ts) / 1000.0)
            flat_cmd = [*my_cmd[0], my_cmd[1], my_cmd[2]]
            if not np.isfinite(flat_cmd).all():
                raise ValueError(f"non-finite command at step {step}")
            commands_rec.append(flat_cmd)
            opp_cmd = driver.command(step, rival, world.velocity(other), goal, ask)
            watch.step(step)
            touches = world.step({role: my_cmd, other: opp_cmd}, caught)
            now = caught(world)
            if now is not None:
                touches.append((world.dt, now))
            modes_rec.append(control.mode)
            positions.append(world.data.qpos.copy())
            targets_rec.append(world.data.ctrl[pilot.at.actuator].copy())

            p_me = world.pose(role)
            if own_foot.look(step, p_me):
                events.setdefault("fall", step)
            if referee.hips_out(p_me, line):
                events.setdefault("exit", step)

            fallen = [r for r in ROBOTS if feet[r].look(step, world.pose(r))]
            out = {r: step for r in ROBOTS if referee.hips_out(world.pose(r), line)}
            if touches or fallen or out or step == steps - 1:
                down = {r: f.since for r, f in feet.items() if f.fallen or f.down}
                result, when = referee.verdict(touches, out, down) or ("evaded", None)
                break
    finally:
        if program:
            program.close()

    at = step * world.dt + touches[0][0] if touches else ((when if when is not None else step) + 1) * world.dt
    row = {
        "experiment": "extended_single",
        "opponent": opp_id,
        "role": role,
        "seed": seed,
        "flat": flat,
        "starts": starts_pair,
        "outcome": result,
        "seconds": round(float(at), 3),
        "steps": len(commands_rec),
        "events": events,
        "attempts": runner.log,
        "observation": watch.report(),
        "arm_tag": bool(touches[0][1]) if result == "tag" else None,
        "command_us": np.round(np.percentile(plan_us, [50, 95, 99, 100]), 2).tolist(),
        "plan_us": [round(float(t), 2) for t in getattr(runner, "plan_times_us", [])],
        "tactics": getattr(runner, "tactics", []),
        "control_us": np.round(np.percentile(ctrl_us, [50, 95, 99]), 2).tolist(),
        "modes": sorted(set(modes_rec)),
        "ends": {r: np.round(world.pose(r)[:3], 2).tolist() for r in ROBOTS},
        "decisions": getattr(runner, "decisions", []),
    }
    prefix = out_dir / f"{opp_id}_{role}_{seed}"
    np.savez_compressed(
        prefix.with_suffix(".npz"),
        qpos=np.asarray(positions),
        command=np.asarray(commands_rec),
        mode=np.asarray(modes_rec),
        target=np.asarray(targets_rec),
    )
    prefix.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
    return row


def _run_dual_game(job):
    """Run two independent copies of the planner and controller in one world."""
    src_a, lanes_a, flat_a, src_b, lanes_b, flat_b, a_role, seed, starts_pair, seconds, out_dir = job
    src_a, lanes_a, src_b, lanes_b, out_dir = Path(src_a), Path(lanes_a), Path(src_b), Path(lanes_b), Path(out_dir)
    b_role = "evader" if a_role == "chaser" else "chaser"

    stack_a = _load_isolated_stack("A", src_a)
    stack_b = _load_isolated_stack("B", src_b)

    def _pols(root):
        p = root / "policies"
        return [
            p / "agile_wct_v11",
            p / "parkour_v108_squat_run",
            p / "parkour_v12_pad_cross",
            p / "parkour_v104_front_roll_a",
        ]

    pols_a, pols_b = _pols(src_a), _pols(src_b)
    lanes_list_a = [] if flat_a else _measured_lanes(stack_a["routes"], stack_a["crossings"], lanes_a, pols_a)
    lanes_list_b = [] if flat_b else _measured_lanes(stack_b["routes"], stack_b["crossings"], lanes_b, pols_b)

    release = svm.Release(svm.ASSETS, str(pols_a[0]))
    world, _ = svm.build(release, WCT_ROOT / "arena/wct_quad_v4.xml", ROBOTS, "training")
    parts, pipes = terrain.arena(world.model, ROBOTS)
    bounds = terrain.extent(world.model)
    line = tuple(half + terrain.LINE for half in bounds)
    floor_a = navigate.ArenaMap(parts, [], tubes=pipes, bounds=bounds, radius=0.30)
    floor_b = navigate.ArenaMap(parts, [], tubes=pipes, bounds=bounds, radius=0.30)

    ctrl_a = stack_a["parkour_skills"].MultiSkillController(
        pols_a[0], crouch_dir=pols_a[1], step_jump_dir=pols_a[2], front_roll_dir=pols_a[3]
    )
    ctrl_b = stack_b["parkour_skills"].MultiSkillController(
        pols_b[0], crouch_dir=pols_b[1], step_jump_dir=pols_b[2], front_roll_dir=pols_b[3]
    )
    run_a = stack_a["runner"].Runner(ctrl_a, stack_a["routes"].Routes(floor_a, lanes_list_a), a_role)
    run_b = stack_b["runner"].Runner(ctrl_b, stack_b["routes"].Routes(floor_b, lanes_list_b), b_role)

    pilots = {a_role: (ctrl_a, run_a, world.pilots[a_role]), b_role: (ctrl_b, run_b, world.pilots[b_role])}
    for c, _, pil in pilots.values():

        def _mk_think(ctrl_obj, at_obj):
            def think(data, command):
                v, h, sj = command
                return ctrl_obj.step_control(world.model, data, at_obj, v, cmd_z=h, use_step_jump=sj)

            return think

        pil.think = _mk_think(c, pil.at)

    for k, (robot, (x, y, angle)) in enumerate(zip(ROBOTS, starts_pair)):
        world.place(robot, x, y, math.radians(angle), seed=10 * seed + k)
    world.settle()
    ctrl_a.reset()
    ctrl_b.reset()
    observer = Probe(world, a_role, run_a, parts, referee)
    other_observer = Probe(world, b_role, run_b, parts, referee)

    def caught(scene):
        observer.physics()
        other_observer.physics()
        return None if referee.is_down(scene.pose("chaser")) else referee.touching(scene)

    feet = {r: referee.Footing() for r in ROBOTS}
    events_a, events_b = {}, {}
    positions = [world.data.qpos.copy()]
    cmd_a_rec, mode_a_rec, tgt_a_rec = [], [], []
    steps = round(seconds / world.dt)
    plan_us = []
    for step in range(steps):
        # Both planners observe the same state before either robot moves.
        pose_a, pose_b = world.pose(a_role), world.pose(b_role)
        spd_a, spd_b = world.speed(a_role), world.speed(b_role)
        ts = time.thread_time_ns()
        cmd_a = run_a.command(step, pose_a, spd_a, pose_b[:2])
        plan_us.append((time.thread_time_ns() - ts) / 1000.0)
        cmd_b = run_b.command(step, pose_b, spd_b, pose_a[:2])
        flat_a_c = [*cmd_a[0], cmd_a[1], cmd_a[2]]
        if not np.isfinite(flat_a_c).all():
            raise ValueError(f"non-finite A command at step {step}")
        cmd_a_rec.append(flat_a_c)
        observer.step(step)
        other_observer.step(step)
        touches = world.step({a_role: cmd_a, b_role: cmd_b}, caught)
        now = caught(world)
        if now is not None:
            touches.append((world.dt, now))
        mode_a_rec.append(ctrl_a.mode)
        positions.append(world.data.qpos.copy())
        tgt_a_rec.append(world.data.ctrl[world.pilots[a_role].at.actuator].copy())

        fallen = [r for r in ROBOTS if feet[r].look(step, world.pose(r))]
        out = {r: step for r in ROBOTS if referee.hips_out(world.pose(r), line)}
        if a_role in fallen:
            events_a.setdefault("fall", step)
        if a_role in out:
            events_a.setdefault("exit", step)
        if b_role in fallen:
            events_b.setdefault("fall", step)
        if b_role in out:
            events_b.setdefault("exit", step)
        if touches or fallen or out or step == steps - 1:
            down = {r: f.since for r, f in feet.items() if f.fallen or f.down}
            result, when = referee.verdict(touches, out, down) or ("evaded", None)
            break

    at = step * world.dt + touches[0][0] if touches else ((when if when is not None else step) + 1) * world.dt
    row = {
        "experiment": "dual_h2h",
        "role": a_role,
        "opp_role": b_role,
        "seed": seed,
        "starts": starts_pair,
        "outcome": result,
        "seconds": round(float(at), 3),
        "steps": len(cmd_a_rec),
        "events": events_a,
        "opp_events": events_b,
        "attempts": run_a.log,
        "opp_attempts": run_b.log,
        "observation": observer.report(),
        "opp_observation": other_observer.report(),
        "arm_tag": bool(touches[0][1]) if result == "tag" else None,
        "decisions": getattr(run_a, "decisions", []),
        "opp_decisions": getattr(run_b, "decisions", []),
        "modes": sorted(set(mode_a_rec)),
        "command_us": np.round(np.percentile(plan_us, [50, 95, 99, 100]), 2).tolist(),
        "plan_us": [round(float(t), 2) for t in getattr(run_a, "plan_times_us", [])],
        "tactics": getattr(run_a, "tactics", []),
        "ends": {r: np.round(world.pose(r)[:3], 2).tolist() for r in ROBOTS},
    }
    prefix = out_dir / f"dual_{a_role}_{seed}"
    np.savez_compressed(
        prefix.with_suffix(".npz"),
        qpos=np.asarray(positions),
        command=np.asarray(cmd_a_rec),
        mode=np.asarray(mode_a_rec),
        target=np.asarray(tgt_a_rec),
    )
    prefix.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
    return row
