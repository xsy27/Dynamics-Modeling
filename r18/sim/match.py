"""One local V2 game with a benchmark opponent. The two robots exchange roles on the same start."""

import json
import math
import shlex
import sys
import time
from hashlib import sha256

import numpy as np

from agile import ROOT, WCT_ROOT, svm
from probe import Probe
import agents
import brief
import crossings
import game
import navigate
import players
import referee
import routes
import terrain
from parkour_skills import MultiSkillController
from runner import Runner

ROBOTS = ("chaser", "evader")
BASIC = ("agile_wct_v11", "parkour_v108_squat_run", "parkour_v12_pad_cross", "parkour_v104_front_roll_a")
POLICIES = [ROOT / "policies" / name for name in BASIC]
ARENA = WCT_ROOT / "arena/wct_quad_v4.xml"
OPPONENTS = {
    "rules_s2": ("rules", "policy", "wct_moves_robust_s2"),
    "mpcmap_s2": ("mpcmap", "policy", "wct_moves_robust_s2"),
    "mpcmap_platforms": ("mpcmap", "policies/wct_platforms", "wct_platforms"),
}


def lanes(path=ROOT / "qualification.json"):
    """Use a passage only with the exact controller that was measured there."""
    report = json.loads(path.read_text())
    if report.get("original") is not False or report["policies"] != [
        crossings.fingerprint(p) for p in POLICIES
    ]:
        raise ValueError("Crossing measurements refer to different base policies")
    experts = {k: crossings.fingerprint(ROOT / "policies" / k) for k in crossings.EXPERTS}
    files = {
        name: sha256((ROOT / "parkour_3d" / name).read_bytes()).hexdigest()
        for name in ("crossings.py", "parkour_skills.py", "quad_lanes.py")
    }
    if experts != report["experts"] or files != report["source_files"]:
        raise ValueError("Skill qualification does not match the deployed controller")
    enabled = {"duck", "step", "roll"} | {lane.kind for lane in crossings.COMBOS.values()}
    return list(routes.crossings(report["lanes"], enabled))


def dev_starts(first: int, n: int) -> dict[str, list]:
    """The chaser starts inside. Draw the evader from free floor."""
    seeds = range(first, first + n)
    if n < 1 or first < 4000 or seeds.stop > 100000:
        raise ValueError("use development starts only, outside calibration")
    release = svm.Release(svm.ASSETS, str(WCT_ROOT / "policy"))
    world, _ = svm.build(release, ARENA, ROBOTS, "training")
    parts, pipes = terrain.arena(world.model, ROBOTS)
    floor = navigate.ArenaMap(parts, [], tubes=pipes, bounds=terrain.extent(world.model), radius=0.30)
    chaser = game.STARTS["inside"]
    result = {}
    for seed in seeds:
        xy = game.evader_place(floor, world, seed, chaser[:2])
        yaw = float(np.random.default_rng([seed, 2]).uniform(-180, 180))
        result[str(seed)] = [list(chaser), [float(xy[0]), float(xy[1]), yaw]]
    return result


def opponent(brain_name: str, other: str, seconds: float, floor, parts, world, rng):
    program = None
    if brain_name == "mpcmap":
        program = players.Command(
            shlex.join([sys.executable, str(WCT_ROOT / "examples/mpc_map_brain.py")]), other
        )
        player = brief.BriefPlayer(
            program, other, seconds, agents.describe(floor, parts, world.model), floor, same_controller=False
        )
    elif brain_name in game.PLAYERS:
        player = game.PLAYERS[brain_name][other](
            floor, rng, {"seconds": seconds, "arena": agents.describe(floor, parts, world.model)}
        )
    else:
        raise ValueError(f"unknown opponent brain: {brain_name}")
    return player, program


def play(job):
    opp_id, role, seed, starts_pair, flat, out_dir = job
    seconds = 30.0
    brain, policy, measured = OPPONENTS[opp_id]
    other = "evader" if role == "chaser" else "chaser"
    passages = [] if flat else lanes()
    release = svm.Release(svm.ASSETS, str(POLICIES[0]))
    world, _ = svm.build(release, ARENA, ROBOTS, "training", sees=[])
    opp_policy = WCT_ROOT / policy
    opp_data = WCT_ROOT / "data" / measured
    world.hand_over(other, svm.Release(svm.ASSETS, str(opp_policy)))

    parts, pipes = terrain.arena(world.model, ROBOTS)
    bounds = terrain.extent(world.model)
    line = tuple(half + terrain.LINE for half in bounds)
    floor_plain = navigate.ArenaMap(parts, [], tubes=pipes, bounds=bounds, radius=0.30)

    control = MultiSkillController(
        POLICIES[0], crouch_dir=POLICIES[1], step_jump_dir=POLICIES[2], front_roll_dir=POLICIES[3]
    )
    runner = Runner(control, routes.Routes(floor_plain, passages), role)
    pilot = world.pilots[role]
    ctrl_us = []
    plan_us = []

    def think(data, command):
        velocity, height, use_step = command
        t0 = time.thread_time_ns()
        target = control.step_control(
            world.model, data, pilot.at, velocity, cmd_z=height, use_step_jump=use_step
        )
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
    player, program = opponent(brain, other, seconds, opp_floor, parts, world, rng)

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
    row = dict(
        experiment="R18",
        opponent=opp_id,
        role=role,
        seed=seed,
        flat=flat,
        starts=starts_pair,
        outcome=result,
        seconds=round(float(at), 3),
        steps=len(commands_rec),
        events=events,
        attempts=runner.log,
        observation=watch.report(),
        arm_tag=bool(touches[0][1]) if result == "tag" else None,
        command_us=np.round(np.percentile(plan_us, [50, 95, 99, 100]), 2).tolist(),
        plan_us=[round(float(t), 2) for t in getattr(runner, "plan_times_us", [])],
        tactics=getattr(runner, "tactics", []),
        control_us=np.round(np.percentile(ctrl_us, [50, 95, 99]), 2).tolist(),
        modes=sorted(set(modes_rec)),
        ends={r: np.round(world.pose(r)[:3], 2).tolist() for r in ROBOTS},
        decisions=getattr(runner, "decisions", []),
    )
    prefix = out_dir / f"{opp_id}_{role}_{seed}"
    np.savez_compressed(
        prefix.with_suffix(".npz"),
        qpos=np.asarray(positions),
        command=np.asarray(commands_rec),
        mode=np.asarray(modes_rec),
        target=np.asarray(targets_rec),
    )
    prefix.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
    return prefix.with_suffix(".json")
