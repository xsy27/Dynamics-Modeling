"""One continuous roll-out through a custom physical training lane. No game or ranking claims."""

from pathlib import Path
from copy import deepcopy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
import json
import math

import numpy as np
from agile import ROOT, WCT_ROOT, svm
from impact import Passage
import crossings as cross
import referee
from parkour_skills import MultiSkillController, _load_policy

DECK = 8.83
BEAM = 14.62
BRACE = 20.35
FLIP = 26.53
END = 29.71
HIGH = 35.96
TOP = 1.04
UP = (0.0, 1.0)
ZERO = ((0.0, 0.0, 0.0), 0.76, False)


def layout(path, arena, top=0.60, tower=False):
    """Assemble a single straight course from physical pieces of the Quad."""
    tree = ET.parse(arena)
    root = tree.getroot()
    w = root.find("worldbody")
    bodies = {b.get("name"): b for b in w.findall("body")}
    for e in list(w):
        if e.tag in ("body", "camera") or e.tag == "geom" and e.get("name") != "floor":
            w.remove(e)
    floor = w.find("geom")
    floor.set("size", "32 48 .1")
    w.find("light").set("pos", "0 12 19")
    for item in root.findall("asset/material"):
        if item.get("name") == "wood":
            item.set("rgba", ".21 .26 .31 1")

    def tube(body, tips):
        ET.SubElement(
            body,
            "geom",
            {"class": "tube", "type": "capsule", "size": ".024", "fromto": " ".join(map(str, tips))},
        )

    for side in (-1, 1):
        ET.SubElement(
            w,
            "geom",
            {
                "class": "marking",
                "type": "box",
                "size": f".02 {23 if tower else 17} .001",
                "pos": f"{1.68*side} {18 if tower else 12} .001",
            },
        )
        for i in range(-5, 42 if tower else 30):
            width = 0.13 if i % 5 == 0 else 0.08
            ET.SubElement(
                w,
                "geom",
                {
                    "class": "marking",
                    "type": "box",
                    "size": f"{width} .018 .001",
                    "pos": f"{(1.68+width+.075)*side} {i} .001",
                },
            )
    initial = deepcopy(bodies["table_connector"])
    w.append(initial)
    for x in (-0.748, 0.748):
        for y in (-0.164, 0.164):
            tube(initial, (x, y, 0.024, x, y, 0.55))
    roof = deepcopy(bodies["mountain"])
    for g in list(roof):
        if not g.get("name", "").startswith("mt_lad"):
            roof.remove(g)
    for x in (-0.774, 0.764):
        for y, h in ((-2.74, 0.6), (-0.9, 1.31)):
            tube(roof, (x, y, 0.024, x, y, h))
    w.append(roof)
    step = deepcopy(bodies["sled"])
    step.set("pos", f"-.135 {DECK+.38} 0")
    w.append(step)
    low = deepcopy(bodies["frontline_R"])
    low.set("pos", f"0 {BEAM+.19} 0")
    w.append(low)
    diag = ET.SubElement(w, "body", name="diagonal", pos=f"0 {BRACE} 0")
    # North-facing robot. The bar rises on the right, as for westward travel on the Quad.
    tube(diag, (-0.465, 0, 0.05, 1.095, 0, 1.03))
    tube(diag, (-0.485, -0.77, 0.024, -0.485, 0.46, 0.024))
    tube(diag, (1.095, 0, 0.024, 1.095, 0, 1.03))
    last = deepcopy(bodies["table_connector"])
    last.set("name", "vault")
    last.set("pos", f"0 {FLIP+.195} {top-.6}")
    for g in last.findall("geom"):
        g.set("name", "last_" + g.get("name"))
    for x in (-0.745, 0.745):
        for y in (-0.168, 0.168):
            tube(last, (x, y, 0.624 - top, x, y, 0.55))
    w.append(last)
    if tower:
        high = deepcopy(bodies["table_connector"])
        high.set("name", "high")
        high.set("pos", f".065 {HIGH+.195} {TOP-.60}")
        for g in high.findall("geom"):
            g.set("name", "high_" + g.get("name"))
        for x in (-0.745, 0.745):
            for y in (-0.168, 0.168):
                tube(high, (x, y, 0.624 - TOP, x, y, 0.55))
        w.append(high)
    tree.write(path)


def pilot(arena, extra=None):
    global w, c, bot, tower
    tower = extra is not None
    bot = "g1"
    p = ROOT / "policies"
    loco = p / "agile_wct_v11"
    w, _ = svm.build(svm.Release(svm.ASSETS, str(loco)), str(arena), (bot,), "training")
    ctl = MultiSkillController(
        loco,
        crouch_dir=p / "parkour_v108_squat_run",
        step_jump_dir=p / "parkour_v12_pad_cross",
        front_roll_dir=p / "parkour_v104_front_roll_a",
        hurdle_dir=p / "palm",
    )
    c = ctl
    if tower:
        ctl.air["summit"] = _load_policy(extra)
    body = w.pilots[bot]

    def think(d, cmd):
        v, h, j = cmd
        return ctl.step_control(w.model, d, body.at, v, cmd_z=h, use_step_jump=j)

    body.think = think


def dock(pose, speed, y0):
    """Brake early enough that the next approach can start in balance."""
    x, y, z, yaw, u = pose
    gap = y0 - y
    error = math.remainder(math.pi / 2 - yaw, math.tau)
    aim = error + np.clip(x * 0.95, -0.43, 0.43)
    turn = float(np.clip(2.6 * aim, -1.42, 1.42))
    if gap > 0.27 and abs(aim) > 0.71:
        return (0.0, 0.0, turn), 0.76, False
    if gap < 0.65 * speed + 0.02 and speed > 0.40:
        return (0.0, 0.0, 0.38 * turn), 0.76, False
    if gap < 0.24 and speed <= 0.42:
        side = float(np.clip(x * 2.05, -0.28, 0.28))
        step = float(np.clip(gap * 2.2, -0.48, 0.48))
        if abs(gap) > 0.045 and abs(step) < 0.34:
            step = math.copysign(0.34, step)
        return (step, side, float(np.clip(2.78 * error, -1.1, 1.1))), 0.76, False
    return (float(min(2.24, 1.82 * max(0.18, gap - 0.18 * speed))), 0.0, turn), 0.76, False


def segment(job):
    """One initial placement, then only controller outputs until the finish."""
    seed, folder, save = job
    if not 4000 <= seed < 100000:
        raise ValueError("Use a local development seed")
    p = np.array((0.30, -2.60, math.pi / 2)) + np.random.default_rng(seed).uniform(-1.0, 1.0, 3) * [
        0.045,
        0.035,
        0.035,
    ]
    w.clear()
    w.place(bot, *p, seed=seed)
    w.settle()
    c.reset()
    foot = referee.Footing()
    floor = w.model.geom("floor").id
    trajectory = [w.data.qpos.copy()]
    commands = []
    modes = []
    hits = {}
    stage = 0
    sequence = []
    stable = 0
    launched = False
    status = "timeout"
    support = Passage(w, bot)
    strikes = set()
    if tower:
        high = Passage(w, bot)
        high.table = w.model.geom("high_tcn_plank").id

    def touch(scene):
        if stage == 0:
            support.sample()
        elif stage == 9:
            high.sample()
        for left, right in scene.data.contact.geom:
            if support.head in (left, right):
                other = right if left == support.head else left
                if other not in support.own:
                    strikes.add(scene.model.geom(other).name)
        for name in referee.touched(scene, bot, floor):
            hits.setdefault(name, i)

    transfer = None
    down = None
    for i in range(3200 if tower else 2400):
        pose = w.pose(bot)
        x, y, z, yaw, u = pose
        v = w.speed(bot)
        turn = math.remainder(math.pi / 2 + np.clip(1.12 * x, -0.46, 0.46) - yaw, math.tau)
        aim = float(np.clip(2.5 * turn, -1.58, 1.58))
        cmd = ((2.43 if abs(turn) < 0.48 else 1.55 if abs(turn) < 0.93 else 0.1, 0.0, aim), 0.76, False)
        previous = stage
        if stage == 0:
            cmd = cross.transfer(c, pose, v)
            if y >= 4.52 and c.mode == "loco" and z > 0.65:
                stage = 1
                cmd = ZERO
        elif stage in (1, 4):
            front = DECK if stage == 1 else BRACE
            gap = 0.88 if stage == 1 else 0.96
            err = math.remainder(math.pi / 2 - yaw, math.tau)
            cmd = dock(pose, v, front - gap)
            if stage == 4 and abs(front - gap - y) < 0.16 and abs(x) < 0.19 and v < 0.26:
                (av, bv, c0), _, _ = cmd
                if abs(err) > 0.052:
                    c0 = math.copysign(max(0.55, abs(c0)), err)
                if abs(x) > 0.046:
                    bv = math.copysign(max(0.244, abs(bv)), x)
                if abs(front - gap - y) > 0.035:
                    av = math.copysign(max(0.34, abs(av)), front - gap - y)
                cmd = ((av, bv, c0), 0.76, False)
            # Avoid switching from a forward shuffle to reverse mid-stride.
            if stage == 4 and y > front - gap + 0.035 and y - trajectory[-5][1] > 0.009:
                cmd = ZERO
            if (
                abs(front - gap - y) < (0.040 if stage == 4 else 0.078)
                and abs(x) < (0.056 if stage == 4 else 0.077)
                and abs(err) < (0.062 if stage == 4 else 0.075)
                and u > 0.974
                and v < (0.153 if stage == 4 else 0.185)
            ):
                stable += 1
                cmd = ZERO
                if stable >= 7:
                    if stage == 1:
                        c.start_crossing("sled", (0.0, front), UP, 0.33, 0.78, 2.36)
                    if stage == 4:
                        c.start_crossing(
                            "brace", (0.0, front), UP, 0.05 + 0.98 * 0.465 / 1.56, 0.04, 1.62, side=-1.0
                        )
                    stage += 1
            else:
                stable = 0
        elif stage == 2:
            cmd = ((1.28, 0.0, aim), 0.76, False)
            if c.mode == "loco":
                if down is None:
                    down = i
                if i - down < 31:
                    angle = math.remainder(math.pi / 2 - yaw, math.tau)
                    cmd = ((0.0, 0.0, float(np.clip(angle * 2.8, -0.9, 0.9))), 0.76, False)
                elif z > 0.68 and u > 0.95:
                    stage = 3
                else:
                    cmd = ZERO
        elif stage == 3:
            vx = (x - trajectory[-5][0]) / 0.08
            expected = x + 0.49 * np.clip(vx, -0.72, 0.72)
            course = math.remainder(math.pi / 2 + np.clip(0.95 * expected, -0.42, 0.42) - yaw, math.tau)
            yaw_rate = float(np.clip(2.38 * course, -1.12, 1.12))
            if y < BEAM - 1.44:
                cmd = ((1.72, 0.0, yaw_rate), 0.76, False)
            elif y <= BEAM + 0.91:
                cmd = ((1.55, 0.0, 0.74 * yaw_rate), 0.50, False)
            else:
                # Emerge at a jog to leave braking room at the next mark.
                cmd = ((0.98, 0.0, aim), 0.76, False)
            if y > BEAM + 1.43 and c.mode == "loco" and z > 0.66:
                stage = 4
        elif stage == 5:
            cmd = ((0.99, 0.0, aim), 0.76, False)
            if c.mode == "loco" and y >= BRACE + 1.02:
                if transfer is None:
                    transfer = i
                if i - transfer < 24:
                    cmd = ((0.65, 0.0, aim), 0.76, False)
                elif u > 0.968 and z > 0.695 and abs(x) < 0.31 and abs(turn) < 0.4:
                    stage = 6
                else:
                    cmd = ((0.32, 0.0, aim), 0.76, False)
        elif stage == 6:
            gap = FLIP - y
            err = math.remainder(math.pi / 2 + np.clip(1.2 * (x + 0.10), -0.32, 0.32) - yaw, math.tau)
            speed = 2.55
            if not launched and (z < 0.64 or u < 0.93 or abs(err) > 0.60) and gap > 2.16:
                speed = 0.37
            cmd = ((speed, 0.0, float(np.clip(2.4 * err, -1.5, 1.5))), 0.76, False)
            if not launched and 1.22 <= gap <= 1.46 and v > 1.66:
                c.start_front_roll((x, FLIP), UP, 0.60, 0.39, run_out=True)
                launched = True
            if launched and c.mode == "loco" and y > FLIP + 0.74:
                stage = 7
        elif stage == 7:
            if abs(x) > 0.44 or abs(turn) > 0.52:
                cmd = ((0.84, 0.0, aim), 0.76, False)
            if END - y < 1.9 and abs(x) < 0.44:
                cmd = ((min(1.25, max(0.0, (END - y) * 1.25)), 0.0, aim), 0.76, False)
            if abs(x) > 0.71 and y > FLIP + 1.0:
                cmd = ((0.34, 0.0, aim), 0.76, False)
            if END - y < 1.46 and v > 1.2:
                cmd = ZERO
            if END - y <= 0.84:
                cmd = ZERO
            if z > 0.68 and u > 0.94 and v < 0.25 and y > END - 1.08:
                stable += 1
                if tower and stable >= 18:
                    stage = 8
                elif stable >= 76:
                    status = "complete"
                    break
            else:
                stable = 0
        elif stage == 8:
            tx = x - 0.30
            goal = HIGH - 3.42
            cmd = dock((tx, y, z, yaw, u), v, goal)
            err = math.remainder(math.pi / 2 - yaw, math.tau)
            if abs(goal - y) < 0.14 and abs(tx) < 0.19 and v < 0.26:
                (av, bv, c0), _, _ = cmd
                if abs(err) > 0.045:
                    c0 = math.copysign(max(0.55, abs(c0)), err)
                if abs(tx) > 0.038:
                    bv = math.copysign(max(0.244, abs(bv)), tx)
                if abs(goal - y) > 0.038:
                    av = math.copysign(max(0.34, abs(av)), goal - y)
                cmd = ((av, bv, c0), 0.76, False)
            if abs(goal - y) < 0.049 and abs(tx) < 0.055 and abs(err) < 0.088 and u > 0.974 and v < 0.135:
                stable += 1
                cmd = ZERO
                if stable >= 8:
                    c.roll_t = 0.0
                    ready = i + 31
                    timeout = ready + 84
                    stage = 9
            else:
                stable = 0
        elif stage == 9:
            if c.roll_t == 0.0 and c.mode == "loco":
                # Wait for the previous step to settle before asking for a new sprint.
                # Project the launch mark from the lateral offset, yaw and current velocity.
                if i == ready + 1 and ready < timeout:
                    vx, vy = w.data.qvel[:2]
                    error = (
                        -0.0536
                        - 0.3788 * (x - 0.30)
                        + 1.2306 * (y - HIGH + 3.43)
                        + 0.4753 * math.cos(yaw)
                        - 0.2003 * vx
                        + 1.3121 * vy
                    )
                    if abs(error + 0.012) > 0.016 + 0.00069 * (ready - timeout + 84):
                        ready += 1
                hip = w.data.qpos[w.pilots[bot].at.root_qpos + 7]
                if 1.09 <= HIGH - y <= 1.59 and v > 1.54 and -0.39 < hip < -0.29 and i - ready > 90:
                    c.start_hurdle((x, HIGH), UP, TOP, 0.39)
                cmd = cross.launch(pose) if i > ready else ZERO
            elif c.mode == "hurdle":
                cmd = ZERO
            else:
                err = math.remainder(math.pi * 0.5 + np.clip(x * 1.16, -0.44, 0.44) - yaw, math.tau)
                cmd = (
                    (min(1.42, max(0.0, (HIGH + 3.89 - y) * 1.1)), 0.0, float(np.clip(2.3 * err, -1.42, 1.42))),
                    0.76,
                    False,
                )
                if y > HIGH + 3.26:
                    cmd = ZERO
                    if z > 0.68 and u > 0.94 and v < 0.25:
                        stable += 1
                        if stable >= 76:
                            status = "complete"
                            break
                    else:
                        stable = 0
        if stage == 3 and 10.25 < y < BEAM - 1.37 and c.mode == "loco":
            # Stabilize the landing before accelerating at the next opening.
            error = math.remainder(math.pi / 2 + np.clip(1.2 * x, -0.60, 0.60) - yaw, math.tau)
            if abs(error) > 0.32:
                cmd = (
                    (0.80, -0.06 * math.tanh(error * 1.7), float(np.clip(2.9 * error, -1.66, 1.66))),
                    0.76,
                    False,
                )
        if stage != previous:
            sequence.append([stage, i, *np.round((x, y, z, yaw, v), 3)])
            stable = 0
        w.step({bot: cmd}, judge=touch)
        touch(w)
        trajectory.append(w.data.qpos.copy())
        modes.append(c.mode)
        commands.append([*cmd[0], cmd[1], cmd[2]])
        if foot.look(i, w.pose(bot)):
            status = "fell"
            break
        if abs(w.pose(bot)[0]) > 1.68 or w.pose(bot)[1] > (HIGH + 6 if tower else END + 3):
            status = "outside"
            break
    q = np.array(trajectory)
    if save:
        np.savez_compressed(folder / f"{seed}.npz", qpos=q, mode=modes, command=commands)
    milestones = []
    for mark in (0.86, 3.35, DECK + 0.36, BEAM + 0.18, BRACE, FLIP + 0.20):
        h = q[abs(q[:, 1] - mark) < 0.125, 2]
        milestones.append(None if not len(h) else round(float(np.max(h)), 3))
    # The short course stops just past END. On the extended course, exclude the next vault.
    flip = q[q[:, 1] > FLIP - 0.92]
    if tower:
        flip = flip[flip[:, 1] < END]
    inverted = bool(len(flip) and (1.0 - 2.0 * (flip[:, 4:6] ** 2).sum(1)).min() < -0.55)
    audit = support.report()
    # Check actual passage at every station, including the horizontal span of the last table.
    axes = [
        (0.86, 0.64),
        (3.37, 0.65),
        (DECK + 0.38, 0.665),
        (BEAM + 0.19, 0.678),
        (BRACE, 0.401),
        (FLIP + 0.20, 0.722),
    ]
    offsets = [
        float(np.min(np.abs(q[abs(q[:, 1] - y) < 0.073, 0]))) if np.any(abs(q[:, 1] - y) < 0.073) else 9.0
        for y, _ in axes
    ]
    centered = all(dx < gate[1] for dx, gate in zip(offsets, axes))
    passed = bool(
        centered
        and all(x is not None for x in milestones)
        and milestones[2] > 0.91
        and milestones[3] < 0.66
        and milestones[4] > 0.8
        and milestones[5] > 0.97
    )
    fore = flip[:, 3:7]
    rotation = 0.0
    if len(fore):
        f, aa, b, c0 = fore.T
        angle = np.unwrap(np.arctan2(2.0 * (b * c0 - f * aa), 1.0 - 2.0 * (aa * aa + b * b)))
        rotation = abs(np.degrees(angle[-1] - angle[0]))
    allowed = {"tcn_plank", "sl_deck", "sl_rim_n", "sl_rim_s"}
    extra = {}
    if tower:
        allowed.add("high_tcn_plank")
        end = high.report()
        extra["high"] = {
            k: end[k]
            for k in (
                "over",
                "timed_support",
                "head_contacts",
                "support",
                "toe_m",
                "hand_s",
                "normal_Ns",
                "peak_N",
                "slip_m",
            )
        }
        passed = bool(
            passed
            and end["over"]
            and end["timed_support"]
            and not end["head_contacts"]
            and set(end["support"]) <= {"left_hand_collision", "right_hand_collision"}
            and (end["toe_m"] or 0.0) > 0.0
            and sum(end["hand_s"]) >= 0.025
            and end["normal_Ns"] >= 1.0
        )
    clean = bool(
        status == "complete"
        and passed
        and rotation > 306.0
        and inverted
        and audit["timed_support"]
        and audit["under"]
        and not strikes
        and set(audit["support"]) == {"left_hand_collision"}
        and sum(audit["hand_s"]) >= 0.025
        and audit["normal_Ns"] >= 1.0
        and audit["over"]
        and not (set(hits) - allowed)
    )
    return dict(
        seed=seed,
        status=status,
        seen=sequence,
        hits=hits,
        stage=stage,
        seconds=round(i * 0.02, 3),
        z=milestones,
        offsets=np.round(offsets, 4).tolist(),
        rotation=round(float(rotation), 3),
        passed=passed,
        inverted=inverted,
        palm=audit,
        **extra,
        head=sorted(strikes),
        clean=clean,
        modes=dict(Counter(modes)),
        end=q[-1, :3].round(3).tolist(),
    )


def run(directory, first, count, workers):
    """Run one continuous course per start, always including the final high vault."""
    directory.mkdir()
    path = directory / "track.xml"
    layout(path, WCT_ROOT / "arena/wct_quad_v4.xml", tower=True)
    model = ROOT / "course" / "summit"
    with ProcessPoolExecutor(workers, initializer=pilot, initargs=(path, model)) as pool:
        jobs = [(k, directory, True) for k in range(first, first + count)]
        rows = list(pool.map(segment, jobs))
    (directory / "results.json").write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
    times = [t["seconds"] for t in rows if t["clean"]]
    print(f"Seven stages completed cleanly in {len(times)}/{count} trials.")
    if times:
        print(f"Fastest {min(times):.2f} s, median {np.median(times):.2f} s.")
    return rows
