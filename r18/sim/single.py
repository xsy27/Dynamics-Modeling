"""Measure passages from perturbed approaches in the wall-free Quad."""

import math

import numpy as np
from agile import WCT_ROOT as WCT, svm
import navigate
import referee
import terrain
from crossings import recover, steer
from parkour_skills import MultiSkillController

ROBOT = "g1"


def start(lane, seed):
    """Use the original offsets and yaw spread for each skill."""
    rng = np.random.default_rng(seed)
    dx, dy, angle = {"duck": (0.18, 0.15, 0.24), "step": (0.10, 0.08, 0.12), "roll": (0.18, 0.12, 0.14)}[
        lane.kind
    ]
    offset = rng.uniform(-dx, dx), rng.uniform(-dy, dy)
    x, y = lane.direction
    if lane.kind == "step":
        offset = np.array([-y, x]) * offset[0] + lane.direction * offset[1]
    return (*np.add(lane.start, offset), math.atan2(y, x) + rng.uniform(-angle, angle))


def trial(world, control, parts, line, lane, seed, original, centered=False):
    world.clear()
    world.place(ROBOT, *start(lane, seed), seed=seed)
    world.settle()
    control.reset()
    feet = referee.Footing()
    board = parts[lane.board]
    heading, span = lane.direction, lane.length
    hit, above, under, inverted = set(), False, False, False
    landed = None
    pitch, rotated = 0.0, 0.0
    lowest, longest, tilt = math.inf, 0, 1.0
    floor = world.model.geom("floor").id
    head = world.model.geom(f"{ROBOT}/head_collision")
    headroom = math.inf
    if referee.hips_out(world.pose(ROBOT), line):
        return {"result": "outside start"}

    def contacts(scene):
        nonlocal headroom
        if lane.kind == "duck":
            hit.update(referee.touched(scene, ROBOT, floor))
            # A thin rail can pass through the gap between the collision shapes at the neck.
            # Check the whole head against the lower rim even in the absence of contact.
            hx, hy, hz = scene.data.geom_xpos[head.id]
            if board[0][0] <= hx <= board[1][0] and board[0][1] <= hy <= board[1][1]:
                headroom = min(headroom, lane.height - hz - head.size[0])

    def finish(result):
        return dict(
            result=result,
            seconds=None if landed is None else round((landed + 1) * world.dt, 3),
            contacts=sorted(hit),
            above=bool(above),
            under=bool(under),
            inverted=bool(inverted),
            headroom=None if not math.isfinite(headroom) else round(float(headroom), 5),
            forward_degrees=round(math.degrees(rotated), 1),
            low_s=round(longest * world.dt, 3),
            min_z=round(float(lowest), 3),
            min_upright=round(float(tilt), 3),
        )

    for step in range(round(9 / world.dt)):
        pose = world.pose(ROBOT)
        if landed is None:
            command = steer(control, lane, pose, world.speed(ROBOT), original=original, centered=centered)
        else:
            command = recover(lane, original)
        world.step({ROBOT: command}, judge=contacts)
        contacts(world)
        pose = world.pose(ROBOT)
        x, y, z, _, upright = pose
        lowest, tilt = min(lowest, z), min(tilt, upright)
        fallen = feet.look(step, pose)
        if feet.low:
            longest = max(longest, feet.low[1] - feet.low[0])
        if fallen:
            return finish("fell")
        if referee.hips_out(pose, line):
            return finish("out")
        above |= navigate.over(board, x, y, z)
        under |= board[0][0] <= x <= board[1][0] and board[0][1] <= y <= board[1][1] and z < board[0][2]
        inverted |= upright < -0.5 and control.mode == "front_roll"
        if lane.kind == "roll":
            # Project the pelvis up axis onto the lane. Crossing the branch cut is part of the roll.
            root = world.pilots[ROBOT].at.root_qpos
            up = svm.rotation(world.data.qpos[root + 3 : root + 7])[:, 2]
            angle = math.atan2(heading @ up[:2], up[2])
            rotated += math.remainder(angle - pitch, math.tau)
            pitch = angle
        along = (np.array([x, y]) - lane.start) @ heading
        if landed is None and along >= span and z >= 0.65 and control.mode == "loco":
            landed = step
        if landed is not None and step - landed > 75 and not feet.down:
            if lane.kind == "duck" and (not under or hit):
                return finish("contact" if hit else "missed")
            if lane.kind == "duck" and (not math.isfinite(headroom) or headroom < 0.0):
                return finish("head not clear")
            if lane.kind == "roll" and (not inverted or rotated < math.radians(315)):
                return finish("no inversion")
            if lane.kind != "duck" and not above:
                return finish("not over")
            if z < 0.65 or upright < 0.85 or along < span - 0.20:
                return finish("unstable")
            return finish("clean")
    return finish("late")
