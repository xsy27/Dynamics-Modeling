"""Measured approaches, crossings and exits for the 12 m Quad."""

import hashlib
import math

import numpy as np
from quad_lanes import LANES as STANDARD
from quad_lanes import Lane

# The bench carries two 24 mm rims. Use the lowest surface, 1.058 - .024 m.
LANES = dict(STANDARD)
LANES["bench-south"] = Lane("bn_top", "duck", (5.14, 0.65), (5.14, -1.9), 1.35, 1.034, 0.35)
LANES["bench-north"] = Lane("bn_top", "duck", (5.14, -2.38), (5.14, 0.68), 1.33, 1.034, 0.35)


PALM = Lane("tcn_plank", "palm", (0.055, -2.60), (0.055, 4.52), 3.46, 0.60, 0.40)


EXPERTS = ("brace", "landing", "palm", "rise", "sled", "flight", "high", "summit")
COMBOS = {
    "palm-north": PALM,
    "flip-north": Lane("tcn_plank", "flip", (0.05, -2.40), (0.05, 4.60), 3.26, 0.60, 0.40),
    "brace-west": Lane("fl_R_brace", "brace", (4.33, -4.895), (2.19, -4.895), 0.96, 0.05 + 0.98 * 0.465 / 1.56, 0.04),
    "far-west": Lane("fl_L_brace", "brace", (-2.32, -4.925), (-4.46, -4.925), 0.96, 0.05 + 0.98 * 0.475 / 1.60, 0.04),
    "brace-east": Lane("fl_R_brace", "brace", (2.41, -4.93), (4.55, -4.93), 0.96, 0.05 + 0.98 * 0.43 / 1.56, 0.04),
}
ENTRY = {
    "palm": (0.045, 0.035, 0.035),
    "flip": (0.065, 0.041, 0.046),
    "brace": (0.074, 0.060, 0.080),
}
LANES.update(COMBOS)
# Ineligible start, and two directions with falls on independent perturbations.
EXCLUDED = {"plate-east", "deck-south", "plank-north", "flip-north"}


def marks(name):
    """The palm run starts off axis and finishes on the centre line of the ramp."""
    return (0.30, -2.60) if name == "palm-north" else COMBOS[name].start


def launch(pose):
    """Align the leading foot and leave clearance for the west ladder post."""
    x, _, _, yaw, _ = pose
    bias = float(np.clip(0.77 * (x + 0.085), -0.36, 0.36))
    turn = bias - math.remainder(yaw - math.pi * 0.5, math.tau)
    return (2.4, 0.0, float(np.clip(2.45 * turn, -1.45, 1.45))), 0.76, False


def transfer(controller, pose, speed):
    """Take the centre table on the left palm and lower the head for the inclined ladder."""
    x, y, _, yaw, _ = pose
    if controller.mode == "hurdle":
        if controller.roll_t + 1.0e-7 >= 1.08:
            controller.start_crossing("landing", (0.055, 3.165), (0.0, 1.0), 1.0908, 0.4164, 1.86)
        return (2.4, 0.0, 0.0), 0.76, False
    if controller.mode == "landing":
        return (0.0, 0.0, 0.0), 0.76, False
    if controller.roll_t == 0.0:
        if 1.16 <= 0.86 - y <= 1.395 and speed > 1.67:
            controller.start_hurdle((x, 0.86), (0.0, 1.0), 0.60, 0.40)
        return launch(pose)
    angle = math.pi / 2 + float(np.clip(1.25 * (x - 0.055), -0.42, 0.42))
    turn = 2.3 * math.remainder(angle - yaw, math.tau)
    return (min(0.88, max(0.39, 1.4 * (4.69 - y))), 0.0, float(np.clip(turn, -1.4, 1.4))), 0.76, False


def tumble(controller, pose, speed):
    """Use an inverted flight only from the separate, shorter run-up."""
    x, y, _, yaw, _ = pose
    if controller.mode == "front_roll":
        if controller.roll_t + 1.0e-8 >= 1.22:
            controller.start_crossing("rise", (0.055, 3.165), (0.0, 1.0), 1.0908, 0.4164, 2.06)
        return (2.4, 0.0, 0.0), 0.76, False
    if controller.mode == "rise":
        return (0.0, 0.0, 0.0), 0.76, False
    if controller.roll_t == 0.0:
        if 1.16 <= 0.86 - y <= 1.46 and speed > 1.67:
            controller.start_front_roll((x, 0.86), (0.0, 1.0), 0.60, 0.40)
            controller.linked = True
        bias = float(np.clip(0.82 * (x + 0.122), -0.36, 0.36))
        turn = bias - math.remainder(yaw - math.pi * 0.5, math.tau)
        return (2.55, 0.0, float(np.clip(3.12 * turn, -1.45, 1.45))), 0.76, False
    angle = math.pi / 2 + float(np.clip(1.35 * (x - 0.055), -0.50, 0.50))
    turn = 2.5 * math.remainder(angle - yaw, math.tau)
    return (min(0.83, max(0.35, 1.4 * (4.68 - y))), 0.0, float(np.clip(turn, -1.42, 1.42))), 0.76, False


def hop(controller, lane, pose):
    """Clear the diagonal tube between the two southern corridors."""
    axis = lane.direction
    offset = np.asarray(pose[:2]) - lane.start
    side = float(offset @ [-axis[1], axis[0]])
    distance = lane.length - float(offset @ axis)
    if controller.mode == "loco" and controller.roll_t == 0.0:
        controller.start_crossing(
            "brace",
            (-3.28 if lane.board == "fl_L_brace" else 3.37, lane.start[1]),
            axis,
            lane.height,
            lane.depth,
            1.70 if axis[0] < 0.0 else 1.88,
        )
        controller.roll_t = controller.dt
    if controller.mode != "loco":
        return (0.0, 0.0, 0.0), 0.76, False
    angle = math.remainder(math.atan2(axis[1], axis[0]) - pose[3], math.tau)
    turn = float(np.clip(2.2 * (angle - 0.65 * side), -1.0, 1.0))
    return (min(0.68, max(0.36, 2.0 * distance)), 0.0, turn), 0.76, False


def steer(controller, lane, pose, speed, *, original=False, centered=False):
    """Return (velocity, height, use step policy). Only the roll has to commit before take-off."""
    if lane.kind == "palm":
        return transfer(controller, pose, speed)
    if lane.kind == "flip":
        return tumble(controller, pose, speed)
    if lane.kind == "brace":
        return hop(controller, lane, pose)
    x, y, z, yaw, _ = pose
    heading = lane.direction
    along = (np.array([x, y]) - lane.start) @ heading
    remaining = lane.length - along
    target = lane.start + (along + (1.25 if lane.kind == "step" else 1.2)) * heading
    if lane.board == "bn_top":
        # Center between the Ridge posts and the bench feet. Clear the tray on the south side.
        target[0] = 5.2 if along <= lane.front + (-0.24) else 5.64
        if heading[1] > 0:
            target[0] = 5.11
        error = math.remainder(math.atan2(target[1] - y, target[0] - x) - yaw, math.tau)
        low = 0.16 <= along <= lane.front + lane.depth + 0.52
        # Leave the standing posture before the first squat cycle.
        if heading[1] > 0 and speed < 0.55 and along < 0.19:
            low = False
        v = 1.44 if low else 1.95
        if along > lane.front + lane.depth + 0.50:
            v = min(0.84, max(0.42, 1.32 * remaining))
        return (v, 0.0, float(np.clip(2.6 * error, -1.45, 1.45))), 0.5 if low else 0.76, False

    if not original and lane.kind == "duck" and heading[1] > 0:
        if along >= lane.front + 0.29:
            # Keep the outer shoulder off the legs of the tray and the sled after clearing the posts.
            target[0] -= math.copysign(0.72, lane.start[0])
        else:
            # Counter crouch drift while approaching so the right shoulder clears the inner bridge post.
            target += 0.07 * np.array([-heading[1], heading[0]])
    if lane.kind == "roll" and not (original or centered):
        # The roll tends to land to the right of the run-up. Aim 5 cm left of the centre line.
        target += 0.05 * np.array([-heading[1], heading[0]])
    angle = math.atan2(target[1] - y, target[0] - x) - yaw
    error = math.atan2(math.sin(angle), math.cos(angle))

    if lane.kind == "duck":
        low = 0.35 <= along <= lane.length - 0.30
        ahead = (1.55 if abs(error) < 0.35 else 1.05) if low else (2.35 if abs(error) < 0.40 else 1.35)
        if not original:
            # The line or the next frame is less than one stopping distance past the exit.
            low = 0.35 <= along <= lane.front + lane.depth + 0.48
            if along > lane.front + lane.depth + 0.48:
                ahead = min(0.90, max(0.42, 1.4 * remaining))
                if heading[1] > 0 and remaining < 0.20:
                    ahead = 0.0
        turn = np.clip(2.2 * error, -1.6, 1.6)
        return (ahead, 0.0, turn), 0.50 if low else 0.76, False

    if lane.kind == "step":
        if not original and heading[1] > 0:
            if controller.mode == "loco" and controller.roll_t == 0.0:
                controller.start_crossing(
                    "sled", lane.start + lane.front * heading, heading, lane.height, lane.depth, 2.26
                )
                controller.roll_t = controller.dt
            turn = 2.5 * math.remainder(math.pi / 2 + 1.1 * (x - lane.start[0]) - yaw, math.tau)
            return (min(1.2, max(0.37, remaining * 1.55)), 0.0, float(np.clip(turn, -1.2, 1.2))), 0.76, False
        if not original and heading[1] < 0:
            t_diag = min(1.15, max(0.0, (along + 1.25) / 2.81))
            tx = 3.28 + t_diag * (2.95 - 3.28)
            if along < 1.85:
                tx = max(tx, 3.08)
            target[0] = tx
            angle = math.atan2(target[1] - y, target[0] - x) - yaw
            error = math.atan2(math.sin(angle), math.cos(angle))
        turn = np.clip(1.8 * error, -1.0, 1.0)
        ahead = 2.40 if abs(error) < 0.40 else 1.45
        cutoff = 0.08 if (not original and heading[1] < 0) else 0.05
        step = (-0.25 <= along and remaining >= cutoff) or z > 0.85
        if not original and not step:
            ahead = min(0.90, max(0.40, 1.4 * remaining)) if remaining > 0.0 else 0.0
            turn = np.clip(2.0 * error, -1.2, 1.2)
        return (ahead, 0.0, turn), 0.76, step

    distance = lane.front - along
    trigger, ahead = 1.46, 2.55
    if not original and not centered:
        left = np.array([-heading[1], heading[0]])
        if controller.roll_t > 0 and controller.mode == "loco":
            # After landing from the roll, center on the corridor and brake cleanly before the next frame.
            post_target = lane.start + (along + 1.0) * heading + 0.05 * left
            post_err = math.remainder(math.atan2(post_target[1] - y, post_target[0] - x) - yaw, math.tau)
            post_ahead = min(0.90, max(0.35, 1.2 * remaining))
            return (post_ahead, 0.0, float(np.clip(2.0 * post_err, -1.2, 1.2))), 0.76, False
        lat = float((np.array([x, y]) - lane.start) @ left)
        lane_yaw = math.atan2(heading[1], heading[0])
        dyaw = math.remainder(yaw - lane_yaw, math.tau)
        des_yaw = float(np.clip(1.2 * (0.10 - lat), -0.32, 0.32))
        roll_err = math.remainder(des_yaw - dyaw, math.tau)
        if (
            controller.mode != "front_roll"
            and controller.roll_t == 0
            and 1.28 <= distance <= trigger
            and speed > 1.70
        ):
            controller.start_front_roll((x, y) + distance * heading, heading, lane.height, lane.depth)
        return (ahead, 0.0, float(np.clip(2.4 * roll_err, -1.5, 1.5))), 0.76, False
    if controller.mode != "front_roll" and controller.roll_t == 0 and 1.28 <= distance <= trigger and speed > 1.70:
        controller.start_front_roll((x, y) + distance * heading, heading, lane.height, lane.depth)
    return (ahead, 0.0, np.clip(2.0 * error, -1.5, 1.5)), 0.76, False


def recover(lane, original=False, pose=None):
    """Stop beyond the obstacle while the planner picks the next route."""
    if lane.kind == "brace" and lane.direction[0] < 0 and pose is not None:
        # Side drift can bring the shoulders back against the foot of the rail.
        x, y, _, yaw, _ = pose
        lateral = y - lane.end[1]
        # There is little run-out on the left. Brake past the first safe step.
        braking = max(-0.74, 7.3 * (x + 4.61)) if x < -4.61 else 0.0
        if abs(lateral) > 0.22:
            side = float(np.clip(1.25 * lateral, -0.35, 0.35))
            turn = float(np.clip(1.5 * math.remainder(math.pi - yaw, math.tau), -0.71, 0.71))
            forward = 0.41 if x > lane.end[0] + 0.095 else braking
            return (forward, side, turn), 0.76, False
        return (braking, 0.0, 0.0), 0.76, False
    if lane.kind == "flip" and pose is not None:
        # Brake on the far side of the sloping ladder.
        return (float(np.clip((4.87 - pose[1]) * 1.3, -0.46, 0.46)), 0.0, 0.0), 0.76, False
    ahead = 2.1 if lane.kind == "roll" else 2.2
    if not original:
        ahead = 0.0
    return (ahead, 0.0, 0.0), 0.76, False


def fingerprint(directory):
    """Both the settings and the weights must be the ones that were measured."""
    digest = hashlib.sha256()
    for name in ("meta.json", "policy.onnx"):
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()
