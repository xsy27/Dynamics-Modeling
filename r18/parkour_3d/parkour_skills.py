"""Switch between the G1 policies in the Quad experiments. These use simulator state and terrain rays."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort


def _load_policy(directory, *, optional=False):
    if optional and (directory is None or not (Path(directory) / "policy.onnx").is_file()):
        return None, None
    path = Path(directory) / "policy.onnx"
    meta = json.loads((path.parent / "meta.json").read_text())
    scale = np.asarray(meta["action_scale"], dtype=np.float64)
    scale.flags.writeable = False
    meta["action_scale"] = scale
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    def run(x: np.ndarray) -> np.ndarray:
        return sess.run([out_name], {in_name: x.astype(np.float32)})[0][0].astype(np.float64)

    return meta, run


def _history(history, frame, length):
    """Repeat the first frame on entry. Thereafter keep the newest frame last."""
    if history is None or history.shape != (length, len(frame)):
        return np.repeat(frame[None], length, axis=0)
    history[:-1] = history[1:]
    history[-1] = frame
    return history


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _robot_proprio(data: mujoco.MjData, at, default_pos: np.ndarray, ang_scale: float, jvel_scale: float):
    """Gravity, gyro and joint state in the order used for training."""
    w, x, y, z = map(float, data.qpos[at.root_qpos + 3 : at.root_qpos + 7])
    grav_b = -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    ang_vel_b = data.sensordata[at.gyro : at.gyro + 3] * ang_scale
    jpos_rel = data.qpos[at.qpos] - default_pos
    jvel = data.qvel[at.dof] * jvel_scale
    return grav_b, ang_vel_b, jpos_rel, jvel


@lru_cache(maxsize=8)
def _scan_grid(size, res, offset):
    """The ray origins in the pelvis frame are fixed for each policy."""
    sx, sy = size
    rx, ry = res
    ox, oy = offset
    xs = np.arange(-sx / 2.0, sx / 2.0 + rx * 0.5, rx) + ox
    ys = np.arange(-sy / 2.0, sy / 2.0 + ry * 0.5, ry) + oy
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    return gx.ravel(), gy.ravel()


def compute_terrain_scan_50(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pelvis_pos: np.ndarray,
    yaw: float,
    robot_body_ids: set[int],
    size=(1.8, 0.8),
    res=(0.2, 0.2),
    offset=(0.6, 0.0),
    max_dist: float = 3.0,
    mask_high_rel: bool = False,
) -> np.ndarray:
    """Heights relative to the expected floor, in the order seen in training."""
    lx, ly = _scan_grid(tuple(size), tuple(res), tuple(offset))
    cy, sy_ang = math.cos(yaw), math.sin(yaw)
    z = float(pelvis_pos[2])
    points = np.empty((len(lx), 3))
    points[:, 0] = pelvis_pos[0] + cy * lx - sy_ang * ly
    points[:, 1] = pelvis_pos[1] + sy_ang * lx + cy * ly
    points[:, 2] = z + 0.05
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geomid_out = np.zeros(1, dtype=np.int32)

    heights = np.empty(len(lx))
    for k, point in enumerate(points):
        dist = mujoco.mj_ray(model, data, point, ray_dir, geomgroup, 1, -1, geomid_out)
        if dist < 0.0 or dist > max_dist:
            heights[k] = 0.0 if mask_high_rel else z - 2.0
        elif mask_high_rel and lx[k] < 0.0 and (point[2] - dist) > 0.48:
            # Ignore tall obstacles directly behind the heels on launch; keep forward scan intact.
            heights[k] = 0.0
        elif point[2] - dist <= z - 0.08:
            heights[k] = point[2] - dist
        elif mask_high_rel:
            heights[k] = 0.0
        else:
            # The early step policy used a second ray below a high beam.
            point[2] = z - 0.12
            dist = mujoco.mj_ray(model, data, point, ray_dir, geomgroup, 1, -1, geomid_out)
            heights[k] = point[2] - dist if 0.0 <= dist <= max_dist else 0.0
    return np.clip(0.75 - (z - heights), -0.65, 0.65 if mask_high_rel else 0.90)


def _rear_obstacle_close(model: mujoco.MjModel, data: mujoco.MjData, pelvis_pos: np.ndarray, yaw: float) -> bool:
    """Check whether a solid obstacle lies within 0.40 m behind the feet before a standing step launch."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    z = float(pelvis_pos[2])
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geomid_out = np.zeros(1, dtype=np.int32)
    for lx in (-0.30, -0.40):
        for ly in (-0.22, -0.10, 0.0, 0.10, 0.22):
            pt = np.array(
                [pelvis_pos[0] + cy * lx - sy * ly, pelvis_pos[1] + sy * lx + cy * ly, z + 0.05], dtype=np.float64
            )
            dist = mujoco.mj_ray(model, data, pt, ray_dir, geomgroup, 1, -1, geomid_out)
            if 0.0 <= dist <= 2.0 and (pt[2] - dist) > 0.25:
                return True
    return False


# Sagittal reflection swaps the limbs. Angular velocity is an axial vector.
_SWAP = np.r_[6:12, 0:6, 12:15, 22:29, 15:22]
_SIGN = np.array([1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1] + [1, -1, -1, 1, -1, 1, -1] * 2)
_STATE = np.r_[0:6, _SWAP + 6, _SWAP + 35, _SWAP + 64, 93:98]
_FLIP = np.r_[1, -1, 1, -1, 1, -1, _SIGN, _SIGN, _SIGN, 1, -1, -1, -1, -1]
_DAMP = 1.0 - np.array([0.878, 0.878, 0.878, 0.829, 0.943, 0.943] * 2 + [0.83] * 3 + [0.492] * 14)


class MultiSkillController:
    """Switch policies on the same G1 and blend joint targets on return to a walk."""

    def __init__(
        self,
        loco_dir: Path,
        crouch_dir: Path | None = None,
        step_jump_dir: Path | None = None,
        front_roll_dir: Path | None = None,
        hurdle_dir: Path | None = None,
    ):
        self.loco_dir = Path(loco_dir)
        self.loco_meta, self.loco_fn = _load_policy(self.loco_dir)
        self.crouch_meta, self.crouch_fn = _load_policy(crouch_dir, optional=True)
        self.step_meta, self.step_fn = _load_policy(step_jump_dir, optional=True)
        self.roll_meta, self.roll_fn = _load_policy(front_roll_dir, optional=True)
        self.hurdle_meta, self.hurdle_fn = _load_policy(hurdle_dir or self.loco_dir.parent / "palm", optional=True)

        self.default_pos = np.array(self.loco_meta["default_joint_pos"], dtype=np.float64)
        self.loco_scale = self.loco_meta["action_scale"]
        self.loco_ema = float(self.loco_meta.get("action_ema", 1.0))
        self.loco_cmd_ema = float(self.loco_meta.get("cmd_ema", 1.0))
        run_cmd_v = (
            float(self.loco_meta.get("command_velocity", [[0] * 3] * 7)[6][0])
            if len(self.loco_meta.get("command_velocity", [])) > 6
            else 3.20
        )
        self.loco_sprint_gain = max(1.0, min(1.25, run_cmd_v / 3.20))
        self.gait_clock = self.loco_meta.get("gait_clock", {"f_min": 1.20, "f_slope": 0.26, "f_max": 2.10})
        self.has_ct = self.loco_meta.get("crouch_taunt") is not None
        self.dt = float(self.loco_meta["control_dt"])
        self.ang_scale = float(self.loco_meta["obs_scale"]["base_ang_vel"])
        self.jvel_scale = float(self.loco_meta["obs_scale"]["joint_vel"])

        self.experts = {}
        self.air = {}
        self.reset()

    def reset(self):
        self.mode = "loco"
        self.phase = 0.5 * math.pi
        self.last_action = np.zeros(len(self.default_pos), dtype=np.float64)
        self.last_scale = self.loco_scale
        self.loco_hist: np.ndarray | None = None
        self.step_hist: np.ndarray | None = None
        self.roll_hist: np.ndarray | None = None
        self.smooth_cmd = np.zeros(3, dtype=np.float64)
        self._prev_q_tgt: np.ndarray | None = None
        self._blend_from_q: np.ndarray | None = None
        self._blend_rem = 0
        self._blend_tot = 1
        self._arm_q_filt = self.default_pos[15:].copy()
        self._post_crouch_ramp = 0
        self._stride_mix = 0.0
        self._turn_budget = 0
        self._run_ticks = 0
        self._post_roll_ramp = 0
        self._step_pre = 0
        self._step_from_pre = False
        self._step_blend_in = False
        self._step_armed = True

        # Active front-roll maneuver state
        self.roll_t = 0.0
        self.roll_went_inv = False
        self.linked = False
        self.run_out = False
        self.roll_obs_origin = np.zeros(2, dtype=np.float64)
        self.roll_heading = np.array([1.0, 0.0], dtype=np.float64)
        self.roll_obs_h = 0.55
        self.roll_obs_len = 0.55
        self.roll_dur = float(self.roll_meta["roll_duration"]) if self.roll_meta else 1.45
        self.reach_xy = None
        self.extension = 0.0
        self.side = 1.0

    def _reach(self, q, waist, upright):
        """Blend a single open hand toward a visible rival, keeping the legs under policy control."""
        active = self.reach_xy is not None and upright > 0.93
        self.extension = min(1.0, self.extension + 0.085) if active else max(0.0, self.extension - 0.11)
        if self.extension == 0.0:
            return q
        if active:
            x, y = self.reach_xy
            theta = math.atan2(y, x) - float(waist[0])
            if self.extension < 0.13:
                self.side = 1.0 if theta >= 0.0 else -1.0
            # Each shoulder sits 14 cm from the middle. Aim for the near side of the torso.
            roll = np.clip(0.16 + theta * self.side, -0.24, 1.3)
            pitch = np.clip(-1.21 - float(waist[2]), -1.55, -0.80)
            self.reach_q = np.array([pitch, self.side * roll, 0.0, 1.34, 0.0, 0.04, 0.0])
        start = 15 if self.side > 0 else 22
        w = self.extension**2 * (3.0 - 2.0 * self.extension)
        arm = q[start : start + 7]
        arm += w * (self.reach_q - arm)
        return q

    def _scale(self, meta):
        """Express the last action in the new policy's units when switching skills."""
        scale = meta["action_scale"]
        if scale is not self.last_scale:
            if not np.allclose(self.last_scale, scale):
                ratio = self.last_scale / np.maximum(scale, 1e-6)
                self.last_action = np.clip(self.last_action * ratio, -3.2, 3.2)
            self.last_scale = scale
        return scale

    def _start_blend(self, steps: int = 8):
        if self._prev_q_tgt is not None and steps > 0:
            self._blend_from_q = self._prev_q_tgt.copy()
            self._blend_rem = steps
            self._blend_tot = steps

    def _finish_q(self, q_tgt: np.ndarray) -> np.ndarray:
        if self._blend_rem > 0 and self._blend_from_q is not None:
            alpha = 1.0 - (self._blend_rem / float(self._blend_tot + 1))
            q_out = (1.0 - alpha) * self._blend_from_q + alpha * q_tgt
            self._blend_rem -= 1
        else:
            q_out = q_tgt
        self._prev_q_tgt = q_out.copy()
        return q_out

    def _airborne_policy(self, name):
        if name not in self.air:
            self.air[name] = _load_policy(self.loco_dir.parent / name)
        return self.air[name]

    def start_front_roll(
        self,
        obs_front_xy: tuple[float, float],
        heading_xy: tuple[float, float],
        obs_h: float,
        obs_len: float,
        *,
        run_out=False,
    ):
        if self.roll_fn is None:
            return
        # The inclined ladder and an open runway call for different landing speeds.
        self.air_policy = self._airborne_policy("flight") if run_out else (self.roll_meta, self.roll_fn)
        self.roll_dur = float(self.air_policy[0]["roll_duration"])
        self.mode = "front_roll"
        self.roll_t = 0.0
        self.roll_went_inv = False
        self.linked = run_out
        self.run_out = run_out
        self.roll_obs_origin = np.array(obs_front_xy, dtype=np.float64)
        h = np.array(heading_xy, dtype=np.float64)
        self.roll_heading = h / (np.linalg.norm(h) + 1e-9)
        self.roll_obs_h = float(obs_h)
        self.roll_obs_len = float(obs_len)
        self.roll_hist = None

    def start_hurdle(self, front, heading, height, depth):
        """Use the upright running policy on a measured sill, with its own clock and action history."""
        if self.hurdle_fn is None:
            raise ValueError("no running hurdle policy")
        if height >= 0.96:
            self.air_policy = self._airborne_policy("summit")
        elif height >= 0.74:
            self.air_policy = self._airborne_policy("high")
        else:
            self.air_policy = self.hurdle_meta, self.hurdle_fn
        self.mode = "hurdle"
        self.roll_t = 0.0
        self.roll_obs_origin = np.asarray(front, dtype=float)
        self.roll_heading = np.asarray(heading, dtype=float)
        self.roll_heading /= np.linalg.norm(self.roll_heading)
        self.roll_obs_h = float(height)
        self.roll_obs_len = float(depth)
        self.roll_hist = None
        self.last_action.fill(0.0)
        self._blend_rem = 0

    def start_crossing(self, name, front, forward, height, depth, duration=None, side=None):
        """Start a measured, directional motion at its approach mark."""
        if name not in self.experts:
            self.experts[name] = _load_policy(self.loco_dir.parent / name)
        meta, _ = self.experts[name]
        self.mode = name
        self._scale(meta)
        self.expert_time = 0.0
        self.handoff = duration or float(meta["duration"])
        self.expert_hist = None
        self.expert_front = np.array(front, dtype=float)
        self.expert_axis = np.array(forward, dtype=float)
        self.expert_h = height
        self.expert_l = depth
        self.expert_side = side
        self._blend_rem = 0
        self.last_action.fill(0.0)

    def _cross(self, q, gravity, omega, joints, rates):
        meta, policy = self.experts[self.mode]
        t = min(1.5, self.expert_time / meta["duration"])
        angle = math.tau * min(t, 1.0)
        x, y, h, w, a, b, c = q
        dx, dy = self.expert_front - (x, y)
        fx, fy = self.expert_axis
        along, side = dx * fx + dy * fy, dx * fy - dy * fx
        vx, vy = 1.0 - 2.0 * (b * b + c * c), 2.0 * (w * c + a * b)
        last = h
        if self.mode == "brace":
            last = fx if self.expert_side is None else self.expert_side
        elif self.mode == "sled":
            last = -fy
        frame = np.concatenate(
            (
                gravity,
                omega,
                joints,
                rates,
                self.last_action,
                [
                    np.clip(0.5 * along, -2.0, 2.0),
                    self.expert_h,
                    self.expert_l,
                    t,
                    math.sin(angle),
                    math.cos(angle),
                    np.clip(side, -1.0, 1.0),
                    vy * fx - vx * fy,
                    vx * fx + vy * fy,
                    last,
                ],
            )
        )
        self.expert_hist = _history(self.expert_hist, frame, int(meta["history_length"]))
        output = policy(self.expert_hist.reshape(1, -1))
        ema = float(meta["action_ema"])
        self.last_action = ema * output + (1.0 - ema) * self.last_action
        target = self._finish_q(self.default_pos + self._scale(meta) * self.last_action)
        self.expert_time += self.dt
        # The roll can carry us to the far rail. Let the stabilizer brake a fast
        # landing for four extra ticks. Blend out earlier once the stance settles.
        settled = self.mode == "rise" and self.expert_time + 1e-7 >= 1.98 and q[1] >= 4.74
        if settled or self.expert_time + 1e-7 >= self.handoff:
            stepping = self.mode == "sled"
            hurdle = self.mode == "brace" and self.expert_axis[0] < -0.9
            if settled or stepping or hurdle:
                self.last_action.fill(0.0)
            self.mode = "loco"
            self.phase = 0.5 * math.pi
            self.smooth_cmd.fill(0.0)
            self.loco_hist = None
            ticks = int(meta.get("blend", 5))
            if settled:
                ticks = 9
            elif stepping:
                ticks = 7
            elif hurdle:
                ticks = 6
            self._start_blend(ticks)
        return target

    def _tick_phase(self, vx: float, vy: float, wz: float, clock: dict | None = None) -> tuple[float, float]:
        gc = clock or self.gait_clock
        eff_spd = math.hypot(vx, vy) + 0.35 * abs(wz)
        if eff_spd < 0.12:
            self.phase = 0.5 * math.pi
        else:
            f = min(gc["f_max"], max(gc["f_min"], gc["f_min"] + gc["f_slope"] * eff_spd))
            self.phase = (self.phase + 2.0 * math.pi * f * self.dt) % (2.0 * math.pi)
        return math.sin(self.phase), math.cos(self.phase)

    def step_control(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        at,
        vel_cmd: tuple[float, float, float],
        cmd_z: float = 0.76,
        use_step_jump: bool = False,
        robot_body_ids: set[int] | None = None,
    ) -> np.ndarray:
        """Returns 29-DoF target joint positions for MuJoCo PD actuators."""
        grav_b, ang_vel_b, jpos_rel, jvel = _robot_proprio(
            data, at, self.default_pos, self.ang_scale, self.jvel_scale
        )

        if self.mode in self.experts:
            root = data.qpos[at.root_qpos : at.root_qpos + 7]
            return self._cross(root, grav_b, ang_vel_b, jpos_rel, jvel)

        if self.mode in ("front_roll", "hurdle"):
            vault = self.mode == "hurdle"
            meta, policy = self.air_policy
            duration = float(meta["roll_duration"])
            scale = self._scale(meta)
            p_xy = data.qpos[at.root_qpos : at.root_qpos + 2]
            pelvis_z = float(data.qpos[at.root_qpos + 2])
            dx_front = float(np.dot(self.roll_obs_origin - p_xy, self.roll_heading))
            if grav_b[2] > 0.45:
                self.roll_went_inv = True
            dx_norm = float(np.clip(dx_front / 2.0, -2.0, 2.0))
            ph = float(np.clip(self.roll_t / duration, 0.0, 1.5))
            ang = 2.0 * math.pi * min(ph, 1.0)
            frame = np.concatenate(
                [
                    grav_b,
                    ang_vel_b,
                    jpos_rel,
                    jvel,
                    self.last_action,
                    [dx_norm, self.roll_obs_h, self.roll_obs_len, ph, math.sin(ang), math.cos(ang)],
                ]
            )
            h_len = int(meta["history_length"])
            self.roll_hist = _history(self.roll_hist, frame, h_len)
            raw = policy(self.roll_hist.reshape(1, -1))
            ema = float(meta.get("action_ema", 0.65))
            self.last_action = ema * raw + (1.0 - ema) * self.last_action
            self.roll_t += self.dt
            if vault:
                target = self._finish_q(self.default_pos + scale * self.last_action)
                if self.roll_t >= duration + 0.02:
                    self.mode = "loco"
                    self.phase = 0.5 * math.pi
                    self.loco_hist = None
                    self._start_blend(6)
                return target
            pitch_rate = abs(float(data.sensordata[at.gyro + 1]))
            landed_clean = (
                self.roll_went_inv
                and self.roll_t >= 1.05
                and dx_front <= -(self.roll_obs_len + 0.05)
                and grav_b[2] < -0.88
                and pelvis_z > 0.68
                and pitch_rate < 2.8
            )
            cleared_far = (
                self.roll_went_inv
                and self.roll_t >= 1.10
                and dx_front <= -(self.roll_obs_len + 0.90)
                and grav_b[2] < -0.92
                and pelvis_z > 0.55
                and pitch_rate < 2.4
            )
            exit_at = 1.42 if self.run_out else self.roll_dur + 0.35
            if (not self.linked and (landed_clean or cleared_far)) or self.roll_t >= exit_at:
                self.mode = "loco"
                self.loco_hist = None
                self.phase = 0.5 * math.pi
                self._start_blend(6)
                self._post_roll_ramp = 20
            return self._finish_q(self.default_pos + scale * self.last_action)

        vx, vy, wz = float(vel_cmd[0]), float(vel_cmd[1]), float(vel_cmd[2])

        if use_step_jump and self.step_fn is not None:
            if self.mode != "step_jump" and self._step_armed:
                pelvis_pos = data.qpos[at.root_qpos : at.root_qpos + 3]
                yaw = _quat_yaw(data.qpos[at.root_qpos + 3 : at.root_qpos + 7])
                v_xy = math.hypot(float(data.qvel[at.root_dof]), float(data.qvel[at.root_dof + 1]))
                rear = _rear_obstacle_close(model, data, pelvis_pos, yaw)
                is_live = float(np.linalg.norm(self.last_action)) > 1e-4
                self._step_blend_in = (not rear) and is_live
                n_pre = 9 if rear else (6 if is_live else 0)
                if v_xy < 0.45 and n_pre > 0:
                    self._step_pre = n_pre
                    self._step_from_pre = True
                self._step_armed = False
            if self._step_pre > 0:
                q_pre = self.step_control(
                    model, data, at, (1.83, 0.0, wz), cmd_z=0.76, use_step_jump=False, robot_body_ids=robot_body_ids
                )
                self._step_pre -= 1
                if self._step_pre == 0:
                    self.phase = 0.5 * math.pi
                return q_pre
            if self.mode != "step_jump":
                self.step_hist = None
                v_xy_cur = math.hypot(float(data.qvel[at.root_dof]), float(data.qvel[at.root_dof + 1]))
                if (not self._step_from_pre) and v_xy_cur < 0.35 and float(np.linalg.norm(self.last_action)) > 1e-4:
                    # Clear stale standing locomotion actions so a live standing step launch matches cold-start qual.
                    self.last_action[:] = 0.0
                    self.phase = 0.5 * math.pi
                    self._prev_q_tgt = None
                if getattr(self, "_step_blend_in", False):
                    self._start_blend(4)
                self._step_from_pre = False
                self._step_blend_in = False
            self.mode = "step_jump"
            sph, cph = self._tick_phase(vx, vy, wz, self.step_meta.get("gait_clock"))
            scale = self._scale(self.step_meta)
            pelvis_pos = data.qpos[at.root_qpos : at.root_qpos + 3]
            yaw = _quat_yaw(data.qpos[at.root_qpos + 3 : at.root_qpos + 7])
            scfg = self.step_meta.get("scan", {})
            scan = compute_terrain_scan_50(
                model,
                data,
                pelvis_pos,
                yaw,
                robot_body_ids or set(),
                size=tuple(scfg.get("size", (1.8, 0.8))),
                res=tuple(scfg.get("resolution", (0.2, 0.2))),
                offset=tuple(scfg.get("offset", (0.6, 0.0))),
                mask_high_rel=bool(scfg.get("mask_high_rel", False)),
            )
            frame = np.concatenate([grav_b, ang_vel_b, jpos_rel, jvel, self.last_action, [vx, vy, wz, sph, cph]])
            h_len = int(self.step_meta["history_length"])
            self.step_hist = _history(self.step_hist, frame, h_len)
            obs = np.concatenate([self.step_hist.ravel(), scan])[None, :]
            raw = self.step_fn(obs)
            ema = float(self.step_meta.get("action_ema", 0.58))
            self.last_action = ema * raw + (1.0 - ema) * self.last_action
            self.loco_hist = None
            return self._finish_q(self.default_pos + scale * self.last_action)

        want_crouch = cmd_z < 0.65
        if self._step_pre == 0:
            self._step_armed = True
        prev_mode = self.mode
        self.mode = "crouch" if want_crouch else "loco"
        if prev_mode != self.mode:
            self.loco_hist = None
            self.smooth_cmd = np.array([vx, vy, wz], dtype=np.float64)
            if prev_mode == "crouch" and self.mode == "loco":
                self._start_blend(8)
                self._post_crouch_ramp = 20
            elif prev_mode == "step_jump" and self.mode == "loco":
                self._start_blend(3)

        if want_crouch and self.crouch_fn is not None:
            active_fn, active_meta = self.crouch_fn, self.crouch_meta
            use_ct_dims = active_meta.get("crouch_taunt") is not None
        else:
            active_fn, active_meta = self.loco_fn, self.loco_meta
            use_ct_dims = self.has_ct
            if self._post_roll_ramp > 0:
                frac = 1.0 - (self._post_roll_ramp / 20.0)
                vx = min(vx, 1.15 + 1.25 * frac)
                wz = float(np.clip(wz, -1.20, 1.20))
                self._post_roll_ramp -= 1
            elif self._post_crouch_ramp > 0:
                pelvis_z = float(data.qpos[at.root_qpos + 2])
                if grav_b[2] < -0.94 and pelvis_z > 0.70:
                    self._post_crouch_ramp = 0
                else:
                    frac = 1.0 - (self._post_crouch_ramp / 20.0)
                    vx = min(vx, 1.55 + 0.90 * frac)
                    wz = float(np.clip(wz, -1.35, 1.35))
                    self._post_crouch_ramp -= 1
            # Give the two legs equal influence on straight sprints. Let the original
            # turn and balance reflexes take over as soon as they are needed.
            steady = vx >= 2.80 and abs(wz) < 0.52 and grav_b[2] < -0.966
            self._run_ticks = self._run_ticks + 1 if steady else 0
            self._stride_mix = min(1.0, max(0.0, (self._run_ticks - 8) * 0.10))
            if self._stride_mix > 0.0:
                vx += self._stride_mix * (2.664 - vx)
                self._turn_budget = 34
            elif self._turn_budget > 0:
                self._turn_budget -= 1
                if abs(wz) >= 1.6 and vx > 0.35:
                    wz = float(np.clip(wz * (1.16 if wz > 0.0 else 1.05), -2.86, 2.86))
                    vx *= 0.74
            if vx > 1.85:
                vx = min(3.95, vx * self.loco_sprint_gain)
            if self.loco_cmd_ema < 1.0:
                self.smooth_cmd = (
                    self.loco_cmd_ema * np.array([vx, vy, wz], dtype=np.float64)
                    + (1.0 - self.loco_cmd_ema) * self.smooth_cmd
                )
                vx, vy, wz = float(self.smooth_cmd[0]), float(self.smooth_cmd[1]), float(self.smooth_cmd[2])

        clock = active_meta.get("gait_clock")
        if self.mode != "loco":
            self._stride_mix = 0.0
            self._turn_budget = 0
            self._run_ticks = 0
        if self._stride_mix > 0.0:
            clock = dict(clock, f_max=2.366, f_slope=0.304)
        sph, cph = self._tick_phase(vx, vy, wz, clock)
        scale = self._scale(active_meta)
        parts = [
            grav_b,
            ang_vel_b,
            jpos_rel,
            jvel,
            self.last_action,
            np.array([vx, vy, wz, sph, cph], dtype=np.float64),
        ]
        if use_ct_dims:
            parts.append(np.array([cmd_z, 0.0], dtype=np.float64))
        frame = np.concatenate(parts)
        h_len = int(active_meta["history_length"])
        self.loco_hist = _history(self.loco_hist, frame, h_len)
        raw = active_fn(self.loco_hist.reshape(1, -1))
        if self._stride_mix > 0.0:
            reflected = self.loco_hist[:, _STATE] * _FLIP
            other = active_fn(reflected.reshape(1, -1))[_SWAP] * _SIGN
            raw += (0.463 * self._stride_mix) * (other - raw)
            raw += self._stride_mix * _DAMP * (self.last_action - raw)
            acceleration = self.loco_hist[-1, 35:47] - self.loco_hist[-2, 35:47]
            raw[:12] -= np.clip(0.332 * self._stride_mix * acceleration, -0.125, 0.125)
        ema = float(active_meta.get("action_ema", self.loco_ema))
        if ema < 1.0:
            self.last_action = ema * raw + (1.0 - ema) * self.last_action
        else:
            self.last_action = raw
        self.step_hist = None
        q_tgt = self.default_pos + scale * self.last_action
        calm = active_meta.get("calm_arms")
        if calm and not want_crouch:
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(grav_b[2])))))
            spin_raw = data.sensordata[at.gyro : at.gyro + 3]
            w_xy = math.hypot(float(spin_raw[0]), float(spin_raw[1]))
            t0 = float(calm.get("release_tilt", 11.0))
            w0 = float(calm.get("release_w", 1.90))
            urg = max(min(1.0, max(0.0, (tilt_deg - t0) / 5.0)), min(1.0, max(0.0, (w_xy - w0) / 1.1)))
            g_min = float(calm.get("gain_min", 0.30))
            a_min = float(calm.get("ema_min", 0.26))
            g_arm = g_min + urg * (1.0 - g_min)
            a_arm = a_min + urg * (0.90 - a_min)
            arm_des = self.default_pos[15:] + g_arm * (q_tgt[15:] - self.default_pos[15:])
            self._arm_q_filt = a_arm * arm_des + (1.0 - a_arm) * self._arm_q_filt
            q_tgt[15:] = self._arm_q_filt
        if self.mode == "loco" and (self.reach_xy is not None or self.extension):
            q_tgt = self._reach(q_tgt, data.qpos[at.qpos][12:15], -grav_b[2])
        return self._finish_q(q_tgt)
