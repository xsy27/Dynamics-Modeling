"""Register only our local V11 guest, leaving benchmark files and existing guests intact."""

import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WCT_ROOT = Path(os.environ["WCT_ROOT"]).expanduser().resolve()
if not (WCT_ROOT / "third_party/svm/assets/meta.json").is_file():
    raise SystemExit("Set WCT_ROOT to Benchmark_WCT and follow its SVM setup instructions.")
sys.path[:0] = [str(ROOT / "parkour_3d"), str(ROOT), str(WCT_ROOT / "humanoid"), str(WCT_ROOT / "benchmark")]
import svm  # noqa: F401

import guests
from guests import Blind, network, terms


class AgilePolicy:
    def __init__(self, directory, meta):
        self.actor = network(directory / "policy.onnx")

    def __call__(self, history, depth, command):
        return self.actor(history.reshape(1, -1))[0].astype(np.float64)


class AgilePilot(Blind):
    """Agile's six frames of proprioception. The gait clock follows the smoothed command and stops at rest."""

    def reset(self, seed=0):
        super().reset(seed)
        self.phase, self.filtered = math.pi / 2, np.zeros(3)

    def observe(self, data):
        weight, clock = self.meta["cmd_ema"], self.meta["gait_clock"]
        self.filtered = weight * self.wanted + (1.0 - weight) * self.filtered
        ahead, left, turn = self.filtered
        speed = math.hypot(ahead, left) + 0.35 * abs(turn)
        if speed < 0.12:
            self.phase = math.pi / 2
        else:
            frequency = min(clock["f_max"], clock["f_min"] + clock["f_slope"] * speed)
            self.phase = (self.phase + math.tau * frequency * self.meta["control_dt"]) % math.tau
        gravity, spin, angles, speeds, last = terms(self, data)
        scale = self.meta["obs_scale"]
        return np.concatenate(
            [
                gravity,
                scale["base_ang_vel"] * spin,
                angles,
                scale["joint_vel"] * speeds,
                last,
                self.filtered,
                [math.sin(self.phase), math.cos(self.phase)],
            ]
        )


guests.FAMILIES.setdefault("agile_wct", (AgilePolicy, AgilePilot))
