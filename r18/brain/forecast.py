"""Predict the other runner's path and the risk of a tag from visible motion."""

from pathlib import Path

import numpy as np

LOOK_BACK = (10, 25, 50, 75)
AHEAD = (15, 40, 80, 130, 200)
TAG = (75, 200, 400)
_angles = np.arange(8) * np.pi / 4
_ring = np.stack((np.cos(_angles), np.sin(_angles)), axis=1)
_offsets = np.vstack((np.zeros((1, 2)), 0.65 * _ring, 1.45 * _ring, 2.4 * _ring))


def features(floor, chase, here, other, previous, velocity, facing):
    """Rows for either live decisions or recorded training frames, in court coordinates."""
    delta = other - here
    gap = np.linalg.norm(delta, axis=-1, keepdims=True)
    u = delta / np.maximum(gap, 0.1)
    speeds = (other[:, None] - previous) * (50.0 / np.asarray(LOOK_BACK)[None, :, None])
    enemy_v = speeds[:, 0]
    closing = ((velocity - enemy_v) * u).sum(-1, keepdims=True)
    dots = (speeds * u[:, None]).sum(-1)
    ray = other[:, None] + _offsets
    sight = here[:, None] + np.linspace(0.125, 0.875, 7)[None, :, None] * delta[:, None]
    probes = np.concatenate((ray, sight, here[:, None]), axis=1)
    ij = np.rint((probes + floor.half) / floor.cell).astype(np.int32)
    np.clip(ij, 0, floor.size - 1, out=ij)
    room = np.minimum(floor.room[ij[..., 0], ij[..., 1]], 1.4)
    return np.column_stack(
        (chase, here, other, delta, gap, u, closing, dots, facing, velocity, speeds.reshape(len(here), -1), room)
    ).astype(np.float32)


class Forecast:
    def __init__(self, floor):
        self.floor = floor
        with np.load(Path(__file__).with_name("forecast.npz")) as net:
            self.mu, self.scale = net["mean"], net["scale"]
            self.layers = [(net[f"w{i}"], net[f"b{i}"]) for i in range(3)]

    def predict(self, role, here, other, yaw, velocity, history):
        previous = np.array([history[max(0, len(history) - 1 - k // 5)][1] for k in LOOK_BACK])
        x = features(
            self.floor,
            [float(role == "chaser")],
            here[None],
            other[None],
            previous[None],
            velocity[None],
            [[np.cos(yaw), np.sin(yaw)]],
        )
        raw = (x[0] - self.mu) * self.scale
        for w, b in self.layers[:-1]:
            raw = np.maximum(raw @ w + b, 0.0)
        w, b = self.layers[-1]
        y = raw @ w + b
        points = other + (y[:10].reshape(-1, 2) * (np.asarray(AHEAD)[:, None] / 50.0))
        risk = 1.0 / (1.0 + np.exp(-np.clip(y[10:], -40.0, 40.0)))
        return points, risk
