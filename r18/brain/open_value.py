"""Predict the time saved by cutting across the centre, from the first 0.9 s of motion."""

from pathlib import Path

import numpy as np

SAMPLES = (0, 15, 30, 45)


def approach(track):
    """Only four visible positions, in metres. No opponent label or orientation."""
    xy = np.asarray(track, dtype=np.float32)
    start, end = xy[0], xy[-1]
    delta = end - start
    velocity = np.diff(xy, axis=0) / 0.30
    speed = np.linalg.norm(velocity, axis=1)
    near = np.linalg.norm(end - [0.055, 4.65])
    closing = np.dot(velocity[-1], [0.055, 4.65] - end) / max(0.25, near)
    return np.r_[start, end, delta, velocity.ravel(), speed, near, closing].astype(np.float32)


class OpeningValue:
    def __init__(self):
        with np.load(Path(__file__).with_name("opening.npz")) as f:
            self.avg, self.scale = f["mean"], f["scale"]
            self.hidden = [(f["w0"], f["b0"]), (f["w1"], f["b1"])]
            self.out, self.bias = f["w2"], f["b2"]

    def gain(self, history):
        """Positive values favour the palm route. The fallback shares the same run-up."""
        samples = [xy for tick, xy in history if tick in SAMPLES]
        if len(samples) != len(SAMPLES):
            return -np.inf
        x = (approach(samples) - self.avg) * self.scale
        for w, b in self.hidden:
            x = np.tanh(x @ w + b)
        return float((x @ self.out + self.bias)[0])
