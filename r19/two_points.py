"""Observation features for a 2 Hz opening. Both positions are known by the fork."""

import numpy as np

SAMPLES = (0, 25)


def approach(track):
    start, end = np.asarray(track, dtype=np.float32)
    velocity = 2.0 * (end - start)
    forward = np.array([0.055, 4.65], dtype=np.float32) - end
    near = np.linalg.norm(forward)
    closing = np.dot(velocity, forward) / max(0.25, near)
    return np.r_[start, end, velocity, np.linalg.norm(velocity), near, closing].astype(np.float32)
