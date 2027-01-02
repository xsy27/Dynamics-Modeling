"""Sample the opponent's position on a simulation clock. Keep the motor loop at 50 Hz."""

from math import hypot

import numpy as np

CONTROL = 50
RATES = (2, 5, 10, 20, 50)


def due(step, hz):
    """First motor tick at or after a deadline, including tick zero. No cumulative drift at 20 Hz."""
    return step * hz // CONTROL != (step - 1) * hz // CONTROL


class Track:
    """Keep copies of past samples only. The short extrapolation is an optional control condition."""

    def __init__(self, hz, method="hold"):
        if hz not in RATES or method not in ("hold", "linear"):
            raise ValueError((hz, method))
        self.hz, self.method = hz, method
        self.t = self.last = -1
        self.xy = None
        self.velocity = np.zeros(2)
        self.count = 0

    def update(self, step, sample=None):
        if step != self.t + 1 or due(step, self.hz) != (sample is not None):
            raise ValueError("Unexpected observation or skipped control tick")
        self.t = step
        if sample is not None:
            point = np.array(sample, dtype=float, copy=True)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("Need a finite x and y")
            if self.xy is not None:
                speed = (point - self.xy) * (CONTROL / (step - self.last))
                self.velocity = speed * min(1.0, 3.0 / max(0.01, hypot(*speed)))
            self.last, self.xy = step, point
            self.count += 1
        if self.method == "linear" and self.last < step:
            dt = (step - self.last) / CONTROL
            return self.xy + self.velocity * (dt * (1.0 - 0.65 * dt))
        return self.xy.copy()
