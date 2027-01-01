"""Approach marks and obstacle dimensions for the local Quad experiments."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Lane:
    board: str
    kind: str
    start: tuple
    end: tuple
    front: float  # metres from the start
    height: float
    depth: float

    @property
    def direction(self):
        return (np.array(self.end) - self.start) / self.length

    @property
    def length(self):
        return math.dist(self.start, self.end)


LANES = {
    "left-north": Lane("fl_L_top", "duck", (-1.30, -5.05), (-1.30, -2.15), 1.26, 1.054, 0.38),
    "left-south": Lane("fl_L_top", "duck", (-1.30, -2.15), (-1.30, -5.05), 1.26, 1.054, 0.38),
    "right-north": Lane("fl_R_top", "duck", (2.10, -5.05), (2.10, -2.15), 1.26, 1.054, 0.38),
    "right-south": Lane("fl_R_top", "duck", (2.10, -2.15), (2.10, -5.05), 1.26, 1.054, 0.38),
    "deck-north": Lane("sl_deck", "step", (3.35, -2.10), (3.35, 0.45), 0.88, 0.33, 0.78),
    "deck-south": Lane("sl_deck", "step", (3.35, 0.45), (3.35, -2.10), 0.89, 0.33, 0.78),
    "plate-east": Lane("sp_top", "step", (-1.35, -6.23), (1.45, -6.23), 1.02, 0.30, 0.82),
    "plank-north": Lane("tcn_plank", "roll", (0.05, -2.40), (0.05, 2.35), 3.26, 0.60, 0.40),
}
