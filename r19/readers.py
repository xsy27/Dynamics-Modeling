"""Two local opponents for testing interceptions. Both see only the normal 2 Hz game observation."""

import math


class Reader:
    """Try to get ahead of a running evader. A patient reader waits for a second observation."""

    def __init__(self, patient):
        self.patient = patient
        self.last = None
        self.intent = None

    def act(self, obs):
        target, me = obs["other"], obs["me"]
        x, y = target["x"], target["y"]
        px, py = self.last or (x, y)
        self.last = x, y
        gap = math.hypot(me["x"] - x, me["y"] - y)
        if gap < 1.9:
            return {"go": [x, y]}
        # Project the evader onto a turn or a low opening. A reversal cancels the cut.
        vx, vy = 2 * (x - px), 2 * (y - py)
        side = 1 if vx > 0.40 else -1 if vx < -0.40 else 0
        if y > 3.75 and side:
            cut = (5.10, 1.15) if side > 0 else (-4.20, 2.25)
        elif y < -4 and side:
            cut = (2.1 if side > 0 else -1.3, -2.15)
        else:
            cut = None
        commit = cut and (not self.patient or self.intent == cut)
        self.intent = cut
        if commit:
            return {"go": list(cut)}
        t = min(1.2, gap / 4)
        return {"go": [max(-5.5, min(5.5, p + t * v)) for p, v in ((x, vx), (y, vy))]}
