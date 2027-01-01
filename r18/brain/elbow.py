"""Round the southern post, square the shoulders, then jump the diagonal."""

import math

import numpy as np


class Corner:
    lead, brake, turn_at, entry, side_gain = 0.299, 1.032, -3.918, 2.061, 0.331

    def __init__(self):
        self.previous = None
        self.velocity = np.zeros(2)
        self.settled = 0
        self.time = 0

    def approach(self, pose, speed):
        here = np.asarray(pose[:2])
        if self.previous is not None:
            self.velocity = 0.61 * self.velocity + 0.39 * (here - self.previous) * 50.0
        self.previous = here
        self.time += 1
        x, y, z, yaw, upright = pose
        ex, ey = 4.33 - x, -4.895 - y
        error = math.remainder(math.pi - yaw, math.tau)
        if (
            abs(ex) < 0.058
            and abs(ey) < 0.063
            and abs(error) < 0.071
            and upright > 0.975
            and z > 0.705
            and speed < 0.219
        ):
            self.settled += 1
            # Avoid launching with lateral momentum when already aimed off the landing line.
            drift = y + 4.895 + (x - 1.90) * math.sin(yaw)
            if self.settled >= 9 and (abs(drift) < 0.16 or speed < 0.115):
                return None
            return (0.0, 0.0, 0.0), 0.76, False
        self.settled = 0
        if y > -3.38:
            target = math.atan2(-4.47 - y, 5.17 - x)
            turn = math.remainder(target - yaw, math.tau)
            ahead = self.entry if abs(turn) < 0.48 else 0.74
            return (ahead, 0.0, float(np.clip(2.51 * turn, -1.6, 1.6))), 0.76, False
        vx, vy = self.velocity
        future = y + 0.53 * vy
        heading = -math.pi / 2 - math.pi / 2 * np.clip((self.turn_at - future) / 0.75, 0.0, 1.0)
        err = math.remainder(heading - yaw, math.tau)
        turn = float(np.clip(2.77 * err, -1.99, 1.99))
        if y < -4.41:
            turn = float(np.clip(2.77 * error, -1.84, 1.84))
        gx = 1.70 * (ex - self.brake * vx + self.lead * np.clip(1.68 * speed, 0.0, 1.0))
        gy = 2.09 * (ey - self.side_gain * vy)
        if y > -4.44:
            gx *= np.clip((-3.57 - y) * 1.25, 0.14, 1.0)
        if abs(ex) < 0.30 and abs(ey) < 0.30 and speed < 0.45:
            gx -= 1.70 * self.lead * np.clip(1.68 * speed, 0.0, 1.0)
            gx -= np.clip(2.2 * ex, -0.18, 0.18)
            gy -= np.clip(2.1 * ey, -0.16, 0.16)
            gx += 2.2 * ex
            gy += 2.1 * ey
        co, sn = math.cos(yaw), math.sin(yaw)
        ahead = float(np.clip(gx * co + gy * sn, -0.55, 1.08))
        side = float(np.clip(gy * co - gx * sn, -0.44, 0.44))
        if abs(error) < 0.17 and abs(ey) < 0.115 and abs(ex) < 0.185 and speed < 0.20:
            if abs(ex) > 0.048:
                ahead = -math.copysign(0.44 if ex > 0.0 else 0.36, ex)
            if abs(ey) > 0.053:
                side = -math.copysign(0.245, ey)
        return (ahead, side, turn), 0.76, False


class West:
    """Square up to the left stay when the opponent has crossed into the far pocket."""

    route = "far-west"

    def __init__(self, lane, velocity):
        self.mark = np.array(lane.start)
        self.previous = None
        self.velocity = velocity.copy()
        self.settled = self.time = 0

    def approach(self, pose, speed):
        here = np.asarray(pose[:2])
        if self.previous is not None:
            self.velocity = 0.61 * self.velocity + 0.39 * (here - self.previous) * 50.0
        self.previous = here
        self.time += 1
        _, y, z, yaw, upright = pose
        ex, ey = self.mark - here
        error = math.remainder(math.pi - yaw, math.tau)
        if (
            abs(ex) < 0.052
            and abs(ey) < 0.064
            and abs(error) < 0.070
            and upright > 0.977
            and z > 0.71
            and speed < 0.185
        ):
            self.settled += 1
            return None if self.settled >= 9 else ((0.0, 0.0, 0.0), 0.76, False)
        self.settled = 0
        vx, vy = self.velocity
        gx = 1.85 * (ex - 0.67 * vx)
        gy = 2.4 * (ey - 0.38 * vy)
        if abs(ex) < 0.31 and abs(ey) < 0.31 and speed < 0.37:
            gx = 3.7 * ex - 0.49 * vx
            gy = 3.1 * ey - 0.36 * vy
            if abs(ex) > 0.041 and abs(gx) < 0.32:
                gx = math.copysign(0.32, ex)
            if abs(ey) > 0.054 and abs(gy) < 0.24:
                gy = math.copysign(0.24, ey)
        co, sn = math.cos(yaw), math.sin(yaw)
        turn = float(np.clip(2.85 * error, -1.77, 1.77))
        ahead = float(np.clip(gx * co + gy * sn, -0.53, 1.72 if abs(error) < 0.43 else 0.53))
        side = float(np.clip(gy * co - gx * sn, -0.49, 0.49))
        if upright < 0.93 or z < 0.67:
            return (0.0, 0.0, 0.0), 0.76, False
        return (ahead, side, turn), 0.76, False
