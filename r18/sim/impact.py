"""Substep audit of table support and landing. Never called by a policy."""

import math
from copy import copy

import mujoco as mj
import numpy as np


class Passage:
    def __init__(self, world, robot):
        self.world = world
        self.robot = robot
        m = world.model
        self.table = m.geom("tcn_plank").id
        self.ramp = m.geom("mt_lad_board").id
        self.floor = m.geom("floor").id
        self.head = m.geom(robot + "/head_collision").id
        self.hands = [m.geom(robot + "/" + side + "_hand_collision").id for side in ("left", "right")]
        self.feet = [
            m.geom(f"{robot}/{side}_foot{i}_collision").id for side in ("left", "right") for i in range(1, 8)
        ]
        self.own = set(np.flatnonzero(m.geom_group == m.geom_group[self.head]))
        self.furniture = set(np.flatnonzero(m.geom_group == m.geom_group[self.table])) - {self.floor}
        self.touched = set()
        self.head_contacts = set()
        self.support = set()
        self.palm_seconds = np.zeros(2)
        self.palm_impulse = 0.0
        self.palm_peak = 0.0
        self.slip = 0.0
        self.landing = 0.0
        self.landed = self.resumed = None
        self.over = self.under = self.inverted = False
        self.room = self.toe = 1.0
        self.t0 = world.data.time
        self.swing = self.prev = 0.0
        self.support_at = []
        self.peak_at = None
        self.cross_at = None

    def sample(self):
        w = self.world
        d, m = w.data, w.model
        time = d.time - self.t0
        x, y, z, _, up = w.pose(self.robot)
        self.inverted |= bool(up < -0.5)
        at = w.pilots[self.robot].at.root_qpos
        h, a, b, c = d.qpos[at + 3 : at + 7]
        angle = math.atan2(2.0 * (b * c - h * a), 1.0 - 2.0 * (a * a + b * b))
        self.swing += math.remainder(angle - self.prev, math.tau)
        self.prev = angle
        cx, cy, cz = d.geom_xpos[self.table]
        dx, dy, dz = m.geom_size[self.table]
        if abs(x - cx) <= dx and abs(y - cy) <= dy and z > cz + dz:
            self.over = True
            if self.cross_at is None:
                self.cross_at = time
        if cy - 1.30 < y < cy + 1.75:
            feet = d.geom_xpos[self.feet]
            mask = (np.abs(feet[:, 0] - cx) <= dx) & (np.abs(feet[:, 1] - cy) <= dy)
            if mask.any():
                toe = feet[:, 2] - m.geom_size[self.feet, 0] - cz - dz
                self.toe = min(self.toe, float(toe[mask].min()))
        hx, hy, hz = d.geom_xpos[self.head]
        if 2.45 <= hy <= 4.35:
            dist = mj.mj_geomDistance(m, d, self.head, self.ramp, 1.0, None)
            self.room = min(self.room, dist)
            self.under |= bool(abs(hx - 0.055) <= 0.72 and 3.165 <= hy <= 3.582 and hz < 1.09)
        if (
            self.landed is not None
            and self.resumed is None
            and z >= 0.66
            and up >= 0.90
            and w.speed(self.robot) >= 1.0
        ):
            self.resumed = time
        solved = None
        wrench = np.empty(6)
        floor_force = 0.0
        for i, (u, v) in enumerate(d.contact.geom):
            if u in self.own:
                g, obj = u, v
            elif v in self.own:
                g, obj = v, u
            else:
                continue
            if obj in self.own:
                continue
            if g == self.head and obj in self.furniture | {self.floor}:
                self.head_contacts.add(m.geom(obj).name)
            on_landing = obj == self.floor and g in self.feet and 1.26 < y < 2.89
            if obj in self.furniture:
                self.touched.add(m.geom(obj).name)
            if obj == self.table:
                self.support.add(m.geom(g).name.split("/")[-1])
            if not (on_landing or obj == self.table and g in self.hands):
                continue
            # The callback runs between mj_step1 and mj_step2. Solve the same instant
            # on a copy so a contact force read cannot affect the running simulation.
            if solved is None:
                solved = copy(d)
                mj.mj_forward(m, solved)
            assert np.array_equal(solved.contact[i].geom, [u, v])
            contact = solved.contact[i]
            if contact.efc_address < 0:
                continue
            mj.mj_contactForce(m, solved, i, wrench)
            force = float(wrench[0])
            if on_landing:
                floor_force += force
                continue
            if force <= 0.5:
                continue
            self.palm_seconds[self.hands.index(g)] += m.opt.timestep
            self.palm_impulse += force * m.opt.timestep
            if force > self.palm_peak:
                self.peak_at = time
                self.palm_peak = force
            self.support_at.append(time)
            jac = np.empty((3, m.nv))
            mj.mj_jac(m, solved, jac, None, contact.pos, m.geom_bodyid[g])
            velocity = jac @ solved.qvel
            tangent = velocity - contact.frame[:3] * (velocity @ contact.frame[:3])
            self.slip += float(np.linalg.norm(tangent)) * m.opt.timestep
        self.landing = max(self.landing, floor_force)
        if self.landed is None and floor_force > 5.0:
            self.landed = time

    def report(self):
        times = np.round(self.palm_seconds, 5).tolist()
        follows = bool(
            self.support_at
            and self.cross_at is not None
            and self.support_at[0] < self.cross_at + 0.16
            and self.support_at[-1] > self.cross_at - 0.32
        )
        return dict(
            over=self.over,
            under=self.under,
            inverted=self.inverted,
            degrees=round(math.degrees(self.swing), 2),
            contacts=sorted(self.touched),
            head_contacts=sorted(self.head_contacts),
            support=sorted(self.support),
            hand_s=times,
            normal_Ns=round(self.palm_impulse, 4),
            peak_N=round(self.palm_peak, 2),
            slip_m=round(self.slip, 5),
            timed_support=follows,
            toe_m=round(self.toe, 5) if self.toe < 1.0 else None,
            headroom=round(self.room, 5) if self.room < 1.0 else None,
            landing_peak_N=round(self.landing, 1),
            foot_contact_s=None if self.landed is None else round(self.landed, 4),
            return_to_1mps_s=None if self.resumed is None else round(self.resumed - self.landed, 4),
        )
