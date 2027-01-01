"""Render recorded joint positions with the matching 29 DOF G1 visual meshes."""

import os
from pathlib import Path

import mujoco
import numpy as np

BASE = Path(os.environ["WCT_ROOT"])
if not os.environ.get("G1_XML"):
    raise SystemExit("Set G1_XML to the 29 DOF Unitree G1 visual XML from mjlab.")
MESH = Path(os.environ["G1_XML"]).expanduser().resolve()
BLUE = (0.10, 0.56, 0.90)
RED = (0.98, 0.27, 0.09)


def model(n, arena=None):
    terrain = Path(arena or BASE / "arena/wct_quad_v4.xml")
    stage = mujoco.MjSpec.from_file(str(terrain))
    agents = []
    for i in range(n):
        agent = mujoco.MjSpec.from_file(str(MESH))
        agents.append(agent)
        stage.attach(agent, prefix=f"p{i}/", frame=stage.worldbody.add_frame())
    m = stage.compile()
    assert m.nq == 36 * n
    m.vis.quality.shadowsize = 4096
    m.vis.quality.offsamples = 4
    m.vis.global_.fovy = 37
    m.vis.map.znear = 0.002
    m.vis.headlight.ambient[:] = 0.36, 0.38, 0.42
    m.vis.headlight.diffuse[:] = 0.31, 0.32, 0.33
    m.vis.headlight.specular[:] = 0.15
    if m.nlight:
        m.light_castshadow[0] = True
        m.light_pos[0] = (1.0, -2.0, 11.0)
        m.light_dir[0] = (-0.12, 0.2, -0.97)
        m.light_diffuse[0] = (0.46, 0.44, 0.40)
        m.light_cutoff[0] = 55
    for g in range(m.ngeom):
        name = m.body(m.geom_bodyid[g]).name
        if not name.startswith(("p0/", "p1/")):
            continue
        if m.geom_group[g] != 2:
            m.geom_group[g] = 5
            continue
        color = BLUE if n == 1 or name.startswith("p1/") else RED
        mat = m.mat(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else ""
        mesh = m.mesh(m.geom_dataid[g]).name
        if mat.endswith("black") or any(
            t in mesh
            for t in ("head_link", "logo_link", "ankle_roll", "hip_roll", "wrist_yaw", "pelvis_contour")
        ):
            rgb = (0.085, 0.105, 0.14)
        elif any(
            t in mesh
            for t in ("shoulder_pitch", "torso_link", "knee_link", "hip_pitch", "pelvis", "wrist_roll")
        ):
            rgb = color
        else:
            rgb = (0.82, 0.85, 0.89)
        m.geom_matid[g] = -1
        m.geom_rgba[g] = (*rgb, 1)
    return m


class Camera:
    def __init__(self, m, width=1280, height=720):
        self.m = m
        self.d = mujoco.MjData(m)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.opt.sitegroup[:] = 0
        self.r = mujoco.Renderer(m, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def image(self, q, look, distance, azimuth, elevation):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        cam = self.cam
        cam.lookat[:] = look
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        self.r.update_scene(self.d, camera=cam, scene_option=self.opt)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return self.r.render()

    def close(self):
        self.r.close()
