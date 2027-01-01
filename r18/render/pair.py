"""Synchronized game recordings from the same initial state with and without technical routes."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from film import encode, font, smooth, focus_skill
from mesh import Camera, model

RED = (255, 128, 82)
BLUE = (85, 201, 255)
SILVER = (169, 194, 212)
WHITE = (246, 250, 255)


DARK = (10, 20, 31)
ACCENT = (134, 235, 195)


class Take:
    def __init__(self, path):
        self.data = json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as z:
            self.q = z["qpos"]
            self.modes = z["mode"]
        self.role = self.data["role"]
        self.color = RED if self.role == "chaser" else BLUE
        if self.data["steps"] + 1 != len(self.q):
            raise ValueError("Truncated game")
        self.last = len(self.q) - 1
        self.end = self.data["seconds"]
        self.finished = None
        self.view = self.camera_path()

    def camera_path(self):
        q = self.q
        delta = q[:, :2] - q[:, 36:38]
        centre = smooth((q[:, :2] + q[:, 36:38]) / 2, 12)
        az, el = 124.0, -51.0
        a = np.deg2rad(az)
        depth, width = np.abs(delta @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])).T
        zoom = np.maximum(1.65 * (2.57 + 0.79 * depth), 1.5 * (2.35 + width)) + 0.37 * depth
        dist = smooth(zoom[:, None], 12)[:, 0]
        col = np.ones(len(q))
        shots = np.column_stack([centre, 0.72 * col, dist, az * col, el * col])
        return focus_skill(shots, q, self.data)

    def render(self, cam, tick):
        k = min(tick, self.last)
        if self.finished is None:
            p = self.view[k]
            image = Image.fromarray(cam.image(self.q[k], p[:3], *p[3:]))
            if k == self.last:
                self.finished = image
        else:
            image = self.finished
        return image

    def caption(self, draw, x, tick):
        k = min(tick, self.last)
        done = k == self.last
        gap = np.linalg.norm(self.q[k, :2] - self.q[k, 36:38])
        remaining = self.end if done else k * 0.02
        state = "Floor route"
        if done:
            state = {"tag": "TAG", "evaded": "ESCAPED"}.get(self.data["outcome"], self.data["outcome"].upper())
        else:
            for attempt in self.data["attempts"]:
                end = attempt["arrival"]
                if attempt["start"] <= k and (end is None or k <= end):
                    state = {"palm": "Vault + duck", "brace": "Diagonal hurdle", "far": "Diagonal hurdle"}.get(
                        attempt["lane"].split("-")[0], "Duck"
                    )
                    break
        draw.rectangle((x + 23, 21, x + 27, 62), fill=ACCENT if x else SILVER)
        title = "R18   /   SKILLS ON" if x else "R18   /   FLOOR ONLY"
        draw.text((x + 43, 15), title, font=font(17), fill=ACCENT if x else SILVER)
        draw.text((x + 42, 39), state, font=font(23), fill=WHITE)
        draw.text(
            (x + 611, 40),
            f"{remaining:05.2f} s",
            anchor="rm",
            font=font(25, "Mono-Bold"),
            fill=self.color if not done else ACCENT,
        )
        draw.text((x + (272 if x else 24), 678), f"Gap {gap:.2f} m", font=font(16, "Mono-Bold"), fill=SILVER)
        if done:
            draw.text((x + 610 if x else 348, 678), "FINAL FRAME", font=font(15), fill=ACCENT, anchor="ra")
        else:
            draw.text((x + 610 if x else 348, 678), "1x", font=font(16), fill=WHITE, anchor="ra")


def render(a):
    shots = [Take(a.flat), Take(a.full)]
    p, q = shots
    if not p.data["flat"] or q.data["flat"]:
        raise ValueError("Use floor-only first and complete controller second")
    if p.data.get("opponent", p.data["experiment"]) != q.data.get("opponent", q.data["experiment"]):
        raise ValueError("Unmatched opponent")
    for key in ("seed", "role", "starts"):
        if p.data[key] != q.data[key]:
            raise ValueError(f"Unmatched {key}")
    if not np.array_equal(p.q[0], q.q[0]):
        raise ValueError("The initial physical state differs")
    m = model(2)
    m.vis.headlight.ambient[:] = 0.33, 0.36, 0.40
    m.vis.headlight.diffuse[:] = 0.25, 0.28, 0.32
    m.light_diffuse[0] = 0.47, 0.45, 0.43
    m.light_diffuse[1:] = 0.14, 0.15, 0.17
    m.light_specular[1:] = 0.03
    for key, val in [("wood", (0.21, 0.24, 0.28)), ("steel", (0.23, 0.28, 0.31)), ("beam", (0.11, 0.16, 0.23))]:
        m.mat(key).rgba[:3] = val
    camera = Camera(m, 640, 574)
    desc = f"{p.role.upper()}   /   {a.opponent}   /   {p.data['seed']}"
    stop = max(p.last, q.last)
    if a.stop is not None:
        stop = min(a.stop, stop)
    if not 0 <= a.start <= a.poster <= stop:
        raise ValueError("Select a poster inside the replay interval")
    ticks = range(a.start, stop + (1 if a.stop is not None else 55)) if not a.preview else [a.poster]
    output = encode(a.out, 1280, 720) if not a.preview else None
    try:
        for k in ticks:
            image = Image.new("RGB", (1280, 720), DARK)
            draw = ImageDraw.Draw(image, "RGBA")
            for x, take in zip((0, 640), shots):
                image.paste(take.render(camera, k), (x, 81))
                take.caption(draw, x, k)
            draw.rectangle((638, 10, 641, 656), fill=DARK)
            draw.text((640, 687), desc, anchor="mm", font=font(16), fill=p.color)
            draw.rectangle(
                (0, 715, int(1279 * (min(k, stop) - a.start) / max(1, stop - a.start)), 719), fill=p.color
            )
            if k == a.poster:
                image.save(a.out.with_suffix(".jpg"), quality=95)
            if output:
                output.stdin.write(image.tobytes())
    finally:
        camera.close()
        if output:
            output.stdin.close()
            if output.wait():
                raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flat", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--opponent", default="Map MPC + Platforms")
    parser.add_argument("--poster", type=int, default=126)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--preview", action="store_true")
    render(parser.parse_args())
