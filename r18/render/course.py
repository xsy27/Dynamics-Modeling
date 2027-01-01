"""One continuous camera following a full recorded G1 training run at 50 Hz."""

import argparse
import json
from pathlib import Path

import numpy as np
from film import encode, font, smooth
from mesh import Camera, model
from PIL import Image, ImageDraw

DARK = (9, 21, 31, 224)
ICE = (95, 216, 255)
WHITE = (248, 251, 254)
SILVER = (169, 193, 207)
NAMES = [
    "Palm vault",
    "Under the ramp",
    "Step up and down",
    "Crouch run",
    "Diagonal hurdle",
    "Forward flip",
    "High vault",
    "Run-out",
]
STATIONS = ["60 cm table", "Incline", "33 cm deck", "1.05 m gap", "Side brace", "60 cm table", "1.04 m table"]


def label(im, k, q, modes, trial):
    draw = ImageDraw.Draw(im, "RGBA")
    x, y, z = q[k, :3]
    prev = max(0, k - 4)
    nxt = min(len(q) - 1, k + 4)
    speed = np.linalg.norm(q[nxt, :2] - q[prev, :2]) * 50.0 / (nxt - prev)
    seven = "high" in trial
    idx = int(np.searchsorted([1.92, 4.62, 10.76, 16.08, 21.91, 28.92, 37.34], y))
    if not seven and idx == 6:
        idx = 7
    draw.rounded_rectangle((29, 25, 388, 106), 10, fill=DARK)
    draw.rectangle((46, 42, 50, 89), fill=ICE)
    draw.text((66, 39), "RELAY   /   TRAINING COURSE", font=font(14), fill=SILVER)
    draw.text((65, 61), NAMES[idx], font=font(25), fill=WHITE)
    draw.rounded_rectangle((1026, 26, 1250, 82), 10, fill=DARK)
    draw.text((1046, 40), f"{k * 0.02:05.2f} s", font=font(23, "Mono-Bold"), fill=WHITE)
    draw.text((1204, 45), "1x", font=font(16), fill=ICE)
    draw.rounded_rectangle((29, 627, 1250, 696), 10, fill=DARK)
    for j, tag in enumerate(STATIONS[: 7 if seven else 6]):
        left = 48 + (121 if seven else 141) * j
        draw.rounded_rectangle(
            (left, 643, left + (108 if seven else 124), 647), 2, fill=ICE if j <= idx else (72, 92, 113)
        )
        draw.text((left, 659), tag, font=font(15), fill=WHITE if j == idx else SILVER)
    draw.line((902, 639, 902, 684), fill=(82, 101, 123), width=2)
    draw.text((927, 653), f"{speed:.2f} m/s", font=font(20, "Mono-Bold"), fill=WHITE)
    draw.text((1087, 653), f"Hip {z:.2f} m", font=font(19, "Mono-Bold"), fill=ICE)
    return im


def run(a):
    trace = np.load(a.path)
    q = trace["qpos"]
    trial = next(
        row for row in json.load(open(a.path.parent / "results.json")) if row["seed"] == int(a.path.stem)
    )
    if not trial["clean"]:
        raise ValueError("The course camera requires a completed seven-stage run")
    m = model(1, a.path.parent / "track.xml")
    m.light_cutoff[0] = 37.0
    m.light_diffuse[1:] = 0.12
    m.light_specular[1:] = 0.04
    m.light_diffuse[0] = (0.46, 0.45, 0.44)
    m.vis.headlight.ambient[:] = 0.44, 0.46, 0.49
    m.vis.headlight.diffuse[:] = 0.27, 0.29, 0.31
    for mat, rgba in [
        ("wood", (0.16, 0.23, 0.30)),
        ("steel", (0.19, 0.28, 0.34)),
        ("beam", (0.10, 0.18, 0.25)),
        ("line", (0.12, 0.19, 0.27)),
    ]:
        m.mat(mat).rgba[:3] = rgba
    look = smooth(q[:, :3], 13)
    y = np.interp(
        look[:, 1],
        [-3, 8.83, 14.62, 20.35, 26.53, 29.71, 35.96, 40.0],
        [-3, 8.83, 13.84, 18.75, 24.46, 27.65, 34.0, 38.0],
    )

    def key(points):
        return smooth(np.interp(y, *zip(*points))[:, None], 9)[:, 0]

    look[:, 1] += key(
        [
            (-3, 0.58),
            (1, 0.29),
            (3, 0.24),
            (7, 0.61),
            (9, 0.38),
            (12, 0.31),
            (15, 0.54),
            (19, 0.37),
            (22, 0.46),
            (24, 0.32),
            (28, 0.18),
            (30, 0.63),
            (34, 0.24),
            (38, 0.15),
        ]
    )
    look[:, 2] = 0.77 + 0.60 * (look[:, 2] - 0.76) + 0.06 * np.exp(-(((y - 24.4) / 0.7) ** 2))
    look[:, 2] += 0.18 * np.exp(-(((y - 34.0) / 1.2) ** 2))
    az = key(
        [
            (-3, 213.0),
            (0.2, 180.0),
            (2.0, 167.0),
            (4.0, 179.0),
            (6.0, 202.0),
            (9.0, 189.0),
            (11.0, 169.0),
            (13.0, 151.0),
            (16.0, 166.0),
            (18.0, 193.0),
            (20.0, 202.0),
            (23.0, 183.0),
            (25.0, 169.0),
            (28.0, 143.0),
            (30, 136.0),
            (34.0, 171.0),
            (38, 206.0),
        ]
    )
    el = key(
        [
            (-3, -18.0),
            (1.0, -8.0),
            (3.0, -7.0),
            (7.0, -23.0),
            (9.0, -13.0),
            (13.0, -4.0),
            (16.0, -20.0),
            (19.0, -16.0),
            (22.0, -12.0),
            (24.0, -7.0),
            (28.0, -19.0),
            (31.0, -13.0),
            (34.0, -9.0),
            (38.0, -14.0),
        ]
    )
    dist = key(
        [
            (-3, 4.85),
            (0.9, 3.68),
            (3.6, 3.92),
            (6.0, 5.3),
            (9.0, 4.47),
            (11.4, 5.0),
            (14.0, 3.94),
            (16.0, 4.78),
            (19.0, 4.02),
            (21.0, 4.92),
            (24.0, 4.09),
            (27.0, 4.25),
            (28.0, 4.0),
            (31.0, 4.85),
            (34.0, 3.94),
            (38.0, 4.6),
        ]
    )
    modes = trace["mode"]
    enc = None
    if a.sheet:
        cam = Camera(m, 640, 360)
        montage = Image.new("RGB", (1280, 1080))
        frames = [
            int(np.argmin(abs(y - mark)))
            for mark in (
                -2.5,
                -0.4,
                0.47,
                1.0,
                1.5,
                2.4,
                3.35,
                4.2,
                6.0,
                7.96,
                8.86,
                10.1,
                11.8,
                13.2,
                14.0,
                14.85,
                16.25,
                17.75,
                18.78,
                20.2,
                23.1,
                24.35,
                24.75,
                34.0 if "high" in trial else 27.5,
            )
        ]
    else:
        cam = Camera(m)
        frames = range(len(q))
        enc = encode(a.out, 1280, 720)
    try:
        for j, k in enumerate(frames):
            m.light_pos[0] = (1.60, look[k, 1] - 2.0, 11.0)
            f = Image.fromarray(cam.image(q[k], look[k], dist[k], az[k], el[k]))
            if a.sheet:
                montage.paste(f.resize((320, 180)), (j % 4 * 320, j // 4 * 180))
            else:
                im = label(f, k, q, modes, trial)
                if k == int(np.argmin(abs(q[:, 1] - 26.45))):
                    im.save(a.out.with_suffix(".jpg"), quality=94)
                enc.stdin.write(im.tobytes())
        if a.sheet:
            montage.save(a.out, quality=94)
    finally:
        cam.close()
        if enc:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sheet", action="store_true")
    run(p.parse_args())
