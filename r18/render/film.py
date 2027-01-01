"""Write an H.264 replay with one frame per physics control tick. Smooth only the camera."""

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import ImageFont

FONT = Path("/usr/share/fonts/truetype/dejavu")


@lru_cache(maxsize=20)
def font(size, mode="-Bold"):
    return ImageFont.truetype(str(FONT / f"DejaVuSans{mode}.ttf"), size)


def encode(path, w, h, fps=50):
    path.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-threads",
        "3",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def smooth(x, r):
    t = np.arange(-3 * r, 3 * r + 1)
    w = np.exp(-0.5 * (t / r) ** 2)
    a = np.pad(x, ((len(t) // 2, len(t) // 2), (0, 0)), mode="edge")
    return np.array([np.convolve(s, w / w.sum(), mode="valid") for s in a.T]).T


def focus_skill(shots, q, data):
    """Move the camera closer during a crossing. Only the camera path is filtered."""
    view = {
        "palm": (173.0, -23.0, 4.55),
        "bench": (164.0, -16.0, 4.2),
        "brace": (99.0, -14.0, 4.5),
        "far": (100.0, -15.0, 4.7),
        "right": (151.0, -24.0, 4.65),
        "left": (142.0, -24.0, 4.65),
    }
    offset = 0 if data["role"] == "chaser" else 36
    own = smooth(q[:, offset : offset + 3], 12)
    own[:, 2] = 0.76 + 0.56 * (own[:, 2] - 0.76)
    ticks = np.arange(len(q))
    for entry in data["attempts"]:
        name = entry["lane"].split("-")[0]
        if name not in view or entry["arrival"] is None:
            continue
        az, el, d = view[name]
        approach = (ticks - entry["start"] + 5) / 37.0
        leave = (entry["arrival"] + 8 - ticks) / 33.0
        u = np.clip(np.minimum(approach, leave), 0.0, 1.0)
        w = (u * u * (3 - 2 * u))[:, None]
        target = np.column_stack((own, np.tile([d, az, el], (len(q), 1))))
        shots = shots + w * (target - shots)
    return shots
