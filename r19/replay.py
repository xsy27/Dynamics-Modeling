"""Render four of the five demo games from recorded poses. Only the camera is smoothed."""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r18/render"))
from film import encode, font
from pair import ACCENT, BLUE, DARK, RED, SILVER, WHITE, Camera, Take, model

CHASE = [
    (850, "Watch orange. The two chasers take the same shortcut against different evaders."),
    (1000, "Duck under the bench. Both chasers can still turn away after the exit."),
    (1190, "Check where blue is going, then line up the next crossing."),
    (1345, "Cross the diagonal brace to intercept the return."),
    (1436, "Left catches with 1.28 s left. The game on the right continues."),
    (1491, "Right catches with 0.19 s left."),
]
ESCAPE = [
    (0, "Same start and chaser. On the right, blue starts with an experimental inside cut."),
    (46, "Orange stays on the floor on the left and vaults the table on the right."),
    (152, "On the right, the chaser's left shin briefly touches the floor. Play continues."),
    (270, "Blue watches where orange lands and picks the next opening."),
    (703, "Left goes under the bench. Right heads for the western passage."),
    (921, "On the right, blue comes out of the first passage and turns."),
    (1091, "Orange follows. Blue lines up the second passage."),
    (1192, "Blue doubles back through the other opening."),
    (1227, "Left is tagged at 24.53 s. Right is still moving."),
    (1390, "Blue stays free. With the first chase held to the floor, the cut lost at 24.87 s."),
]


def panel(im, take, x, tick, name):
    d = ImageDraw.Draw(im)
    k = min(tick, take.last)
    clock = take.end if tick >= take.last else tick / 50
    state = "Chase" if take.role == "chaser" else "Escape"
    for t in take.data["attempts"]:
        if t["start"] <= k <= (t["arrival"] or take.last):
            state = {
                "brace": "Cross the brace",
                "left": "First passage",
                "right": "Second passage",
                "bench": "Under the bench",
            }.get(t["lane"].split("-")[0], "Crossing")
    if tick >= take.last:
        state = {"tag": "Tag", "evaded": "Escape"}.get(
            take.data["outcome"], take.data["outcome"]
        ) + "  /  final frame"
    d.rectangle([x + 23, 16, x + 27, 64], fill=take.color)
    d.text((x + 44, 25), name, font=font(17), anchor="lm", fill=SILVER)
    d.text((x + 43, 54), state, font=font(21), anchor="lm", fill=WHITE)
    d.text((x + 613, 40), f"{clock:05.2f} s", font=font(23, "Mono-Bold"), anchor="rm", fill=take.color)


def render(demo, out):
    pairs = [
        (
            850,
            CHASE,
            [
                (demo / "r19/r18/dual_chaser_99860.npz", "R19.11 vs R18    /    99860"),
                (demo / "r19/r19/dual_chaser_92263.npz", "R19.11 vs R19.11    /    92263"),
            ],
        ),
        (
            0,
            ESCAPE,
            [
                (demo / "r19/r19/dual_evader_95032.npz", "Default evader    /    95032"),
                (demo / "lure/r19/dual_evader_95032.npz", "Inside cut    /    95032"),
            ],
        ),
    ]
    cam = Camera(model(2), 640, 574)
    output = encode(out, 1280, 720)
    try:
        for first, notes, games in pairs:
            shots = [Take(path) for path, _ in games]
            last = max(t.last for t in shots)
            for t in range(first, last + 51):
                im = Image.new("RGB", (1280, 720), DARK)
                d = ImageDraw.Draw(im)
                for x, take, (_, name) in zip((0, 640), shots, games, strict=True):
                    im.paste(take.render(cam, t), (x, 81))
                    panel(im, take, x, t, name)
                d.rectangle((638, 9, 641, 656), fill=DARK)
                note = next(text for when, text in reversed(notes) if t >= when)
                d.text((23, 685), "CHASER", fill=RED, font=font(16), anchor="lm")
                d.text((1256, 685), "EVADER", fill=BLUE, font=font(16), anchor="rm")
                d.text((640, 685), note, fill=WHITE, font=font(20), anchor="mm")
                d.rectangle((0, 715, 1279 * min(1, (t - first) / (last - first)), 719), fill=ACCENT)
                output.stdin.write(im.tobytes())
    finally:
        cam.close()
        output.stdin.close()
        if output.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    render(a.demo, a.out)
