"""Draw the README header from one real pancake and the real model output.

A row of discs cut from sample pancake 056, one every three seconds of
cooking, is the time axis: it goes from raw batter to a golden pancake.
Under it, the readiness the model computes from the top camera and,
separately, from the angled camera. FLIP and DONE are the instants Pancake
Live raised them; the cook's own actions come from the annotations.

Outputs ``docs/hero-light.png``, ``docs/hero-dark.png`` (the README picks the
one matching GitHub's theme) and ``docs/social-preview.png``.

    python tools/replay_video.py dataset/samples/top/top_056.mp4    build/replay_top_056.csv
    python tools/replay_video.py dataset/samples/angled/angled_056.mp4 build/replay_angled_056.csv
    python tools/make_hero.py build/replay_top_056.csv build/replay_angled_056.csv

Requires opencv-python, numpy and Pillow. The fonts are in tools/fonts/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FONTS = Path(__file__).resolve().parent / "fonts"
PID = "056"

SCALE = 2
W, H = 1600, 640
M = 88  # outer margin

# GitHub's own page colours, so the header has no visible edge.
THEMES = {
    "light": {"bg": (255, 255, 255), "ink": (31, 35, 40), "muted": (110, 119, 129), "rule": (216, 222, 228),
              "curve": (31, 35, 40), "angled": (196, 128, 44), "flip": (26, 127, 55), "done": (207, 74, 28)},
    "dark": {"bg": (13, 17, 23), "ink": (230, 237, 243), "muted": (125, 133, 144), "rule": (48, 54, 61),
             "curve": (230, 237, 243), "angled": (227, 161, 79), "flip": (63, 185, 80), "done": (240, 136, 62)},
}


def s(v: float) -> int:
    return int(round(v * SCALE))


def font(name: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), s(size))


def load_replay(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_events() -> dict[str, float]:
    with open(ROOT / "dataset" / "samples" / "annotations.csv", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["pancake_id"] == PID and r["camera_view"] == "top")
    keys = ("cook_start", "flip_action_start", "flip_action_end", "pickup_action_start")
    return {k: int(row[f"{k}_frame"]) / float(row["fps"]) for k in keys}


def first_prompt(rows: list[dict], side: str) -> float:
    return next(float(r["t"]) for r in rows if r["prompt"] == "1" and r["side"] == side)


def discs(rows: list[dict], times: list[float], size_px: int) -> list[Image.Image]:
    """Cut a disc from inside the pancake box the cropper found at each instant."""
    cap = cv2.VideoCapture(str(ROOT / "dataset" / "samples" / "top" / f"top_{PID}.mp4"))
    out = []
    for t in times:
        row = min(rows, key=lambda r: abs(float(r["t"]) - t))
        x1, y1, x2, y2 = (int(v) for v in row["bbox"].split())
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"no frame at {t} s")
        cx, cy, r = (x1 + x2) / 2, (y1 + y2) / 2, min(x2 - x1, y2 - y1) * 0.40
        crop = frame[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]
        crop = cv2.resize(crop, (size_px, size_px), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        mask = Image.new("L", (size_px * 4, size_px * 4), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, size_px * 4 - 1, size_px * 4 - 1), fill=255)
        img.putalpha(mask.resize((size_px, size_px), Image.LANCZOS))
        out.append(img)
    cap.release()
    return out


def dashed(d: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color, width: float, on: float, off: float):
    """Draw a polyline as dashes of constant length along its arc."""
    pts = np.array(pts, dtype=float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    arc = np.concatenate([[0], np.cumsum(seg)])
    pos, drawing = 0.0, True
    while pos < arc[-1]:
        end = min(pos + (on if drawing else off), arc[-1])
        if drawing:
            xs = np.interp(np.linspace(pos, end, 6), arc, pts[:, 0])
            ys = np.interp(np.linspace(pos, end, 6), arc, pts[:, 1])
            d.line([(s(x), s(y)) for x, y in zip(xs, ys)], fill=color, width=s(width), joint="curve")
        pos, drawing = end, not drawing


def draw(theme: str, top: list[dict], angled: list[dict], ev: dict, disc_imgs: list, times: list) -> Image.Image:
    c = THEMES[theme]
    img = Image.new("RGB", (s(W), s(H)), c["bg"])
    d = ImageDraw.Draw(img)
    t_start, t_end = times[0], ev["pickup_action_start"]
    x0, x1 = M + 17, W - M - 17  # the first and the last disc sit on the margins

    def x_at(t: float) -> float:
        return x0 + (x1 - x0) * (t - t_start) / (t_end - t_start)

    # Header: the name, one line on what it does, and where it comes from.
    d.text((s(M - 4), s(148)), "SPATULA", font=font("InstrumentSerif-Regular", 112), fill=c["ink"], anchor="ls")
    d.text((s(M), s(196)), "One camera on the pan tells you when to flip, and when it is done.",
           font=font("InstrumentSans-Regular", 22), fill=c["muted"], anchor="ls")
    mono = font("IBMPlexMono-Regular", 12.5)
    d.text((s(W - M), s(70)), "AI-LAB  /  SAPIENZA UNIVERSITY OF ROME  /  2026", font=mono, fill=c["muted"], anchor="rs")
    d.text((s(W - M), s(92)), "ONE PANCAKE FROM THE DATASET  /  REAL MODEL OUTPUT", font=mono, fill=c["muted"], anchor="rs")

    # The discs: the time axis, from batter to golden.
    disc_y, disc_d = 318, 34
    for t, im in zip(times, disc_imgs):
        img.paste(im, (s(x_at(t) - disc_d / 2), s(disc_y - disc_d / 2)), im)

    # Readiness band.
    top_y, base_y = 404, 548

    def y_at(v: float) -> float:
        return base_y - (base_y - top_y) * v

    d.line((s(M), s(base_y), s(W - M), s(base_y)), fill=c["rule"], width=s(1))
    yt = y_at(0.8)
    for xx in np.arange(M, W - M, 7):
        d.line((s(xx), s(yt), s(min(xx + 2, W - M)), s(yt)), fill=c["rule"], width=s(1))
    d.text((s(M), s(yt - 7)), "0.80", font=font("IBMPlexMono-Regular", 11), fill=c["muted"], anchor="ls")

    def curve(rows: list[dict], side: str):
        return [(x_at(float(r["t"])), y_at(float(r["readiness"]))) for r in rows
                if r["side"] == side and r["phase"] != "transition" and t_start <= float(r["t"]) <= t_end]

    for side in ("0", "1"):
        dashed(d, curve(angled, side), c["angled"], 1.6, 6, 4)
    for side in ("0", "1"):
        pts = curve(top, side)
        d.line([(s(x), s(y)) for x, y in pts], fill=c["curve"], width=s(2.4), joint="curve")

    # FLIP and DONE: a hairline through the disc of that instant, down to the base.
    for t, color, word in ((first_prompt(top, "0"), c["flip"], "FLIP"), (first_prompt(top, "1"), c["done"], "DONE")):
        x = x_at(t)
        near = min(times, key=lambda v: abs(v - t))
        xn = x_at(near)
        r = disc_d / 2 + 5
        d.ellipse((s(xn - r), s(disc_y - r), s(xn + r), s(disc_y + r)), outline=color, width=s(1.6))
        d.line((s(x), s(disc_y + r + 6), s(x), s(base_y)), fill=color, width=s(1.4))
        d.text((s(x), s(disc_y - r - 14)), f"{word}  {t:.1f} s", font=font("IBMPlexMono-Regular", 13),
               fill=color, anchor="ms")

    # The cook's own actions, as ticks under the base.
    small = font("IBMPlexMono-Regular", 11.5)
    for t, label, anchor in ((ev["flip_action_start"], "cook flips", "ms"),
                             (ev["pickup_action_start"], "cook takes it off", "rs")):
        x = x_at(t)
        d.line((s(x), s(base_y), s(x), s(base_y + 7)), fill=c["muted"], width=s(1))
        tx = W - M if anchor == "rs" else x
        d.text((s(tx), s(base_y + 24)), f"{label} {t:.1f} s", font=small, fill=c["muted"], anchor=anchor)

    # Legend.
    ly = 606
    d.line((s(M), s(ly - 4), s(M + 26), s(ly - 4)), fill=c["curve"], width=s(2.4))
    d.text((s(M + 36), s(ly)), "top camera", font=small, fill=c["muted"], anchor="ls")
    lx = M + 160
    dashed(d, [(lx, ly - 4), (lx + 26, ly - 4)], c["angled"], 1.6, 6, 4)
    d.text((s(lx + 36), s(ly)), "angled camera, run separately", font=small, fill=c["muted"], anchor="ls")
    d.text((s(W - M), s(ly)), "readiness, 0 to 1", font=small, fill=c["muted"], anchor="rs")
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw the README header from the replay CSVs.")
    parser.add_argument("top_csv", type=Path)
    parser.add_argument("angled_csv", type=Path)
    args = parser.parse_args()

    top = load_replay(args.top_csv)
    angled = load_replay(args.angled_csv)
    ev = load_events()
    # One disc about every three seconds while the pancake is in the pan, none during
    # the flip. The step is chosen so that a disc falls exactly on FLIP and on DONE.
    flip_t, done_t = first_prompt(top, "0"), first_prompt(top, "1")
    step = (done_t - flip_t) / round((done_t - flip_t) / 3.0)
    first = flip_t - step * int((flip_t - ev["cook_start"] - 0.5) // step)
    times = [float(t) for t in np.arange(first, ev["pickup_action_start"] - 0.5, step)
             if not (ev["flip_action_start"] - 0.5 <= t <= ev["flip_action_end"] + 0.5)]
    disc_imgs = discs(top, times, s(34))

    for theme in THEMES:
        draw(theme, top, angled, ev, disc_imgs, list(times)).save(DOCS / f"hero-{theme}.png", optimize=True)
        print(f"docs/hero-{theme}.png written")

    hero = Image.open(DOCS / "hero-dark.png").convert("RGB")
    card = Image.new("RGB", (1280, 640), THEMES["dark"]["bg"])
    fitted = hero.resize((1280, round(hero.height * 1280 / hero.width)), Image.LANCZOS)
    card.paste(fitted, (0, (640 - fitted.height) // 2))
    card.save(DOCS / "social-preview.png", optimize=True)
    print("docs/social-preview.png written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
