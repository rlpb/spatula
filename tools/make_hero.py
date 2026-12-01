"""Draw the README header: one real pancake, the real model output, both cameras.

Outputs ``docs/hero-light.png`` and ``docs/hero-dark.png`` (the README picks
the one matching GitHub's theme) and ``docs/social-preview.png``.

The picture is built only from data in this repository:

* the crops come from Pancake Live's YOLO cropper run on
  ``dataset/samples/top/top_056.mp4``;
* the two readiness curves are the output of ``tools/replay_video.py`` on the
  top and on the angled video of the same pancake, run separately;
* the shaded sides and the cook's own actions come from
  ``dataset/samples/annotations.csv``.

    python tools/replay_video.py dataset/samples/top/top_056.mp4    build/replay_top_056.csv
    python tools/replay_video.py dataset/samples/angled/angled_056.mp4 build/replay_angled_056.csv
    python tools/make_hero.py build/replay_top_056.csv build/replay_angled_056.csv

Requires the app's dependencies (app/requirements.txt) and matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "app" / "assets" / "fonts"
DOCS = ROOT / "docs"

PID = "056"
CROP_TIMES = [12, 38, 55, 76, 90]
GREEN = "#22B262"
ORANGE = "#F0682C"

# Backgrounds are GitHub's own page colours, so the header has no visible edge.
THEMES = {
    "light": {"bg": "#FFFFFF", "ink": "#1F2328", "muted": "#7D8590", "side": "#FBF3E6",
              "flip": "#F2EADF", "curve": "#2B1B0E", "glow": "#E8A04A", "angled": "#D08A2C",
              "accent": "#C46618"},
    "dark": {"bg": "#0D1117", "ink": "#F0F6FC", "muted": "#8B949E", "side": "#1B1A17",
             "flip": "#24211C", "curve": "#F7E2BF", "glow": "#E8A04A", "angled": "#E0A24A",
             "accent": "#F0923C"},
}


def load_replay(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [
            {"t": float(r["t"]), "side": int(r["side"]), "phase": r["phase"],
             "readiness": float(r["readiness"]), "prompt": int(r["prompt"])}
            for r in csv.DictReader(f)
        ]


def load_events() -> dict[str, float]:
    with open(ROOT / "dataset" / "samples" / "annotations.csv", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["pancake_id"] == PID and r["camera_view"] == "top")
    fps = float(row["fps"])
    keys = ("cook_start", "flip_action_start", "flip_action_end", "pickup_action_start")
    return {k: int(row[f"{k}_frame"]) / fps for k in keys}


def crops_at(times: list[float], app_dir: Path) -> list:
    sys.path.insert(0, str(app_dir))
    sys.path.insert(0, str(app_dir / "engine"))
    import app as live  # noqa: E402

    _cfg, _device, _model, cropper = live.InferenceThread._load(None, logging.getLogger("hero"))
    cap = cv2.VideoCapture(str(ROOT / "dataset" / "samples" / "top" / f"top_{PID}.mp4"))
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"no frame at {t} s")
        crop, _info = cropper.crop_pancake(frame, force_detect=True)
        out.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def first_prompt(rows: list[dict], side: int) -> float:
    return next(r["t"] for r in rows if r["prompt"] and r["side"] == side)


def segments(rows: list[dict]):
    """Split a curve at the side change so the two sides are drawn apart."""
    for side in (0, 1):
        pts = [(r["t"], r["readiness"] * 100) for r in rows if r["side"] == side and r["phase"] != "transition"]
        if pts:
            xs, ys = zip(*pts)
            yield list(xs), list(ys)


def draw(theme: str, top: list[dict], angled: list[dict], ev: dict, crops: list, output: Path) -> None:
    c = THEMES[theme]
    t_end = max(r["t"] for r in top)
    flip_t, done_t = first_prompt(top, 0), first_prompt(top, 1)

    W, H = 16.0, 7.6
    fig = plt.figure(figsize=(W, H), dpi=150, facecolor=c["bg"])
    left, right = 0.06, 0.94

    # Header.
    fig.text(left, 0.89, "AI-LAB PROJECT  ·  SAPIENZA UNIVERSITY OF ROME  ·  2026", fontsize=12,
             fontweight="semibold", color=c["accent"], va="center")
    fig.text(left - 0.004, 0.775, "SPATULA", fontsize=68, fontweight="bold", color=c["ink"], va="center")
    fig.text(left, 0.66, "One camera on the pan. It tells you when to flip, and when the pancake is done.",
             fontsize=17, color=c["muted"], va="center")

    # Chart, with no axes: the curve is the picture.
    ax = fig.add_axes([left, 0.13, right - left, 0.25], facecolor=c["bg"])
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, 104)
    ax.set_axis_off()
    ax.plot([0, t_end], [0, 0], color=c["muted"], lw=0.8, alpha=0.5, zorder=1)
    ax.axhline(80, color=c["muted"], lw=0.9, ls=(0, (1.5, 4)), alpha=0.8, zorder=1)
    ax.text(0.5, 84, "80 % threshold", fontsize=10, color=c["muted"], va="bottom")

    for xs, ys in segments(angled):
        ax.plot(xs, ys, color=c["angled"], lw=1.8, ls=(0, (3, 2.4)), zorder=3, solid_capstyle="round")
    for xs, ys in segments(top):
        ax.plot(xs, ys, color=c["curve"], lw=3.4, zorder=4, solid_capstyle="round", solid_joinstyle="round")

    for t, color, word in ((flip_t, GREEN, "FLIP"), (done_t, ORANGE, "DONE")):
        ax.plot([t, t], [0, 106], color=color, lw=1.6, zorder=5, solid_capstyle="butt")
        ax.add_patch(FancyBboxPatch((t - 3.6, 106), 7.2, 13, boxstyle="round,pad=0,rounding_size=3.4",
                                    color=color, clip_on=False, zorder=6, mutation_aspect=0.9))
        ax.text(t, 112.5, word, fontsize=12.5, fontweight="bold", color="white", ha="center", va="center",
                zorder=7, clip_on=False)

    # The cook's own actions, from the annotations, as ticks under the baseline.
    for t, label in ((ev["flip_action_start"], "cook flips"), (ev["pickup_action_start"], "cook takes it off")):
        ax.plot([t, t], [-7, 0], color=c["muted"], lw=1.2, clip_on=False)
        ax.text(t, -11, label, fontsize=10, color=c["muted"], ha="center", va="top", clip_on=False)

    # Legend, one line.
    y = 0.045
    for x, style, color, lw, text in (
        (left, "-", c["curve"], 3.4, "top camera"),
        (left + 0.13, (0, (3, 2.4)), c["angled"], 1.8, "angled camera, same pancake, run separately"),
    ):
        fig.add_artist(plt.Line2D([x, x + 0.025], [y, y], color=color, lw=lw, ls=style,
                                  transform=fig.transFigure, solid_capstyle="round"))
        fig.text(x + 0.032, y, text, fontsize=11, color=c["muted"], va="center")
    fig.text(right, y, f"Pancake {PID}, real model output", fontsize=11, color=c["muted"], ha="right",
             va="center")

    # Crops, each above the instant it was taken, with rounded corners.
    size = 0.068
    ax_w = right - left
    for t, img in zip(CROP_TIMES, crops):
        cx = left + ax_w * t / t_end
        sub = fig.add_axes([cx - size / 2, 0.425, size, size * W / H])
        shown = sub.imshow(img)
        clip = FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.16",
                              transform=sub.transAxes, facecolor="none", edgecolor="none")
        sub.add_patch(clip)
        shown.set_clip_path(clip)
        sub.set_axis_off()

    fig.savefig(output, facecolor=c["bg"], dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw the README header from the replay CSVs.")
    parser.add_argument("top_csv", type=Path)
    parser.add_argument("angled_csv", type=Path)
    parser.add_argument("--app-dir", type=Path, default=ROOT / "app")
    args = parser.parse_args()

    for name in ("Regular", "SemiBold", "Bold"):
        font_manager.fontManager.addfont(str(FONTS / f"Poppins-{name}.ttf"))
    plt.rcParams["font.family"] = "Poppins"

    top = load_replay(args.top_csv)
    angled = load_replay(args.angled_csv)
    ev = load_events()
    crops = crops_at(CROP_TIMES, args.app_dir.resolve())
    for theme in THEMES:
        draw(theme, top, angled, ev, crops, DOCS / f"hero-{theme}.png")
        print(f"docs/hero-{theme}.png written")

    # The social card: the dark header, fitted to GitHub's 1280 x 640.
    hero = Image.open(DOCS / "hero-dark.png").convert("RGB")
    card = Image.new("RGB", (1280, 640), THEMES["dark"]["bg"])
    fitted = hero.resize((1280, round(hero.height * 1280 / hero.width)), Image.LANCZOS)
    if fitted.height > 640:
        fitted = hero.resize((round(hero.width * 640 / hero.height), 640), Image.LANCZOS)
    card.paste(fitted, ((1280 - fitted.width) // 2, (640 - fitted.height) // 2))
    card.save(DOCS / "social-preview.png", optimize=True)
    print("docs/social-preview.png written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
