"""Draw docs/hero.png: one real pancake, the real model output, both cameras.

The picture is built only from data in this repository:

* the crops come from Pancake Live's YOLO cropper run on
  ``dataset/samples/top/top_056.mp4``;
* the two readiness curves are the output of ``tools/replay_video.py`` on the
  top and on the angled video of the same pancake, run separately;
* the shaded phases and the cook's own actions come from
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

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "app" / "assets" / "fonts"

PAPER = "#FBF7F0"
INK = "#231710"
MUTED = "#8A7663"
RULE = "#E6DCCD"
SIDE = "#F3EADB"
FLIP_BAND = "#E9E1D4"
GREEN = "#1E9E57"
ORANGE = "#E8622A"
AMBER = "#C98A2E"

PID = "056"
CROP_TIMES = [12, 26, 40, 55, 66, 76, 88]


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
    return {k: int(row[f"{k}_frame"]) / fps for k in ("cook_start", "flip_action_start", "flip_action_end", "pickup_action_start")}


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
            yield zip(*pts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw docs/hero.png from the replay CSVs.")
    parser.add_argument("top_csv", type=Path)
    parser.add_argument("angled_csv", type=Path)
    parser.add_argument("--app-dir", type=Path, default=ROOT / "app")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "hero.png")
    args = parser.parse_args()

    for name in ("Regular", "Medium", "SemiBold", "Bold"):
        path = FONTS / f"Poppins-{name}.ttf"
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "Poppins", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})

    top = load_replay(args.top_csv)
    angled = load_replay(args.angled_csv)
    ev = load_events()
    t_end = max(r["t"] for r in top)
    flip_top, done_top = first_prompt(top, 0), first_prompt(top, 1)
    flip_ang, done_ang = first_prompt(angled, 0), first_prompt(angled, 1)

    W, H = 16.0, 8.4
    fig = plt.figure(figsize=(W, H), dpi=110, facecolor=PAPER)

    # Header.
    fig.text(0.045, 0.905, "SPATULA", fontsize=46, fontweight="bold", va="center", color=INK)
    fig.text(0.047, 0.835, "It watches the pan through one camera and tells you when to flip, and when it is done.",
             fontsize=17, va="center", color=MUTED)
    fig.text(0.955, 0.912, f"Pancake {PID}, sample video", fontsize=13, ha="right", va="center",
             fontweight="semibold", color=INK)
    fig.text(0.955, 0.875, "real model output, not an illustration", fontsize=12, ha="right", va="center", color=MUTED)

    # Chart.
    left, right = 0.065, 0.955
    ax = fig.add_axes([left, 0.14, right - left, 0.36], facecolor=PAPER)
    x0, x1 = 0.0, t_end
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, 104)
    ax.axvspan(ev["cook_start"], ev["flip_action_start"], color=SIDE, lw=0, zorder=0)
    ax.axvspan(ev["flip_action_start"], ev["flip_action_end"], color=FLIP_BAND, lw=0, zorder=0)
    ax.axvspan(ev["flip_action_end"], ev["pickup_action_start"], color=SIDE, lw=0, zorder=0)
    for label, a, b in (("side 1", ev["cook_start"], ev["flip_action_start"]),
                        ("side 2", ev["flip_action_end"], ev["pickup_action_start"])):
        ax.text(a + 1.0, 97, label.upper(), fontsize=10.5, fontweight="semibold", color=MUTED, va="top")

    ax.axhline(80, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.text(x0 + 0.6, 81.5, "prompt threshold 80 %", fontsize=10, color=MUTED, va="bottom")

    for xs, ys in segments(angled):
        ax.plot(list(xs), list(ys), color=AMBER, lw=2.2, ls=(0, (4, 2.5)), zorder=3, solid_capstyle="round")
    for xs, ys in segments(top):
        ax.plot(list(xs), list(ys), color=INK, lw=2.8, zorder=4, solid_capstyle="round")

    for t, color, word in ((flip_top, GREEN, "FLIP"), (done_top, ORANGE, "DONE")):
        ax.axvline(t, color=color, lw=2, zorder=2)
        ax.add_patch(FancyBboxPatch((t - 3.4, 106), 6.8, 11, boxstyle="round,pad=0,rounding_size=2.6",
                                    color=color, clip_on=False, zorder=6, mutation_aspect=0.9))
        ax.text(t, 111.5, word, fontsize=12.5, fontweight="bold", color="white", ha="center", va="center",
                zorder=7, clip_on=False)

    # The cook's own actions, from the annotations, under the axis.
    for t, label, ha in ((ev["flip_action_start"], "the cook flips", "center"),
                         (ev["pickup_action_start"], "the cook takes it off", "right")):
        ax.plot([t, t], [-9, -2], color=INK, lw=1.4, clip_on=False)
        ax.text(t + (1.2 if ha == "right" else 0), -12, f"{label}  {t:.1f} s", fontsize=10.5, color=INK,
                ha=ha, va="top", clip_on=False)

    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0", "50", "100 %"], fontsize=10.5)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.tick_params(length=0)
    ax.text(-0.03, 0.5, "readiness", transform=ax.transAxes, rotation=90, ha="center", va="center",
            fontsize=11, color=MUTED)

    # Legend: a sample of each line, then what it is.
    for x, style, color, lw, text in (
        (left, "-", INK, 2.8, f"top camera:  FLIP at {flip_top:.1f} s,  DONE at {done_top:.1f} s"),
        (left + 0.43, (0, (4, 2.5)), AMBER, 2.2,
         f"angled camera, same pancake, run separately:  FLIP at {flip_ang:.1f} s,  DONE at {done_ang:.1f} s"),
    ):
        fig.add_artist(plt.Line2D([x, x + 0.03], [0.045, 0.045], color=color, lw=lw, ls=style,
                                  transform=fig.transFigure))
        fig.text(x + 0.038, 0.045, text, fontsize=11.5, color=INK, va="center")

    # Crops, each above the instant it was taken.
    crops = crops_at(CROP_TIMES, args.app_dir.resolve())
    size = 0.075
    ax_w = right - left
    for t, img in zip(CROP_TIMES, crops):
        cx = left + ax_w * (t - x0) / (x1 - x0)
        sub = fig.add_axes([cx - size / 2, 0.575, size, size * W / H])
        sub.imshow(img)
        sub.set_axis_off()
        fig.text(cx, 0.575 + size * W / H + 0.022, f"{t} s", fontsize=10.5, ha="center", va="center", color=MUTED)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor=PAPER, dpi=110)
    print(f"{args.output.relative_to(ROOT)} written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
