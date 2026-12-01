"""Build the README illustrations from the dataset samples in this repository.

Outputs (written to ``docs/``):

* ``dataset-samples.jpg``: a grid with the three sample pancakes, both camera
  views, at four moments of the annotated cooking lifecycle.
* ``timelapse.gif``: a short, sped-up timelapse of one sample pancake, top and
  angled views side by side.

Everything is derived from ``dataset/samples/`` and its ``annotations.csv``,
so the images can be rebuilt by anyone who clones the repository::

    python tools/make_readme_assets.py

Requires ``opencv-python``, ``numpy`` and ``Pillow``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "dataset" / "samples"
DOCS = ROOT / "docs"
FONTS = ROOT / "app" / "assets" / "fonts"

INK = (43, 27, 14)
MUTED = (122, 98, 74)
CREAM = (251, 247, 240)
AMBER = (232, 137, 43)

STAGES = [
    ("Batter in the pan", lambda a: a["cook_start_frame"] + 90),
    ("Just before the flip", lambda a: a["flip_action_start_frame"] - 30),
    ("Second side", lambda a: a["flip_action_end_frame"] + 90),
    ("Ready to take off", lambda a: a["pickup_action_start_frame"] - 30),
]


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"Poppins-{weight}.ttf"), size)


def load_annotations() -> dict[tuple[str, str], dict[str, int]]:
    out = {}
    with open(SAMPLES / "annotations.csv", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["pancake_id"], row["camera_view"])] = {
                k: int(row[k])
                for k in (
                    "cook_start_frame",
                    "flip_action_start_frame",
                    "flip_action_end_frame",
                    "pickup_action_start_frame",
                    "frame_count",
                )
            }
    return out


def read_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {path.name}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rounded(img: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *img.size), radius, fill=255)
    out = Image.new("RGBA", img.size)
    out.paste(img, (0, 0), mask)
    return out


def make_grid(ann) -> None:
    ids = sorted({pid for pid, _ in ann})
    views = ["top", "angled"]
    cell, gap, left, top_pad = 220, 14, 190, 96
    width = left + len(STAGES) * (cell + gap) + 30
    height = top_pad + len(ids) * len(views) * (cell + gap) + 40
    sheet = Image.new("RGB", (width, height), CREAM)
    draw = ImageDraw.Draw(sheet)

    for c, (label, _) in enumerate(STAGES):
        x = left + c * (cell + gap)
        draw.text((x + cell / 2, 58), label, font=font("SemiBold", 19), fill=INK, anchor="mm")

    y = top_pad
    for pid in ids:
        for view in views:
            a = ann[(pid, view)]
            draw.text((24, y + cell / 2 - 14), f"Pancake {pid}", font=font("Bold", 22), fill=INK, anchor="lm")
            draw.text((24, y + cell / 2 + 16), f"{view} view", font=font("Regular", 18), fill=MUTED, anchor="lm")
            video = SAMPLES / view / f"{view}_{pid}.mp4"
            for c, (_, pick) in enumerate(STAGES):
                frame = read_frame(video, min(pick(a), a["frame_count"] - 1))
                thumb = Image.fromarray(frame).resize((cell, cell), Image.LANCZOS)
                sheet.paste(rounded(thumb, 16), (left + c * (cell + gap), y), rounded(thumb, 16))
            y += cell + gap
        y += 6

    DOCS.mkdir(exist_ok=True)
    sheet.save(DOCS / "dataset-samples.jpg", quality=88, optimize=True, progressive=True)


def make_timelapse(ann, pid: str = "056", speed: int = 20, fps: int = 10, side: int = 260) -> None:
    caps = {v: cv2.VideoCapture(str(SAMPLES / v / f"{v}_{pid}.mp4")) for v in ("top", "angled")}
    total = ann[(pid, "top")]["frame_count"]
    step = max(1, round(30 * speed / fps))
    frames: list[Image.Image] = []
    for index in range(0, total, step):
        tiles = []
        for view in ("top", "angled"):
            cap = caps[view]
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                break
            tiles.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (side, side), interpolation=cv2.INTER_AREA))
        if len(tiles) < 2:
            break
        canvas = Image.new("RGB", (side * 2 + 12, side), CREAM)
        canvas.paste(Image.fromarray(tiles[0]), (0, 0))
        canvas.paste(Image.fromarray(tiles[1]), (side + 12, 0))
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle((10, side - 40, 118, side - 10), 8, fill=(0, 0, 0))
        d.text((64, side - 25), f"{index / 30:5.1f} s", font=font("SemiBold", 17), fill=(255, 255, 255), anchor="mm")
        frames.append(canvas)
    for cap in caps.values():
        cap.release()
    palette_src = frames[len(frames) // 2].quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=palette_src, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(
        DOCS / "timelapse.gif",
        save_all=True,
        append_images=gif[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )


def main() -> None:
    ann = load_annotations()
    make_grid(ann)
    make_timelapse(ann)
    for name in ("dataset-samples.jpg", "timelapse.gif"):
        path = DOCS / name
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
