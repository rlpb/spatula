"""Draw docs/pipeline.png: one real instant, followed through every stage.

Every panel is the actual data at that stage for pancake 056 (top view) at the
moment Pancake Live raised FLIP: the camera frame with the box YOLO found, the
crop, the twelve crops of the last twelve seconds that form the model's input,
the values of the five heads, and the app window as it was drawn. The numbers
come from ``tools/replay_video.py``; nothing is typed in by hand.

    python tools/replay_video.py dataset/samples/top/top_056.mp4 build/replay_top_056.csv
    python tools/make_screenshots.py build/replay_top_056.csv build/replay_angled_056.csv
    python tools/make_pipeline_figure.py build/replay_top_056.csv

Requires the app's dependencies (app/requirements.txt).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "app" / "assets" / "fonts"
PID = "056"

PAPER = (251, 247, 240)
INK = (35, 23, 16)
MUTED = (138, 118, 99)
RULE = (226, 214, 197)
AMBER = (246, 174, 45)
GREEN = (30, 158, 87)
BAR_BG = (236, 227, 213)

SCALE = 2  # draw at twice the size, for sharp text on high-density screens


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"Poppins-{weight}.ttf"), size * SCALE)


def s(v: float) -> int:
    return int(round(v * SCALE))


def paste_rounded(sheet: Image.Image, img: Image.Image, xy: tuple[int, int], radius: int) -> None:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.size[0] - 1, img.size[1] - 1), s(radius), fill=255)
    sheet.paste(img, xy, mask)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw docs/pipeline.png from a replay CSV.")
    parser.add_argument("top_csv", type=Path)
    parser.add_argument("--app-dir", type=Path, default=ROOT / "app")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "pipeline.png")
    args = parser.parse_args()

    with open(args.top_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if r["prompt"] == "1" and r["side"] == "0")
    t = float(row["t"])
    bbox = [int(v) for v in row["bbox"].split()]

    app_dir = args.app_dir.resolve()
    sys.path.insert(0, str(app_dir))
    sys.path.insert(0, str(app_dir / "engine"))
    import app as live  # noqa: E402

    cfg, _device, _model, cropper = live.InferenceThread._load(None, logging.getLogger("figure"))
    n_frames = int(cfg["sampling"]["num_frames_per_clip"])
    step = float(cfg["sampling"]["history_sec"]) / n_frames

    cap = cv2.VideoCapture(str(ROOT / "dataset" / "samples" / "top" / f"top_{PID}.mp4"))

    def frame_at(sec: float):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * 30)))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"no frame at {sec} s")
        return frame

    def rgb(img) -> Image.Image:
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # The clip: one crop per feature step, ending at the prediction instant.
    clip_times = [int(t) - step * (n_frames - 1 - i) for i in range(n_frames)]
    clip = [rgb(cropper.crop_pancake(frame_at(c), force_detect=True)[0]) for c in clip_times]
    frame = rgb(frame_at(t))
    crop = clip[-1]
    cap.release()

    probs = [float(v) for v in row["phase_probs"].split()]
    heads = [
        ("phase: side 1", probs[0], f"{probs[0] * 100:.0f} %"),
        ("progress", float(row["progress"]), f"{float(row['progress']) * 100:.0f} %"),
        ("readiness", float(row["ready_prob"]), f"{float(row['ready_prob']) * 100:.0f} %"),
        ("time to flip", None, f"{float(row['time_to_flip']):.0f} s"),
        ("time to done", None, f"{float(row['time_to_done']):.0f} s"),
    ]
    shot = Image.open(ROOT / "docs" / "screenshot-flip.png").convert("RGB")

    # Column widths, left to right; the arrows sit in the gutters between them.
    margin, gutter, row_h, top = 44, 64, 300, 128
    cols_n, cgap = 4, 8
    cell = (row_h - 2 * cgap) / 3
    widths = [row_h, 230, cols_n * cell + (cols_n - 1) * cgap, 250, 340]
    xs = [margin]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gutter)
    W = xs[-1] + widths[-1] + margin
    H = top + row_h + 150
    sheet = Image.new("RGB", (s(W), s(H)), PAPER)
    d = ImageDraw.Draw(sheet)
    note_font = font("Regular", 14)

    def wrap(text: str, width: float) -> list[str]:
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if d.textlength(trial, font=note_font) <= s(width):
                line = trial
            else:
                lines.append(line)
                line = word
        return lines + [line]

    def header(i: int, title: str, note: str) -> None:
        x = xs[i]
        d.ellipse((s(x), s(52), s(x + 30), s(82)), fill=INK)
        d.text((s(x + 15), s(67)), str(i + 1), font=font("Bold", 15), fill=PAPER, anchor="mm")
        d.text((s(x + 42), s(67)), title, font=font("SemiBold", 19), fill=INK, anchor="lm")
        for k, line in enumerate(wrap(note, widths[i])):
            d.text((s(x), s(top + row_h + 26 + k * 22)), line, font=note_font, fill=MUTED, anchor="la")
        if i < len(widths) - 1:
            y = s(top + row_h / 2)
            x0, x1 = x + widths[i] + 16, xs[i + 1] - 16
            d.line((s(x0), y, s(x1 - 10), y), fill=MUTED, width=s(2.5))
            d.polygon([(s(x1), y), (s(x1 - 12), y - s(7)), (s(x1 - 12), y + s(7))], fill=MUTED)

    # 1. camera frame with the YOLO box.
    img = frame.resize((s(row_h), s(row_h)), Image.LANCZOS)
    k = s(row_h) / frame.width
    ImageDraw.Draw(img).rectangle([v * k for v in bbox], outline=AMBER, width=s(3))
    paste_rounded(sheet, img, (s(xs[0]), s(top)), 14)
    header(0, "Camera frame", f"Any viewpoint. YOLO11s-seg finds the pancake, here at {t:.0f} s.")

    # 2. the crop.
    c = widths[1]
    paste_rounded(sheet, crop.resize((s(c), s(c)), Image.LANCZOS), (s(xs[1]), s(top + (row_h - c) / 2)), 14)
    header(1, "Crop", "256 x 256 around the box, most of the pan gone.")

    # 3. the last twelve seconds.
    for i, im in enumerate(clip):
        cx = xs[2] + (i % cols_n) * (cell + cgap)
        cy = top + (i // cols_n) * (cell + cgap)
        paste_rounded(sheet, im.resize((s(cell), s(cell)), Image.LANCZOS), (s(cx), s(cy)), 8)
    header(2, "Last 12 seconds", "One crop per second. The model never sees the future.")

    # 4. the five heads, with the values the model produced.
    x, cw = xs[3], widths[3]
    d.rounded_rectangle((s(x), s(top), s(x + cw), s(top + row_h)), s(14), fill=(255, 255, 255), outline=RULE,
                        width=s(1.5))
    d.text((s(x + 20), s(top + 26)), "ResNet-18 + causal TCN", font=font("SemiBold", 14), fill=MUTED, anchor="lm")
    y = top + 66
    for name, value, label in heads:
        d.text((s(x + 20), s(y)), name, font=font("Regular", 15), fill=INK, anchor="lm")
        d.text((s(x + cw - 20), s(y)), label, font=font("SemiBold", 15), fill=INK, anchor="rm")
        if value is not None:
            d.rounded_rectangle((s(x + 20), s(y + 14), s(x + cw - 20), s(y + 20)), s(3), fill=BAR_BG)
            d.rounded_rectangle((s(x + 20), s(y + 14), s(x + 20 + (cw - 40) * value), s(y + 20)), s(3),
                                fill=GREEN if name == "readiness" else INK)
        y += 48
    header(3, "Five heads", "Frozen ResNet-18, causal TCN, one multi-task output per step.")

    # 5. the app, as it was drawn at that instant.
    sh_w = widths[4]
    sh_h = sh_w * shot.height / shot.width
    paste_rounded(sheet, shot.resize((s(sh_w), s(sh_h)), Image.LANCZOS), (s(xs[4]), s(top + (row_h - sh_h) / 2)), 12)
    header(4, "Prompt", "Readiness held above 80 % for 3 s, so Pancake Live says FLIP.")

    d.line((s(margin), s(H - 56), s(W - margin), s(H - 56)), fill=RULE, width=s(1))
    d.text((s(margin), s(H - 32)),
           "Training only: the top and the angled camera of the same instant must agree (consistency loss), "
           "so one camera is enough when you cook.",
           font=font("Regular", 15), fill=INK, anchor="lm")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, optimize=True)
    print(f"{args.output.relative_to(ROOT)} written (t = {t:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
