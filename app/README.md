# Pancake Live

The desktop app of [SPATULA](../README.md). It runs the two trained models on
a webcam, or on a video file played at real speed, and tells you when to flip
the pancake and when it is done.

<img src="../docs/screenshot-flip.png" alt="Pancake Live showing the FLIP alert over the pan" width="100%">

## Requirements

- Windows 10 or 11 and a webcam (or a video to replay).
- Python 3.10 to 3.13 from [python.org](https://www.python.org/downloads/),
  with *Add python.exe to PATH* ticked during installation.
- About 3 GB of disk space for the libraries. An internet connection only the
  first time, for `setup.bat`.
- An NVIDIA GPU is recommended. The included PyTorch build (CUDA 12.8) works on
  any card from the GTX 10 series to the RTX 50 series. Without one the app
  runs on the CPU, more slowly.

## Start

1. Double-click `setup.bat` once. It creates a private environment in `.venv`
   inside this folder and installs PyTorch, Ultralytics, OpenCV and PySide6.
2. Double-click `run_pancake_live.bat`. If the environment is missing it runs
   the setup first.
3. Frame the pan, ideally from above, and tap the screen (or press Space) to
   start a session.

The folder is self-contained: code, models, fonts and icons are all here, and
nothing is read from the rest of the system. To use it on another PC, copy the
folder and run `setup.bat` there.

## What you see

| Element | Meaning |
| --- | --- |
| Chip at the top | The side being cooked: **SIDE 1 - TO FLIP**, **FLIPPING...**, **SIDE 2 - TO TAKE OFF**. |
| Ring | Readiness of the current side, in percent. The small tick on the ring is the threshold. |
| **HOLD** bar | Fills while readiness stays above the threshold, and empties as soon as it drops below. |
| Box | Where the segmentation model found the pancake. |
| **FLIP** / **DONE** | Full-screen alert, raised when the hold bar is full. |

## Controls

| Action | Mouse or touch | Keyboard |
| --- | --- | --- |
| Start a session | Tap the screen | Space |
| Tell the app you flipped, if it did not notice | **I FLIPPED IT** | F |
| End the session and start again from side 1 | **RESTART** | R |
| Full screen on and off | Button at the top right | F11, Esc to leave |
| Settings | Menu button at the top left | |
| Quit | Close the window | Ctrl+Q |

The settings panel has:

- **FLIP threshold** and **DONE threshold**, from 30% to 100% (default 80%):
  how ready the pancake must look before the alert can fire.
- **FLIP hold time** and **DONE hold time**, from 0.1 s to 6 s (default 3 s):
  how long readiness must stay above the threshold.
- **Camera**: which webcam to use.
- **Load offline video** / **Back to webcam**: replay a video file instead of
  the webcam. Try it with the sample pancakes: they are in `samples/` in the
  release download, and in [`../dataset/samples/`](../dataset/samples/) in the repository.

## How the decision is made

Every second the app crops the pancake with YOLO11s-seg and adds the crop's
features to a twelve-second history. Twice a second the CNN+TCN model reads
that history and predicts the phase, the progress, the two remaining times and
the readiness. A small state machine smooths these predictions and keeps track
of the side:

- Each session starts on side 1. On side 1 the ring shows the predicted
  progress.
- The switch to side 2 is accepted only after the FLIP alert, and needs both
  the flip motion and a visual confirmation of the new side. **I FLIPPED IT**
  forces it.
- On side 2 the model stays the main signal. If its prediction stays
  inconsistent, a time-based estimate from the length of side 1 is blended in
  gradually as a fallback.
- When no pancake is detected, the hold bar does not advance.

## Recordings

Each session records the whole window (video, ring, menus and alerts) to
`outputs/recordings/`, as MP4, or AVI if the MP4 codec is not available. The
recording stops on **RESTART**, when the app is closed, or when an offline
video ends. Nothing leaves your computer; delete the folder whenever you like.

## Files

```text
app/
|-- app.py                  the window, the camera and inference threads, the drawing
|-- frame_source.py         webcam and video sources
|-- interface_recorder.py   session recording
|-- font_loader.py          loads the bundled Poppins fonts
|-- engine/                 cropper, CNN+TCN model, state machine, decision logic
|-- assets/
|   |-- best/               cooking model (best_cnn_tcn.pt) and its calibration
|   |-- seg/                segmentation model (best.pt)
|   |-- fonts/              Poppins, SIL Open Font License
|   |-- icons/
|   `-- config.yaml
|-- tests/                  pytest suite and the off-screen rendering helper
|-- setup.bat
`-- run_pancake_live.bat
```

## Tests

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests
```

The tests need no camera and no GPU: the video tests write a short synthetic
clip, and the interface is drawn off screen.
