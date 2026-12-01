# Contributing to SPATULA

Thanks for taking a look. SPATULA started as a university project, and issues,
ideas and pull requests are welcome.

## Getting set up

```bash
git clone https://github.com/spatula-ai/spatula
cd spatula
python -m venv .venv
# Windows:  .venv\Scripts\activate
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

`app/requirements.txt` pins the CUDA 12.8 build of PyTorch that the Windows app
installs. For development on a machine without an NVIDIA GPU the CPU wheels
above are enough.

## Running the tests

```bash
# The app tests draw the interface off screen.
QT_QPA_PLATFORM=offscreen python -m pytest app/tests training/tests
```

On Windows PowerShell: `$env:QT_QPA_PLATFORM = "offscreen"` first.

- `app/tests` cover the decision logic (when FLIP and DONE fire), the frame
  sources, the interface recorder, the fonts, and the drawn interface.
- `training/tests` build the cooking model on random tensors and check the
  shapes and the losses, so they need neither the dataset nor a GPU.

## Regenerating the pictures

Every picture in the README is generated from the files in the repository, and
none is a screen capture. The commands are listed in the README, under
*Rebuilding the pictures*:

- `tools/make_readme_assets.py`: the dataset grid and the timelapse, from
  `dataset/samples/`.
- `tools/replay_video.py`: runs Pancake Live's own decision loop on a video and
  writes what the app would have shown, step by step, to a CSV.
- `tools/make_screenshots.py`: the app's real window, drawn off screen with
  `QWidget.grab()` on sample frames and the values from that CSV.
- `tools/make_hero.py`: the header chart, in a light and a dark version, and
  `docs/social-preview.png` from the dark one.
- `tools/make_pipeline_figure.py`: the pipeline figure, from the same data.
- `tools/make_paper_preview.py`: the six pages of the paper, from the PDF.

If you change the interface or the model, regenerate them all and look at every
image before committing it.

## House rules

- **Keep the paper and the presentation as they are.** They are the documents
  submitted for the exam. Corrections go into the README or into a new,
  clearly dated document.
- **No change to the model without numbers.** A pull request that touches the
  model, the losses or the decision logic says what it was evaluated on and
  pastes the result.
- **Everything in the repository is in English**, including comments, log
  messages and interface strings.

## Style

Python is linted with `ruff`:

```bash
ruff check .
```

Comments explain why, not what. Commit messages follow
[Conventional Commits](https://www.conventionalcommits.org/):
`fix(app): keep the hold bar at zero when no pancake is detected`.

## Pull requests

- One topic per pull request.
- Say what you tested, and paste the output.
- Screenshots for anything visual, generated with `tools/make_screenshots.py`.
