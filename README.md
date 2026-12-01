<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.png">
  <img src="docs/hero-light.png" alt="SPATULA: the readiness the model computes for one real pancake, from batter to done, with the FLIP and DONE prompts, for the top and the angled camera" width="100%">
</picture>

[![CI](https://github.com/spatula-ai/spatula/actions/workflows/ci.yml/badge.svg)](https://github.com/spatula-ai/spatula/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-black.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-PDF-B31B1B.svg)](paper/SPATULA_paper.pdf)
[![Slides](https://img.shields.io/badge/slides-PDF-E8622A.svg)](presentation/SPATULA_presentation.pdf)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](app/requirements.txt)
[![Pancake Live: Windows](https://img.shields.io/badge/Pancake%20Live-Windows-lightgrey.svg)](#pancake-live)

**Segmentation-based Pancake Assessment using Temporal Understanding and Lifecycle Analytics**

[Paper](#paper) · [Slides](presentation/SPATULA_presentation.pdf) · [How it works](#how-it-works) · [Results](#results) · [Dataset](#dataset) · [Pancake Live](#pancake-live) · [Italiano](README.it.md)

</div>

---

SPATULA watches a pancake through a single camera and tells you **when to flip
it** and **when it is done**. A fine-tuned YOLO11s-seg finds the pancake in
every frame, a frozen ResNet-18 encodes the last twelve seconds of crops, and a
causal Temporal Convolutional Network turns them into five predictions: the
cooking phase, the progress of the current side, the time left before the flip
and before it is done, and a readiness signal that drives the on-screen prompt.

The model was trained on our own dataset of **111 pancakes, each filmed at the
same time by a top and an angled camera**. A consistency loss asks the two
views of the same instant to agree, so at inference one camera is enough and
its position does not matter. The chart above shows it on sample pancake 056:
the top and the angled video, run through the model separately, raise FLIP at
55.0 s and 56.0 s and DONE at 75.5 s and 76.5 s.

> [!NOTE]
> SPATULA was born in 2026 as a university project for the **AI-LAB** exam
> (Computer Vision, Signal Processing and Natural Language Processing) of the
> Bachelor's Degree in **Applied Computer Science and Artificial
> Intelligence (ACSAI)** at **Sapienza University of Rome**. The
> [paper](paper/SPATULA_paper.pdf) and the
> [presentation](presentation/SPATULA_presentation.pdf) in this repository are
> the ones submitted for the exam, unchanged.

## Paper

<div align="center">
<a href="paper/SPATULA_paper.pdf"><img src="docs/paper-pages.png" alt="The six pages of the SPATULA paper" width="100%"></a>

**[SPATULA: Segmentation-based Pancake Assessment using Temporal Understanding and Lifecycle Analytics](paper/SPATULA_paper.pdf)**
<br>
Federico Carattoli, Alessandro Cattaneo · Sapienza University of Rome · 2026

[**Read the paper (PDF)**](paper/SPATULA_paper.pdf) · [Slides (PDF)](presentation/SPATULA_presentation.pdf) · [Cite](#citing)

</div>

> **Abstract.** We present SPATULA, a real-time computer-vision system that
> watches a pancake cooking on a pan from a single camera and predicts its
> cooking lifecycle: in which phase it is (cooking the first side, being
> flipped, cooking the second side), how far it has progressed, how many
> seconds remain before the optimal flip and pickup, and a binary readiness
> signal that triggers a "flip now" / "done" prompt. The pipeline first
> fine-tunes a YOLO11s-seg segmentation network to localise and crop the
> pancake, then feeds short temporal clips of crops to a CNN+TCN multi-task
> model built on a frozen ImageNet ResNet-18 backbone followed by a causal
> Temporal Convolutional Network. We collected an original dataset of 111
> pancakes recorded simultaneously from a top and an angled view (222
> synchronised videos) and annotated four lifecycle events per pancake. The
> central novelty of our approach is a paired top/angled consistency loss that
> encourages view-consistent predictions: the model is trained with both views
> but performs inference from a single, arbitrary camera. On a pancake-disjoint
> test split, SPATULA reaches 93.0% phase accuracy, 0.161 progress MAE and a
> calibrated readiness F1 of 0.65 across flip and done samples, clearly
> outperforming trivial baselines. The segmentation stage attains 0.947 mask
> mAP@[.5:.95]. A live cooking test produced stable flip and pickup prompts and
> a properly cooked pancake.

<div align="center">
<img src="docs/timelapse.gif" alt="Timelapse of sample pancake 056, top and angled view side by side, from batter to done" width="560">
<br>
<sub>Sample pancake 056, top and angled camera, 20x speed.</sub>
</div>

## What is in this repository

| Folder | What it holds |
| --- | --- |
| [`paper/`](paper/) | The paper, as submitted (6 pages, PDF). |
| [`presentation/`](presentation/) | The exam presentation (22 slides, PDF). |
| [`app/`](app/) | **Pancake Live**, the Windows desktop app that runs the trained models on a webcam or a video, with the weights included. |
| [`training/`](training/) | The training pipeline described in the paper: segmentation, crop dataset, CNN+TCN cooking model. |
| [`dataset/`](dataset/) | Three sample pancakes, both views, with their annotations, and the description of the full dataset. |
| [`tools/`](tools/) | The scripts that produce every picture in this README from the data above. |
| [`docs/`](docs/) | The pictures. |

## How it works

<div align="center">
<img src="docs/pipeline.png" alt="One real instant through the pipeline: camera frame with the YOLO box, the crop, the twelve crops of the last twelve seconds, the five head values, and the app showing FLIP" width="100%">
<br>
<sub>One real instant of sample pancake 056, followed through every stage. Every image and number is the actual data at that stage.</sub>
</div>

1. **Find the pancake.** YOLO11s-seg, fine-tuned on 1,122 frames of our
   kitchen (817 with a pancake, 305 without), locates the pancake. The detector
   runs every 90 frames and the last good box is reused in between, with a
   fallback to the previous box and then to a centre crop.
2. **Crop it.** A 256 x 256 square around the box with a 10% margin. From here
   on the model sees the pancake, not the kitchen.
3. **Look back twelve seconds.** One crop per second, the last twelve, so the
   model reasons only on the past. Each crop gets a gray-world illumination
   correction and ImageNet normalisation.
4. **Five heads, one network.** A frozen ImageNet ResNet-18 encodes each crop
   (512 features, projected to 256). A causal TCN with three residual blocks
   (dilations 1, 2, 4) reads the sequence, and its last step feeds five heads:
   phase (side 1, flip, side 2), progress of the current side, time to flip,
   time to done, and readiness. Only 1.32 M of the 12.49 M parameters are
   trained, which keeps a 78-pancake training set from being memorised.
5. **Prompt.** Readiness has to stay above the threshold (80% by default) for
   a hold time (3 s by default) before Pancake Live shows FLIP or DONE, so a
   single noisy prediction cannot fire it.

During training, every instant is seen twice, once per camera, and a
**consistency loss** penalises the two views for disagreeing on phase,
progress, readiness and times. There is no camera-view input, so the network
cannot learn a shortcut per viewpoint.

<details>
<summary><b>The architecture in detail</b></summary>
<br>
<img src="docs/figures/architecture.png" alt="CNN+TCN architecture: twelve crops, shared frozen ResNet-18, linear projection, causal TCN with three dilated residual blocks, five output heads" width="100%">

The objective is

```
L = L_phase + 1.5 L_progress + 0.7 L_time-to-flip + 0.3 L_time-to-done + 1.5 L_readiness + 0.5 L_consistency
```

with cross-entropy for the phase, masked Smooth-L1 for progress and for the
two times (in log(1 + s) space), and binary cross-entropy for readiness.
During the flip itself progress and the two times are masked. Training uses
AdamW (lr 2e-4, weight decay 1.5e-3), 3 warm-up epochs then cosine decay,
batch 48, mixed precision and gradient clipping; the checkpoint is chosen by a
validation score dominated by readiness and progress (best epoch 12, early
stop at 27). Because the backbone is frozen, its features are computed once
and cached.

<img src="docs/figures/lifecycle.png" alt="The cooking lifecycle: side 1, flip, side 2, delimited by four annotated events, with denser sampling near the flip and the pickup" width="100%">
</details>

## Results

On a **pancake-disjoint test split** (16 pancakes, 2,604 clips never seen in
training), compared with trivial baselines:

| Metric | Baseline | SPATULA |
| --- | ---: | ---: |
| Phase accuracy (higher is better) | 0.492 | **0.930** |
| Progress MAE (lower is better) | 0.269 | **0.161** |
| Time-to-event MAE, seconds (lower is better) | 21.85 | **17.87** |
| Readiness F1 (higher is better) | 0.324 | **0.490** |
| Readiness F1, calibrated threshold 0.60 | 0.324 | **0.650** |

The segmentation stage reaches 0.976 precision, 1.000 recall, 0.993 mask
mAP@0.5 and **0.947 mask mAP@[.5:.95]**.

<table>
<tr>
<td width="33%"><img src="docs/figures/phase-confusion.png" alt="Phase confusion matrix on the test split"></td>
<td width="33%"><img src="docs/figures/progress-scatter.png" alt="Predicted versus true progress on the test split"></td>
<td width="33%"><img src="docs/figures/readiness-histogram.png" alt="Readiness probability for ready and not-ready test samples"></td>
</tr>
<tr>
<td><sub>The only notable phase error is the first instants of the flip read as side 1.</sub></td>
<td><sub>Predicted progress follows the diagonal, with a mild pull towards the extremes.</sub></td>
<td><sub>Readiness is bimodal, so a calibrated threshold of 0.60 sits in the gap.</sub></td>
</tr>
</table>

**What to take from these numbers.** Phase and progress are reliable. Exact
timing is the hard part: cooking time varies a lot between pancakes, and after
the flip the side that is cooking faces down, out of sight. Read the times as
an approximate countdown, not a clock. The test split has 16 pancakes, so the
figures above carry real variance. In a live session a pancake cooked by
following only SPATULA's prompts came out properly cooked
([paper](paper/SPATULA_paper.pdf), section 5).

The model learned from one recipe in one kitchen with two pans. Expect it to
need new data for a very different stove, pan, batter or lighting.

<details>
<summary><b>Training curves and segmentation</b></summary>
<br>
<img src="docs/figures/training-curves.png" alt="Training and validation curves of the cooking model" width="100%">
<img src="docs/figures/segmentation-map.png" alt="YOLO11s-seg validation mAP during training" width="60%">
<img src="docs/figures/crop-strip.png" alt="YOLO crops of pancake 56 along the cooking lifecycle" width="100%">
</details>

## Dataset

We recorded **111 pancakes**, each filmed simultaneously by a **top** and an
**angled** camera: **222 synchronised videos**, 1080 x 1080 at 30 fps, about
56 GB. Each pancake is annotated with four lifecycle events (cook start, flip
start, flip end, pickup) and a quality label, and the split is by pancake
(78 / 17 / 16) so no pancake appears in two splits.

<div align="center">
<img src="docs/dataset-samples.jpg" alt="The three sample pancakes, top and angled view, at four moments of cooking" width="760">
</div>

**Three of those pancakes are in this repository**, in both views, with their
annotations: [`dataset/samples/`](dataset/samples/). They are frame-exact
720 x 720 re-encodings of the originals, so the annotated frame numbers apply
as they are.

> [!IMPORTANT]
> **The full dataset of 111 pancakes is available on request.** Write to us
> through a [dataset request](https://github.com/spatula-ai/spatula/issues/new?template=dataset_request.yml)
> or at the e-mail addresses on the first page of the
> [paper](paper/SPATULA_paper.pdf), telling us who you are and what you would
> like to use it for.

The format, the annotation columns and the recording protocol are described in
[`dataset/README.md`](dataset/README.md).

## Pancake Live

<table>
<tr>
<td width="50%"><img src="docs/screenshot-cooking.png" alt="Pancake Live during side 1, angled camera: readiness 43 percent, box around the pancake"></td>
<td width="50%"><img src="docs/screenshot-flip.png" alt="Pancake Live showing the FLIP alert"></td>
</tr>
<tr>
<td><img src="docs/screenshot-side2.png" alt="Pancake Live during side 2, readiness 24 percent"></td>
<td><img src="docs/screenshot-done.png" alt="Pancake Live showing the DONE alert"></td>
</tr>
</table>
<sub>The app's own window, drawn off screen on frames of sample pancake 056 with the values the model produced at those seconds (<a href="tools/make_screenshots.py"><code>tools/make_screenshots.py</code></a>). Top left is the angled camera.</sub>

Pancake Live is a desktop app for Windows 10 and 11. Point a webcam at the pan
and it shows the current side, a readiness ring, a hold bar, and a full-screen
**FLIP** or **DONE** when it is time. Both trained models are included.

**Run it**

1. Install [Python](https://www.python.org/downloads/) 3.10 to 3.13, ticking
   *Add python.exe to PATH*.
2. Download `Pancake-Live-<version>-windows.zip` from the
   [latest release](https://github.com/spatula-ai/spatula/releases/latest) and unzip
   it (or clone the repository and open the `app` folder). The zip also holds
   the three sample videos, in `samples\`.
3. Double-click `setup.bat` once. It creates a private environment in
   `app\.venv` and installs PyTorch, Ultralytics, OpenCV and PySide6, about
   3 GB.
4. Double-click `run_pancake_live.bat`, frame the pan and tap the screen.

An NVIDIA GPU is used when present (any card from the GTX 10 series to the
RTX 50 series); otherwise the app runs on the CPU. No stove at hand? Open the
menu, choose **Load offline video** and pick one of the sample videos
(`samples\` in the zip, `dataset\samples\` in the repository): it plays at
real speed, as if it were live.

More in [`app/README.md`](app/README.md): controls, settings, recordings and
how the decision works.

## Training

The pipeline in [`training/`](training/) is the one described in the paper,
in three scripts:

```bash
pip install -r training/requirements.txt   # install torch/torchvision for your CPU or GPU first
python training/1_train_segmentation.py --data-in seg_data      # YOLO11s-seg on YOLO-format polygons
python training/2_build_crop_dataset.py                          # crops + temporal samples from the videos
python training/3_train_cooking.py                               # CNN+TCN with the consistency loss
```

Training needs the full dataset. The weights shipped with Pancake Live load
into this code's model unchanged. Details, inputs and outputs:
[`training/README.md`](training/README.md).

## Rebuilding the pictures

Every picture in this README is generated from the files in this repository:

```bash
python tools/make_readme_assets.py                       # dataset grid and timelapse
python tools/make_paper_preview.py                       # the six paper pages
python tools/replay_video.py dataset/samples/top/top_056.mp4 build/replay_top_056.csv
python tools/replay_video.py dataset/samples/angled/angled_056.mp4 build/replay_angled_056.csv
python tools/make_screenshots.py build/replay_top_056.csv build/replay_angled_056.csv
python tools/make_hero.py build/replay_top_056.csv build/replay_angled_056.csv
python tools/make_pipeline_figure.py build/replay_top_056.csv
```

`replay_video.py` runs Pancake Live's own decision loop on a video, on video
time instead of the wall clock, so the curves and screenshots show what the app
would have shown. The figures in `docs/figures/` are the ones from the paper.

## Citing

If you use SPATULA, its models or its data, please cite the paper. GitHub's
*Cite this repository* button gives the reference from
[`CITATION.cff`](CITATION.cff).

```bibtex
@techreport{carattoli2026spatula,
  title       = {{SPATULA}: Segmentation-based Pancake Assessment using Temporal Understanding and Lifecycle Analytics},
  author      = {Carattoli, Federico and Cattaneo, Alessandro},
  institution = {Sapienza University of Rome, Department of Computer Science},
  year        = {2026},
  note        = {AI-LAB course project, Bachelor's Degree in Applied Computer Science and Artificial Intelligence},
  url         = {https://github.com/spatula-ai/spatula}
}
```

## License

Apache License 2.0, see [`LICENSE`](LICENSE). You can use, change and
redistribute the code, the models and the samples, also commercially, as long
as you keep the copyright notice and the [`NOTICE`](NOTICE) file and say what
you changed. In plain words: **use it freely, and credit SPATULA and its
authors.**

The segmentation weights were fine-tuned with Ultralytics YOLO, which is
licensed under AGPL-3.0; check its terms before using them in a product. The
presentation is built on Sapienza University of Rome's course template, whose
name and logo are not covered by this license. Details in [`NOTICE`](NOTICE).

## Authors

- **Federico Carattoli** ([@rlpb](https://github.com/rlpb))
- **Alessandro Cattaneo** ([@aleCatt](https://github.com/aleCatt))
 
Built with PyTorch, Ultralytics YOLO, OpenCV, Albumentations and PySide6.
Questions and ideas are welcome in the
[issues](https://github.com/spatula-ai/spatula/issues); see
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
