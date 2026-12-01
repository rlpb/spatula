# Training pipeline

The code that trains the two models of [SPATULA](../README.md), as submitted
with the [paper](../paper/SPATULA_paper.pdf). Three scripts, run in order:

| Script | Input | Output |
| --- | --- | --- |
| `1_train_segmentation.py` | Frames with YOLO-format polygon labels | `output/segmentation/best.pt` and its test evaluation |
| `2_build_crop_dataset.py` | The videos, `annotations.csv`, the YOLO model | `output/dataset/`: one crop per sampled frame and `sample_index_with_crops.csv` with the targets |
| `3_train_cooking.py` | `output/dataset/` | `output/cooking/`: `best_cnn_tcn.pt`, test metrics and training curves |

The `cooking/` package holds the model (`models.py`), the losses including the
top/angled consistency term (`losses.py`), the datasets and samplers, the
feature cache, the metrics and the training loop.

## Setup

Install PyTorch and torchvision for your machine first, from
[pytorch.org](https://pytorch.org/get-started/locally/) (CPU or your CUDA
version), then:

```bash
pip install -r requirements.txt
```

The scripts run on CPU or GPU without special configuration. Each one prints
its options with `--help`.

## 1. Segmentation

```bash
python 1_train_segmentation.py --data-in seg_data --out output/segmentation
```

`seg_data/` contains `images/` and `labels/` in YOLO segmentation format: one
`.txt` per image with normalised polygons, class 0 = pancake, and an empty file
for frames without a pancake. The split is grouped by source video, inferred
from the file name, and the training set is expanded offline with
Albumentations (three variants per image; `--no-aug` turns it off). The script
fine-tunes YOLO11s-seg and evaluates the best checkpoint on the test split.

In the paper this set has 1,122 frames: 817 with a pancake and 305 of an empty
pan. The labels were produced semi-automatically with GrabCut from a box drawn
by hand, then simplified to polygons.

## 2. Crop dataset

```bash
python 2_build_crop_dataset.py \
    --top-dir ../dataset/top --angled-dir ../dataset/angled \
    --annotations ../dataset/annotations.csv \
    --yolo-model output/segmentation/best.pt
```

The videos are named `top_<id>.mp4` and `angled_<id>.mp4`, and
`annotations.csv` has one row per pancake and view with the four event frames
(see [`../dataset/README.md`](../dataset/README.md)). The script splits the
pancakes 70 / 15 / 15 by pancake, generates the temporal samples (every 2 s,
every 1 s close to the events, twelve frames covering the previous twelve
seconds each), runs the detector every 90 frames and saves a 256 x 256 crop
with a 10% margin for every frame the samples need. `--force` regenerates the
crops.

## 3. Cooking model

```bash
python 3_train_cooking.py --dataset-dir output/dataset --out output/cooking
```

The frozen ResNet-18 features are computed once and cached (`--force-cache`
recomputes them), then the projection, the causal TCN and the five heads are
trained with the weighted multi-task loss and the paired consistency loss. The
checkpoint is selected on validation and evaluated once on the test split.

The checkpoint shipped with Pancake Live (`app/assets/best/best_cnn_tcn.pt`)
has the same architecture: it loads into `cooking.models.CNN_TCN` with no
missing or unexpected weights.

## Tests

```bash
python -m pytest tests
```

The smoke tests build the model without downloading ImageNet weights, run it on
random clips and features, and check the losses, the backward pass, the frozen
backbone and the paired dataset. They need neither the dataset nor a GPU.
