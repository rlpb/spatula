# The SPATULA dataset

**111 pancakes, each filmed at the same time by a top and an angled camera:
222 synchronised videos with four annotated lifecycle events per pancake.**

This folder holds **three of those pancakes** (022, 040 and 056), in both
views, with their annotations. The full dataset is not in the repository.

> **The full dataset is available on request.** Open a
> [dataset request](https://github.com/spatula-ai/spatula/issues/new?template=dataset_request.yml)
> or write to the e-mail addresses on the first page of the
> [paper](../paper/SPATULA_paper.pdf). Tell us who you are and what you would
> like to use it for. Please cite the paper in any work that uses it.

<img src="../docs/dataset-samples.jpg" alt="The three sample pancakes, top and angled view, at four moments of cooking" width="100%">

## How it was recorded

- One pancake recipe, cooked one pancake at a time, on two different pans.
- Two cameras filmed every pancake at the same time: one from above
  (**top**) and one from the side at an angle (**angled**).
- The raw 1920 x 1080 footage at 30 fps was cut to the cooking session,
  cropped to 1080 x 1080 and synchronised, so frame *n* of `top_<id>.mp4` and
  frame *n* of `angled_<id>.mp4` show the same instant.
- The full set is about 56 GB.

## Annotations

One row per pancake and view in `annotations.csv`. Frame numbers count from 0
at 30 fps and are the same for the two views of a pancake.

| Column | Meaning |
| --- | --- |
| `pancake_id` | Three-digit id, `001` to `111`. |
| `camera_view` | `top` or `angled`. |
| `video_path` | The video, relative to this folder. |
| `fps` | Frame rate, 30. |
| `frame_count` | Number of frames in the video. |
| `cook_start_frame` | The batter is in the pan: side 1 starts. |
| `flip_action_start_frame` | The spatula first disturbs the pancake to flip it. |
| `flip_action_end_frame` | The pancake lies on its second side: side 2 starts. |
| `pickup_action_start_frame` | The pancake starts to be taken off the pan. |
| `cook_to_flip_sec` | Seconds from cook start to flip start. |
| `flip_action_sec` | Duration of the flip, in seconds. |
| `flip_to_pickup_sec` | Seconds from flip end to pickup. |
| `quality` | The annotator's quality label: `excellent`, `good` or `bad`. |

The full dataset also has `usable` (all 111 are), and free-text `notes` for
pancakes with something unusual (batter dropped in the pan, a curled edge, a
pan that moved).

These four events split each video into the three phases the model predicts:
side 1 (pre-flip), the flip (transition) and side 2 (post-flip). Progress,
time to flip, time to done and readiness are all derived from them.

## Splits

The split is by pancake, so no pancake and no frame of it is in two splits.

| Split | Pancakes | Clips |
| --- | ---: | ---: |
| Train | 78 | 11,814 |
| Validation | 17 | 2,760 |
| Test | 16 | 2,604 |

The segmentation model was trained on a separate pool of 1,122 frames: 817
with a pancake, labelled with polygons, and 305 of an empty pan.

## The samples in this folder

```text
samples/
|-- annotations.csv       the six rows of the three sample pancakes
|-- top/
|   |-- top_022.mp4
|   |-- top_040.mp4
|   `-- top_056.mp4
`-- angled/
    |-- angled_022.mp4
    |-- angled_040.mp4
    `-- angled_056.mp4
```

The three pancakes were picked among those labelled `excellent`, with
different lengths (88 s, 96 s, 134 s) and both pans. To keep the repository
light, the samples are re-encoded at 720 x 720 (H.264), with every frame kept
at 30 fps, so the frame numbers in `annotations.csv` apply to them unchanged.
The originals are 1080 x 1080.

You can play them in Pancake Live (menu, **Load offline video**) to see the
model work without a stove.
