# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-01

First public release of the AI-LAB project (Sapienza University of Rome, 2026).

### Added

- The paper and the presentation as submitted for the AI-LAB exam.
- The training pipeline described in the paper: YOLO11s-seg fine-tuning,
  crop dataset construction, and the CNN+TCN multi-task cooking model with the
  top/angled consistency loss.
- Pancake Live, a Windows desktop app that runs the trained models on a webcam
  or an offline video and tells you when to flip and when the pancake is done,
  with an English interface.
- The trained weights of the segmentation model and of the cooking model.
- Three sample pancakes from the dataset, each in the top and the angled view,
  with their lifecycle annotations.

### Fixed

- On a PC without an NVIDIA GPU, Pancake Live stopped while loading the models,
  because the segmentation crop always asked for GPU 0. The crop now runs on
  the same device as the cooking model, CUDA when present and the CPU
  otherwise.

[1.0.0]: https://github.com/rlpb/spatula/releases/tag/v1.0.0
