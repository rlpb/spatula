"""
Train the multi-task CNN+TCN cooking-state model.

Takes sample_index_with_crops.csv + crops/ (from 2_build_crop_dataset.py) as
input; the cooking targets are already stored in the sample index. Produces
best_cnn_tcn.pt, the evaluation on the test split and the training curves.

Usage:
    python 3_train_cooking.py --help
    python 3_train_cooking.py --dataset-dir output/dataset --out output/cooking
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from cooking.training import (
    _build_model_and_optim,
    _run_final_eval,
    _run_training,
    _save_artifacts,
    _setup_data_and_loaders,
    seed_all,
)
from utils import pick_device

SCRIPT_DIR = Path(__file__).resolve().parent

CONFIG = {
    "sampling": {"num_frames_per_clip": 12},
    "targets": {"ready_window_sec": 8.0, "time_regression_mode": "log1p_seconds"},
    "training": {
        "input_size": 224, "batch_size": 48, "epochs": 60, "patience": 15,
        "lr": 0.0002, "lr_min_frac": 0.02, "warmup_epochs": 3,
        "weight_decay": 0.0015, "seed": 42,
    },
    "model": {
        "cnn_backbone": "resnet18", "pretrained_backbone": True, "feature_dim": 256,
        "side_classes": 3, "tcn_channels": [256, 256, 256], "tcn_kernel_size": 3,
        "tcn_dropout": 0.35, "feature_dropout": 0.30,
        "use_camera_view_embedding": False, "freeze_backbone_full": True,
    },
    "feature_cache": {"cache_profiles": 4},
    "feature_space_aug": {"noise_std": 0.08, "time_mask_prob": 0.10},
    "quality": {
        "exclude_low_sample_quality": True, "use_sample_weighting": True,
        "quality_weights": {"bad": 0.4, "good": 1.0, "excellent": 1.5},
        "target_balance_weighting": True, "ready_positive_boost": "auto",
        "side_balance_weighting": True, "view_balance_weighting": True,
        "max_target_balance_weight": 6.0,
    },
    "loss_weights": {
        "side": 1.0, "side_class_weights": [1.0, 1.0, 1.2], "side_label_smoothing": 0.05,
        "progress": 1.5, "time_to_flip": 0.7, "time_to_done": 0.3, "ready": 1.5,
        "ready_pos_weight": "auto", "ready_pos_weight_max": 4.0, "consistency": 0.5,
    },
    "consistency": {"enable": True, "progress_weight": 1.0, "ready_weight": 1.0,
                    "side_weight": 1.0, "time_weight": 0.5},
    "evaluation": {"ready_threshold": 0.50, "calibrated_ready_threshold": 0.60},
}

def main():
    parser = argparse.ArgumentParser(description="Train the multi-task CNN+TCN cooking model")
    parser.add_argument("--dataset-dir", default=str(SCRIPT_DIR / "output" / "dataset"),
                        help="Output folder of 2_build_crop_dataset.py (sample_index_with_crops.csv + crops/)")
    parser.add_argument("--out", default=str(SCRIPT_DIR / "output" / "cooking"))
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--epochs", type=int, default=CONFIG["training"]["epochs"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["training"]["batch_size"])
    parser.add_argument("--force-cache", action="store_true", help="Regenerate the feature cache")
    parser.add_argument("--seed", type=int, default=CONFIG["training"]["seed"])
    args = parser.parse_args()

    CONFIG["training"]["epochs"] = int(args.epochs)
    CONFIG["training"]["batch_size"] = int(args.batch_size)
    CONFIG["training"]["seed"] = int(args.seed)

    out_dir = Path(args.out)
    seed_all(int(args.seed))
    device = pick_device(args.device)

    dataset_dir = Path(args.dataset_dir)
    (df, _feats, _p2r, _fd, train_loader, val_loader,
     cons_cfg, w_cons, paired, df_train, _df_val) = _setup_data_and_loaders(
        args, out_dir, dataset_dir, CONFIG, device)

    model, opt, sched, crit, use_amp, scaler, amp_ctx = _build_model_and_optim(
        CONFIG, device, df_train)

    run_dir = out_dir / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    best, best_epoch, history, _ = _run_training(
        model, train_loader, val_loader, opt, sched, scaler, crit,
        device, paired, w_cons, cons_cfg, amp_ctx, run_dir, CONFIG)

    _save_artifacts(run_dir, out_dir, history, best, best_epoch, CONFIG)
    _run_final_eval(df, out_dir, dataset_dir, device, CONFIG)

if __name__ == "__main__":
    main()
