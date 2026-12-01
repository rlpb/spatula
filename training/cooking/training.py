"""
Training loop and related helpers for the CNN+TCN model.

The functions `_setup_data_and_loaders`, `_build_model_and_optim`, `_run_training`,
`_save_artifacts` and `_run_final_eval` are called by the CLI wrapper in
`3_train_cooking.py`. The public helpers (`seed_all`, `auto_ready_pos_weight`,
`build_scheduler`, `load_split`, `save_training_plots`, `evaluate_test`) are
also reused by the tests and by `_run_final_eval`.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from cooking.datasets import (
    FeatureClipDataset,
    RawClipDataset,
    collate_fn,
    collate_paired,
)
from cooking.feature_cache import build_feature_cache, cache_tag
from cooking.losses import MultiTaskLoss
from cooking.metrics import MetricAccumulator, inverse_time, quality_score
from cooking.models import CNN_TCN

# Generic helpers
def seed_all(seed: int) -> None:
    """Seed random, numpy and torch (CUDA too, if available)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_json(data, path: Path) -> None:
    """Write JSON with `default=str` for non-serializable types (Path, numpy, ...)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

# Training helpers
def auto_ready_pos_weight(df: pd.DataFrame, cfg: dict):
    """Compute the BCE pos_weight for `ready_label` if the config says "auto"; otherwise None or a fixed value."""
    raw = cfg["loss_weights"].get("ready_pos_weight", "auto")
    if str(raw).lower() in {"", "none", "false", "0"}:
        return None
    if str(raw).lower() != "auto":
        return float(raw)
    ready = pd.to_numeric(df["ready_label"], errors="coerce").fillna(0.0)
    pos = float((ready > 0.5).sum())
    neg = float((ready <= 0.5).sum())
    if pos < 1:
        return None
    # neg/pos is the natural balancing factor, clamped to a maximum so it cannot blow up
    value = float(np.clip(neg / pos, 1.0, float(cfg["loss_weights"].get("ready_pos_weight_max", 4.0))))
    return value


def build_scheduler(opt, cfg: dict):
    """Linear warmup for the first N epochs, then cosine decay down to lr_min_frac * base_lr."""
    epochs = int(cfg["training"]["epochs"])
    warmup = int(cfg["training"].get("warmup_epochs", 0))
    min_frac = float(cfg["training"].get("lr_min_frac", 0.0))

    def lr_lambda(ep: int) -> float:
        if warmup > 0 and ep < warmup:
            # linear ramp 1/warmup -> 1.0
            return float(ep + 1) / float(warmup)
        # cosine from 1.0 to min_frac over the interval [warmup, epochs)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return min_frac + (1.0 - min_frac) * cosine

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

def load_split(df: pd.DataFrame, split: str, cfg: dict) -> pd.DataFrame:
    """Filter by split, optionally excluding samples flagged as low quality."""
    sub = df[df["split"].astype(str) == split].reset_index(drop=True)
    if cfg.get("quality", {}).get("exclude_low_sample_quality", True) and "sample_quality" in sub.columns:
        sub = sub[sub["sample_quality"].astype(str) != "low"].reset_index(drop=True)
    return sub

# Training curves
def save_training_plots(history, out_path: Path, best_epoch=None) -> None:
    """Save a PNG with loss/consistency/F1/MAE/accuracy/lr panels (no interactive plots)."""
    # Agg backend so that no windows are opened in headless environments
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(history)
    if df.empty or "epoch" not in df.columns:
        return
    panels = [
        ("Loss", "loss", [("train_loss", "train"), ("val_loss", "val")]),
        ("Consistency loss", "loss", [("cons_loss", "consistency")]),
        ("Ready F1", "F1", [("val_ready_f1", "ready_f1")]),
        ("Progress MAE", "MAE", [("val_progress_mae", "progress_mae")]),
        ("Time-to-event MAE", "seconds", [("val_time_to_event_mae_sec", "tte_sec")]),
        ("Side accuracy", "acc", [("val_side_accuracy", "side_acc")]),
        ("Learning rate", "lr", [("lr", "lr")]),
    ]
    # keep only the panels for which data is actually available
    panels = [p for p in panels if any(c in df.columns for c, _ in p[2])]
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.2 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    ep = df["epoch"]
    for ax, (title, ylabel, series) in zip(axes, panels):
        for col, label in series:
            if col in df.columns:
                ax.plot(ep, df[col], marker="o", ms=3, lw=1.5, label=label)
        # vertical green line at the best epoch: shows whether early stopping
        # makes sense relative to the validation plateau
        if best_epoch is not None:
            ax.axvline(best_epoch, color="green", ls="--", lw=1.0, alpha=0.7, label=f"best ep{best_epoch}")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Pancake Cooking - training curves", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

# Final evaluation
def evaluate_test(model, df_test: pd.DataFrame, cfg: dict, dataset_dir: Path,
                  device, out_dir: Path, ckpt_path: Path) -> dict:
    """Evaluate the full model on real crops; write predictions_test.csv and eval_test.json."""
    if df_test.empty:
        return {}
    ds = RawClipDataset(df_test, cfg, dataset_dir)
    loader = DataLoader(ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False, collate_fn=collate_fn)
    time_mode = cfg["targets"].get("time_regression_mode", "log1p_seconds")
    eval_cfg = cfg.get("evaluation", {})
    ready_threshold = float(eval_cfg.get("ready_threshold", 0.50))
    calibrated_threshold = float(eval_cfg.get("calibrated_ready_threshold", 0.60))
    acc = MetricAccumulator(time_mode, ready_thr=ready_threshold)
    acc_calibrated = MetricAccumulator(time_mode, ready_thr=calibrated_threshold)
    model.eval()
    rows = []
    with torch.no_grad():
        for video, targets, metas in loader:
            video = video.to(device)
            targets_dev = {k: v.to(device) for k, v in targets.items()}
            out = model(video, camera_view_id=targets_dev["camera_view_id"])
            acc.update(out, targets_dev)
            acc_calibrated.update(out, targets_dev)
            side_probs = torch.softmax(out["side_logits"], 1).cpu().numpy()
            side_p = side_probs.argmax(1)
            prog_p = out["progress"].cpu().numpy()
            ttf_p = inverse_time(out["time_to_flip"].cpu().numpy(), time_mode)
            ttd_p = inverse_time(out["time_to_done"].cpu().numpy(), time_mode)
            ready_prob = 1.0 / (1.0 + np.exp(-np.clip(out["ready_logit"].cpu().numpy(), -30, 30)))
            for i, meta in enumerate(metas):
                probs = np.pad(side_probs[i], (0, max(0, 3 - len(side_probs[i]))), constant_values=0.0)
                phase = "pre_flip" if side_p[i] == 0 else ("post_flip" if side_p[i] == 1 else "transition")
                tte = float(ttf_p[i]) if side_p[i] == 0 else (float(ttd_p[i]) if side_p[i] == 1 else float("nan"))
                rows.append({**meta, "side_pred": int(side_p[i]), "phase_pred": phase,
                             "progress_pred": float(prog_p[i]), "time_to_event_pred_sec": tte,
                             "ready_prob": float(ready_prob[i]), "pre_prob": float(probs[0]),
                             "post_prob": float(probs[1]), "transition_prob": float(probs[2])})
    metrics = acc.compute()
    calibrated_metrics = acc_calibrated.compute()
    metrics["ready_threshold"] = ready_threshold
    metrics["ready_threshold_calibrated"] = calibrated_threshold
    metrics["ready_f1_calibrated"] = float(calibrated_metrics.get("ready_f1", 0.0))
    pred_path = out_dir / "predictions_test.csv"
    pd.DataFrame(rows).to_csv(pred_path, index=False)
    save_json({"split": "test", "n_samples": len(ds), "checkpoint": str(ckpt_path), "metrics": metrics},
              out_dir / "eval_test.json")
    return metrics

# Data setup (sample index + feature cache + DataLoaders)
def _setup_data_and_loaders(args, out_dir: Path, dataset_dir: Path,
                            cfg: dict, device) -> tuple:
    index_csv = dataset_dir / "sample_index_with_crops.csv"
    if not index_csv.exists():
        sys.exit(2)
    df = pd.read_csv(index_csv, keep_default_na=False)

    feats, path_to_row, feat_dim = build_feature_cache(
        df, dataset_dir, out_dir / "features" / cache_tag(cfg),
        cfg, device, args.force_cache)

    cons_cfg = cfg["consistency"]
    w_cons = float(cfg["loss_weights"].get("consistency", 0.0))
    paired = bool(cons_cfg.get("enable", False)) and w_cons > 0.0
    df_train = load_split(df, "train", cfg)
    df_val = load_split(df, "val", cfg)
    if len(df_train) == 0:
        sys.exit(2)
    train_ds = FeatureClipDataset(df_train, cfg, True, feats, path_to_row, feat_dim, paired=paired)
    val_ds = FeatureClipDataset(df_val, cfg, False, feats, path_to_row, feat_dim) if len(df_val) else None

    bs = int(cfg["training"]["batch_size"])
    sampler = None
    w = train_ds.get_sample_weights()
    if len(w) and w.std() > 1e-6:
        sampler = WeightedRandomSampler(torch.from_numpy(w.astype("float64")), len(w), replacement=True)
    train_collate = collate_paired if paired else collate_fn
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, shuffle=sampler is None,
                              drop_last=True, collate_fn=train_collate)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn) if val_ds else None
    return (df, feats, path_to_row, feat_dim, train_loader, val_loader,
            cons_cfg, w_cons, paired, df_train, df_val)

# Model + optimizer
def _build_model_and_optim(cfg: dict, device, df_train) -> tuple:
    model = CNN_TCN(cfg).to(device)
    opt = torch.optim.AdamW(model.param_groups(float(cfg["training"]["lr"])),
                            lr=float(cfg["training"]["lr"]),
                            weight_decay=float(cfg["training"]["weight_decay"]))
    sched = build_scheduler(opt, cfg)
    crit = MultiTaskLoss(cfg["loss_weights"], auto_ready_pos_weight(df_train, cfg)).to(device)
    use_amp = device != "cpu"
    amp_device_type = "cuda" if use_amp else "cpu"
    scaler = torch.amp.GradScaler(amp_device_type, enabled=use_amp)

    # closure factory: the training loop does not need to know anything about AMP
    # (it just uses `with amp_ctx():`, which decides whether to use fp16)
    def amp_ctx():
        return torch.amp.autocast(amp_device_type, enabled=use_amp)
    return model, opt, sched, crit, use_amp, scaler, amp_ctx

# Training loop (train_one_epoch, validate, run_training)
def _train_one_epoch(model, train_loader, opt, scaler, crit, device,
                     paired, w_cons, cons_cfg, amp_ctx) -> tuple:
    """One training epoch. Returns (mean_loss, mean_cons_loss)."""
    model.train()
    total_loss = 0.0
    total_cons = 0.0
    batches = 0
    for batch in train_loader:
        if paired:
            # 5-element batch: clip_a, clip_b, targets, has_partner, meta
            clip_a, clip_b, targets, has_partner = batch[0], batch[1], batch[2], batch[3]
            has_partner = has_partner.to(device)
        else:
            # 3-element batch (standard collate)
            clip_a, targets = batch[0], batch[1]
        targets = {k: v.to(device) for k, v in targets.items()}
        view = targets["camera_view_id"]
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            out_a = model.forward_features(clip_a.to(device), camera_view_id=view)
            loss_a, _ = crit(out_a, targets)
            if paired:
                # the partner is given the same `view`: consistency asks for the
                # same predictions given the same view, and the forward pass takes
                # the embedding from the target (no-op if use_view=False)
                out_b = model.forward_features(clip_b.to(device), camera_view_id=view)
                loss_b, _ = crit(out_b, targets)
                l_cons = crit.consistency(out_a, out_b, has_partner, cons_cfg)
                # mean of the two losses + weighted consistency
                loss = 0.5 * (loss_a + loss_b) + w_cons * l_cons
                total_cons += float(l_cons.detach())
            else:
                loss = loss_a
        scaler.scale(loss).backward()
        # unscale_ must be called before clip_grad_norm_ (required by AMP)
        scaler.unscale_(opt)
        # clip at 5.0: prevents the gradient explosions that TCNs are prone to
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        total_loss += float(loss.detach())
        batches += 1
    return total_loss / max(1, batches), total_cons / max(1, batches)

def _validate(model, val_loader, crit, device, amp_ctx, cfg: dict) -> tuple:
    """Validation on `val_loader`. If it is None (empty split), return (inf, {})."""
    if val_loader is None:
        return float("inf"), {}
    model.eval()
    acc = MetricAccumulator(cfg["targets"].get("time_regression_mode", "log1p_seconds"))
    vlosses = []
    with torch.no_grad():
        for clip, targets, _ in val_loader:
            targets = {k: v.to(device) for k, v in targets.items()}
            with amp_ctx():
                out = model.forward_features(clip.to(device), camera_view_id=targets["camera_view_id"])
                loss, _ = crit(out, targets)
            vlosses.append(float(loss.detach()))
            acc.update(out, targets)
    val_loss = float(np.mean(vlosses)) if vlosses else float("inf")
    return val_loss, acc.compute()

def _run_training(model, train_loader, val_loader, opt, sched, scaler, crit,
                  device, paired, w_cons, cons_cfg, amp_ctx, run_dir: Path,
                  cfg: dict) -> tuple:
    """Full loop: train + validate every epoch, save checkpoints, handle early stopping.
    Returns (best_score, best_epoch, history, run_dir)."""
    best = -1e9
    best_epoch = 0
    patience = int(cfg["training"]["patience"])
    history = []
    try:
        for ep in range(1, int(cfg["training"]["epochs"]) + 1):
            t0 = time.time()
            train_loss, cons_loss = _train_one_epoch(model, train_loader, opt, scaler, crit, device,
                                                     paired, w_cons, cons_cfg, amp_ctx)
            sched.step()
            val_loss, metrics = _validate(model, val_loader, crit, device, amp_ctx, cfg)

            score = quality_score(metrics)
            rec = {"epoch": ep, "train_loss": train_loss, "cons_loss": cons_loss, "val_loss": val_loss,
                   **{f"val_{k}": v for k, v in metrics.items()},
                   "score": score, "lr": opt.param_groups[0]["lr"], "time_sec": round(time.time() - t0, 1)}
            history.append(rec)
            # metrics.csv is written every epoch, so a readable record exists
            # even if the run is interrupted midway
            pd.DataFrame(history).to_csv(run_dir / "metrics.csv", index=False)
            ckpt = {"model": model.state_dict(), "epoch": ep, "config": cfg}
            torch.save(ckpt, run_dir / "checkpoints" / "last.pt")
            if score > best:
                best, best_epoch = score, ep
                patience = int(cfg["training"]["patience"])
                torch.save(ckpt, run_dir / "checkpoints" / "best.pt")
            else:
                patience -= 1
                if patience <= 0:
                    break
    except KeyboardInterrupt:
        pass
    return best, best_epoch, history, run_dir

# Artifact saving
def _save_artifacts(run_dir: Path, out_dir: Path, history, best, best_epoch,
                    cfg: dict) -> None:
    """Copy best.pt into out_dir/, write normalization.json and the PNG curves."""
    best_pt = run_dir / "checkpoints" / "best.pt"
    final_ckpt = out_dir / "best_cnn_tcn.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, final_ckpt)
    # normalization.json tells whoever reloads the model (e.g. for inference)
    # which image preprocessing and time regression mode to use
    save_json({"image_normalization": "imagenet+grayworld",
               "time_regression_mode": cfg["targets"].get("time_regression_mode", "log1p_seconds")},
              out_dir / "normalization.json")
    if history:
        save_training_plots(history, out_dir / "training_curves.png", best_epoch)

# Final evaluation
def _run_final_eval(df, out_dir: Path, dataset_dir: Path, device, cfg: dict) -> None:
    final_ckpt = out_dir / "best_cnn_tcn.pt"
    if not final_ckpt.exists():
        return
    ck = torch.load(final_ckpt, map_location=device)
    eval_model = CNN_TCN(ck.get("config", cfg)).to(device)
    eval_model.load_state_dict(ck["model"])
    evaluate_test(eval_model, load_split(df, "test", cfg), cfg, dataset_dir, device,
                  out_dir, final_ckpt)
