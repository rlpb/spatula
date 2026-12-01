"""
CPU smoke tests for the `cooking` package.

They use random tensors and no dataset: the model is built from the same
configuration as `3_train_cooking.py` (with `pretrained_backbone` disabled so
no weights are downloaded), then forward passes, losses and the paired feature
dataset are checked for shapes and finite values.

Run with:
    python -m pytest training/tests -q
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cooking.datasets import FeatureClipDataset, collate_paired
from cooking.losses import MultiTaskLoss
from cooking.metrics import MetricAccumulator, quality_score
from cooking.models import CNN_TCN

TRAINING_DIR = Path(__file__).resolve().parents[1]
B = 2
T = 12
SIZE = 224


def _load_train_config() -> dict:
    """Load CONFIG from 3_train_cooking.py (the file name is not a valid module name)."""
    spec = importlib.util.spec_from_file_location("train_cooking", TRAINING_DIR / "3_train_cooking.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = copy.deepcopy(module.CONFIG)
    cfg["model"]["pretrained_backbone"] = False
    return cfg


@pytest.fixture(scope="module")
def cfg() -> dict:
    return _load_train_config()


@pytest.fixture(scope="module")
def model(cfg) -> CNN_TCN:
    torch.manual_seed(0)
    return CNN_TCN(cfg)


def _random_targets(batch: int) -> dict:
    """Targets shaped like the ones produced by the datasets, including NaN-masked times."""
    side = torch.tensor([0, 1, 2, 0][:batch], dtype=torch.long)
    ttf = torch.where(side == 0, torch.rand(batch) * 3.0, torch.full((batch,), float("nan")))
    ttd = torch.where(side == 1, torch.rand(batch) * 3.0, torch.full((batch,), float("nan")))
    return {
        "side_label": side,
        "camera_view_id": torch.tensor([0, 1, 0, 1][:batch], dtype=torch.long),
        "progress": torch.rand(batch),
        "time_to_flip": ttf,
        "time_to_done": ttd,
        "ready_label": torch.tensor([1.0, 0.0, 0.0, 1.0][:batch]),
        "valid_progress_mask": (side != 2).float(),
        "valid_time_to_flip_mask": torch.isfinite(ttf).float(),
        "valid_time_to_done_mask": torch.isfinite(ttd).float(),
    }


def _check_outputs(out: dict, batch: int, side_classes: int) -> None:
    assert set(out) == {"side_logits", "progress", "time_to_flip", "time_to_done", "ready_logit"}
    assert out["side_logits"].shape == (batch, side_classes)
    for key in ("progress", "time_to_flip", "time_to_done", "ready_logit"):
        assert out[key].shape == (batch,), key
    for key, value in out.items():
        assert torch.isfinite(value).all(), key
    assert ((out["progress"] >= 0) & (out["progress"] <= 1)).all()
    assert (out["time_to_flip"] >= 0).all() and (out["time_to_done"] >= 0).all()


def test_backbone_is_frozen(model, cfg):
    assert model.backbone_pretrained is False
    assert all(not p.requires_grad for p in model.backbone.parameters())
    trainable = model.param_groups(1e-3)[0]["params"]
    assert trainable and all(p.requires_grad for p in trainable)
    model.train()
    # frozen stages stay in eval mode even when the model is in train mode
    assert not model.backbone.layer1.training
    assert model.tcn.training


def test_forward_on_raw_clip(model, cfg):
    torch.manual_seed(1)
    video = torch.randn(B, T, 3, SIZE, SIZE)
    model.eval()
    with torch.no_grad():
        out = model(video, camera_view_id=torch.tensor([0, 1]))
    _check_outputs(out, B, int(cfg["model"]["side_classes"]))


def test_losses_and_backward_on_features(model, cfg):
    torch.manual_seed(2)
    feat_a = torch.randn(B, T, model.backbone_out_dim)
    feat_b = torch.randn(B, T, model.backbone_out_dim)
    targets = _random_targets(B)
    crit = MultiTaskLoss(cfg["loss_weights"], ready_pos_weight=2.0)

    model.train()
    model.zero_grad(set_to_none=True)
    out_a = model.forward_features(feat_a, camera_view_id=targets["camera_view_id"])
    out_b = model.forward_features(feat_b, camera_view_id=targets["camera_view_id"])
    _check_outputs(out_a, B, int(cfg["model"]["side_classes"]))

    loss_a, parts = crit(out_a, targets)
    loss_b, _ = crit(out_b, targets)
    has_partner = torch.tensor([1.0, 0.0])
    l_cons = crit.consistency(out_a, out_b, has_partner, cfg["consistency"])
    loss = 0.5 * (loss_a + loss_b) + float(cfg["loss_weights"]["consistency"]) * l_cons

    assert loss.ndim == 0 and torch.isfinite(loss)
    assert l_cons.ndim == 0 and torch.isfinite(l_cons) and float(l_cons.detach()) >= 0.0
    assert set(parts) == {"side", "progress", "ready", "total"}
    assert all(np.isfinite(v) for v in parts.values())

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads)
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    assert all(p.grad is None for p in model.backbone.parameters())


def test_masked_loss_with_no_valid_targets(cfg):
    crit = MultiTaskLoss(cfg["loss_weights"])
    pred = torch.rand(3, requires_grad=True)
    target = torch.full((3,), float("nan"))
    value = crit._masked_l1(pred, target, torch.ones(3))
    assert float(value.detach()) == 0.0
    value.backward()
    assert torch.equal(pred.grad, torch.zeros(3))


def test_paired_feature_dataset_and_metrics(model, cfg):
    rng = np.random.default_rng(0)
    dim = model.backbone_out_dim
    profiles = int(cfg["feature_cache"]["cache_profiles"])
    crop_paths = [f"crops/p001_view/f{i:06d}.jpg" for i in range(T)]
    path_to_row = {p: i for i, p in enumerate(crop_paths)}
    feats = rng.standard_normal((len(crop_paths), profiles, dim)).astype(np.float32)
    rows = []
    for view in ("top", "angled"):
        for side, anchor in ((0, 100), (1, 400)):
            rows.append({
                "sample_id": f"p001_{view}_{anchor:06d}", "pancake_id": 1, "camera_view": view,
                "side_label": side, "anchor_frame": anchor, "progress": 0.5,
                "valid_progress_mask": 1.0,
                "time_to_flip_sec": 4.0 if side == 0 else float("nan"),
                "time_to_done_sec": 4.0 if side == 1 else float("nan"),
                "ready_label": 1, "quality": "good", "source_video": "",
                "crop_paths": json.dumps(crop_paths),
            })
    df = pd.DataFrame(rows)

    ds = FeatureClipDataset(df, cfg, True, feats, path_to_row, dim, paired=True)
    assert (ds.partner >= 0).all()
    assert ds.get_sample_weights().shape == (len(df),)

    clip_a, clip_b, targets, has_partner, meta = collate_paired([ds[i] for i in range(len(ds))])
    assert clip_a.shape == (len(df), T, dim) and clip_b.shape == clip_a.shape
    assert torch.isfinite(clip_a).all() and torch.isfinite(clip_b).all()
    assert torch.equal(has_partner, torch.ones(len(df)))
    assert len(meta) == len(df)

    model.eval()
    with torch.no_grad():
        out = model.forward_features(clip_a, camera_view_id=targets["camera_view_id"])
    acc = MetricAccumulator(cfg["targets"]["time_regression_mode"])
    acc.update(out, targets)
    metrics = acc.compute()
    assert {"side_accuracy", "progress_mae", "time_to_event_mae_sec", "ready_f1"} <= set(metrics)
    assert all(np.isfinite(v) for v in metrics.values())
    assert 0.0 <= quality_score(metrics) <= 1.0
