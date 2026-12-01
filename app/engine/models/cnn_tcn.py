from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Per-frame CNN backbone
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """Lightweight backbone trained from scratch (fallback / tests).

    The production model uses a pretrained ResNet18: with only ~78 training
    pancakes, a network trained from scratch generalizes poorly.
    """

    def __init__(self, feature_dim: int = 256):
        super().__init__()

        def block(c_in, c_out, pool=True):
            layers = [
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.net = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 192), block(192, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, feature_dim)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


# ResNet18 stages that hold pretrained weights (the final fc is new and is
# trained at the full learning rate, like the heads).
_RESNET_PRETRAINED_STAGES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")


def build_backbone(cfg: dict) -> tuple[nn.Module, bool, int]:
    """Build the backbone WITHOUT the final projection.

    Returns (module, is_resnet_pretrained, out_dim). The backbone outputs raw
    features (512 for ResNet18); the projection to feature_dim lives in the
    trainable head. This way the frozen/trainable boundary matches the feature
    cache boundary: backbone features can be precomputed once and only the
    head is trained.
    """
    name = str(cfg.get("cnn_backbone", "small_cnn")).lower()
    pretrained = bool(cfg.get("pretrained_backbone", False))
    if name == "resnet18":
        try:
            from torchvision.models import ResNet18_Weights, resnet18
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            try:
                net = resnet18(weights=weights)
            except Exception:
                net = resnet18(weights=None)
                pretrained = False
            out_dim = net.fc.in_features
            net.fc = nn.Identity()  # no projection here: the head does it
            return net, pretrained, out_dim
        except Exception:
            pass
    cnn = SmallCNN(256)
    return cnn, False, 256


# ---------------------------------------------------------------------------
# Temporal TCN encoder (causal: no future frames)
# ---------------------------------------------------------------------------
class Chomp1d(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[:, :, :-self.n].contiguous() if self.n > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.net(x) + (x if self.down is None else self.down(x)))


class TCN(nn.Module):
    def __init__(self, in_ch: int, channels: list[int], kernel: int, dropout: float):
        super().__init__()
        layers = []
        prev = in_ch
        for i, ch in enumerate(channels):
            layers.append(TemporalBlock(prev, ch, kernel, 2 ** i, dropout))
            prev = ch
        self.net = nn.Sequential(*layers)
        self.out_channels = prev

    def forward(self, x):
        return self.net(x.transpose(1, 2))


# ---------------------------------------------------------------------------
# Full multi-task CNN + TCN model
# ---------------------------------------------------------------------------
class CNN_TCN(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.channels_last = bool(cfg.get("training", {}).get("channels_last", False))
        feature_dim = int(m.get("feature_dim", 256))
        self.backbone, self.backbone_pretrained, self.backbone_out_dim = build_backbone(m)

        # "Freeze the whole backbone": in feature-cache mode the backbone is not
        # trained at all (features are precomputed). It is also a strong
        # anti-overfitting prior with little data.
        if bool(m.get("freeze_backbone_full", False)):
            self.frozen_stages = _RESNET_PRETRAINED_STAGES
        else:
            self.frozen_stages = tuple(m.get("freeze_backbone_stages", []) or [])
        self._freeze_backbone_stages()

        # Trainable projection from the raw backbone features to feature_dim.
        # It belongs to the head: it is the first layer that operates on cached features.
        self.proj = nn.Linear(self.backbone_out_dim, feature_dim)

        # optional view embedding (default OFF: the view is unknown at inference time)
        self.use_view = bool(m.get("use_camera_view_embedding", False))
        self.view_emb = nn.Embedding(2, feature_dim) if self.use_view else None
        if self.view_emb is not None:
            nn.init.normal_(self.view_emb.weight, mean=0.0, std=0.02)

        # dropout on per-frame features: regularizes the backbone output
        self.feat_drop = nn.Dropout(float(m.get("feature_dropout", 0.0)))

        self.tcn = TCN(
            feature_dim,
            list(m.get("tcn_channels", [256, 256, 256])),
            int(m.get("tcn_kernel_size", 3)),
            float(m.get("tcn_dropout", 0.3)),
        )
        c = self.tcn.out_channels
        self.head_side = nn.Linear(c, int(m.get("side_classes", 3)))
        self.head_progress = nn.Linear(c, 1)
        self.head_ttf = nn.Linear(c, 1)
        self.head_ttd = nn.Linear(c, 1)
        self.head_ready = nn.Linear(c, 1)

    # --- freezing -----------------------------------------------------------
    def _freeze_backbone_stages(self) -> None:
        for stage in self.frozen_stages:
            module = getattr(self.backbone, stage, None)
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad = False

    def _frozen_modules(self):
        for stage in self.frozen_stages:
            module = getattr(self.backbone, stage, None)
            if module is not None:
                yield module

    def train(self, mode: bool = True):
        """Keep frozen BatchNorm layers in eval mode during training too, so
        the pretrained running stats are not corrupted."""
        super().train(mode)
        if mode:
            for module in self._frozen_modules():
                module.eval()
        return self

    # --- per-group learning rates -----------------------------------------
    def param_groups(self, base_lr: float, backbone_lr_mult: float) -> list[dict]:
        """Two groups: pretrained backbone at a reduced lr, everything else at full lr.

        The projection fc is new, so it goes in the "fast" group together with
        the TCN and the heads. With a non-pretrained backbone (SmallCNN)
        everything is fast.
        """
        slow, fast = [], []
        backbone_slow_ids = set()
        if self.backbone_pretrained:
            for stage in _RESNET_PRETRAINED_STAGES:
                module = getattr(self.backbone, stage, None)
                if module is not None:
                    backbone_slow_ids.update(id(p) for p in module.parameters())
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (slow if id(p) in backbone_slow_ids else fast).append(p)
        groups = [{"params": fast, "lr": base_lr}]
        if slow:
            groups.append({"params": slow, "lr": base_lr * float(backbone_lr_mult)})
        return groups

    # --- forward -----------------------------------------------------------
    def extract_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Raw backbone features (512 for ResNet18). This is what gets
        precomputed and cached: the freezable part."""
        if self.channels_last and frames.is_cuda:
            frames = frames.contiguous(memory_format=torch.channels_last)
        return self.backbone(frames)

    def forward_features(self, feat_seq: torch.Tensor, camera_view_id: torch.Tensor | None = None) -> dict:
        # feat_seq: [B, T, backbone_out_dim] (raw, from the backbone or the cache)
        b = feat_seq.shape[0]
        feat_seq = self.proj(feat_seq)
        feat_seq = self.feat_drop(feat_seq)
        if self.view_emb is not None:
            if camera_view_id is None:
                camera_view_id = torch.zeros(b, dtype=torch.long, device=feat_seq.device)
            view = camera_view_id.to(feat_seq.device, dtype=torch.long).clamp(0, 1)
            feat_seq = feat_seq + self.view_emb(view).unsqueeze(1)
        last = self.tcn(feat_seq)[:, :, -1]
        return {
            "side_logits": self.head_side(last),
            "progress": torch.sigmoid(self.head_progress(last)).squeeze(-1),
            "time_to_flip": F.softplus(self.head_ttf(last)).squeeze(-1),
            "time_to_done": F.softplus(self.head_ttd(last)).squeeze(-1),
            "ready_logit": self.head_ready(last).squeeze(-1),
        }

    def forward(self, video: torch.Tensor, camera_view_id: torch.Tensor | None = None) -> dict:
        b, t, c, h, w = video.shape
        frames = video.reshape(b * t, c, h, w)
        feat = self.extract_features(frames).reshape(b, t, -1)
        return self.forward_features(feat, camera_view_id)
