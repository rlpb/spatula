"""
Multi-task CNN+TCN model architecture.

Uses a frozen ResNet-18 backbone, a linear projection, an optional camera-view
embedding, and a causal TCN with dilations 1, 2, 4, 8, ...
The 5 heads output: side_logits (3 classes), progress (0-1), time_to_flip /
time_to_done (log1p-seconds space), ready_logit.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    """Lightweight backbone trained from scratch (only used if torchvision / resnet18 are unavailable)."""

    def __init__(self, feature_dim: int = 256):
        super().__init__()

        def block(c_in, c_out):
            # 2x (3x3 conv + BN + ReLU) + MaxPool: a classic VGG-style block
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.net = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 192), block(192, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, feature_dim)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))

# ResNet stage names (used for selective freezing)
_RESNET_STAGES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")

def build_backbone(m: dict):
    """Build the ResNet-18 requested by the configuration.

    Silently falling back to random weights would make the feature cache
    incompatible with the backbone instantiated for the final evaluation,
    so any failure raises instead.
    """
    name = str(m.get("cnn_backbone", "resnet18")).lower()
    pretrained = bool(m.get("pretrained_backbone", True))
    if name != "resnet18":
        raise ValueError(f"Unsupported backbone for SPATULA: {name!r}")
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except Exception as exc:
        raise RuntimeError("SPATULA requires torchvision with ResNet-18") from exc

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    try:
        net = resnet18(weights=weights)
    except Exception as exc:
        mode = "with ImageNet pretraining" if pretrained else "without pretraining"
        raise RuntimeError(f"Could not initialize ResNet-18 {mode}") from exc

    out_dim = net.fc.in_features
    # drop the classification fc: only the feature extractor is needed
    net.fc = nn.Identity()
    return net, pretrained, out_dim

class Chomp1d(nn.Module):
    """Remove `n` frames on the right. This makes the Conv1d causal: without
    Chomp1d the symmetric padding would also look at future frames, and the TCN
    would lose the property of using only the past."""

    def __init__(self, n: int):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[:, :, :-self.n].contiguous() if self.n > 0 else x

class TemporalBlock(nn.Module):
    """Residual TCN block: 2 causal convolutions (with Chomp1d) + skip connection."""

    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        # padding = (k-1)*d, so that Chomp1d can trim it and make the conv causal
        pad = (kernel - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation), Chomp1d(pad),
            nn.BatchNorm1d(c_out), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation), Chomp1d(pad),
            nn.BatchNorm1d(c_out), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        # 1x1 projection if c_in != c_out, identity skip otherwise
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.net(x) + (x if self.down is None else self.down(x)))

class TCN(nn.Module):
    """Stack of TemporalBlocks with doubling dilations: 1, 2, 4, 8, ...
    The receptive field grows exponentially without a blow-up in parameters."""

    def __init__(self, in_ch, channels, kernel, dropout):
        super().__init__()
        layers = []
        prev = in_ch
        for i, ch in enumerate(channels):
            layers.append(TemporalBlock(prev, ch, kernel, 2 ** i, dropout))
            prev = ch
        self.net = nn.Sequential(*layers)
        self.out_channels = prev

    def forward(self, x):
        # input (B, T, F) -> (B, F, T), since Conv1d expects channels in the middle
        return self.net(x.transpose(1, 2))

class CNN_TCN(nn.Module):
    """Full model: backbone -> proj -> [view_emb] -> TCN -> 5 heads."""

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        feature_dim = int(m.get("feature_dim", 256))
        self.backbone, self.backbone_pretrained, self.backbone_out_dim = build_backbone(m)
        # freeze_backbone_full freezes ALL ResNet stages (only proj + TCN + heads are trainable)
        self.frozen_stages = _RESNET_STAGES if bool(m.get("freeze_backbone_full", False)) \
            else tuple(m.get("freeze_backbone_stages", []) or [])
        self._freeze_stages()
        self.proj = nn.Linear(self.backbone_out_dim, feature_dim)
        self.use_view = bool(m.get("use_camera_view_embedding", False))
        self.view_emb = nn.Embedding(2, feature_dim) if self.use_view else None
        if self.view_emb is not None:
            # small init (~0.02): the embedding starts neutral and is learned during training
            nn.init.normal_(self.view_emb.weight, mean=0.0, std=0.02)
        self.feat_drop = nn.Dropout(float(m.get("feature_dropout", 0.0)))
        self.tcn = TCN(feature_dim, list(m.get("tcn_channels", [256, 256, 256])),
                       int(m.get("tcn_kernel_size", 3)), float(m.get("tcn_dropout", 0.3)))
        c = self.tcn.out_channels
        # 5 separate heads: side (3 classes), progress (1, sigmoid), ttf/ttd (1, softplus), ready (1, logit)
        self.head_side = nn.Linear(c, int(m.get("side_classes", 3)))
        self.head_progress = nn.Linear(c, 1)
        self.head_ttf = nn.Linear(c, 1)
        self.head_ttd = nn.Linear(c, 1)
        self.head_ready = nn.Linear(c, 1)

    def _freeze_stages(self):
        for stage in self.frozen_stages:
            module = getattr(self.backbone, stage, None)
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = False

    def _frozen_modules(self):
        for stage in self.frozen_stages:
            module = getattr(self.backbone, stage, None)
            if module is not None:
                yield module

    def train(self, mode: bool = True):
        super().train(mode)
        # frozen stages must stay in eval mode (BatchNorm does not update its
        # statistics and Dropout stays off), even when the model is in train mode
        if mode:
            for module in self._frozen_modules():
                module.eval()
        return self

    def param_groups(self, base_lr: float):
        """Return only the trainable parameters, skipping the frozen backbone."""
        params = [p for p in self.parameters() if p.requires_grad]
        return [{"params": params, "lr": base_lr}]

    def extract_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Run (B*T, 3, H, W) through the backbone and return (B*T, backbone_out_dim)."""
        return self.backbone(frames)

    def forward_features(self, feat_seq: torch.Tensor, camera_view_id=None) -> dict:
        """From a sequence of (already extracted) backbone features to the 5 predictions."""
        b = feat_seq.shape[0]
        feat_seq = self.feat_drop(self.proj(feat_seq))
        if self.view_emb is not None:
            # if no view is given, default to 0 (top)
            if camera_view_id is None:
                camera_view_id = torch.zeros(b, dtype=torch.long, device=feat_seq.device)
            view = camera_view_id.to(feat_seq.device, dtype=torch.long).clamp(0, 1)
            # add the embedding along the time dimension (broadcast over T)
            feat_seq = feat_seq + self.view_emb(view).unsqueeze(1)
        # keep only the last TCN timestep: the final summary of the clip
        last = self.tcn(feat_seq)[:, :, -1]
        return {
            "side_logits": self.head_side(last),
            "progress": torch.sigmoid(self.head_progress(last)).squeeze(-1),
            "time_to_flip": F.softplus(self.head_ttf(last)).squeeze(-1),
            "time_to_done": F.softplus(self.head_ttd(last)).squeeze(-1),
            "ready_logit": self.head_ready(last).squeeze(-1),
        }

    def forward(self, video: torch.Tensor, camera_view_id=None) -> dict:
        """From a video (B, T, 3, H, W) to the 5 predictions, going through the backbone."""
        b, t, c, h, w = video.shape
        # reshape (B, T, 3, H, W) -> (B*T, 3, H, W) for the backbone, then back to (B, T, F)
        feat = self.extract_features(video.reshape(b * t, c, h, w)).reshape(b, t, -1)
        return self.forward_features(feat, camera_view_id)
