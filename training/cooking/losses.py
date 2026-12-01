"""Multi-task loss for the CNN+TCN model: side, progress, time-to-flip/done, ready, plus optional consistency."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    """Five losses plus an optional top/angled consistency term.

    - `side`: 3-class cross-entropy (pre_flip, post_flip, transition)
    - `progress`: masked SmoothL1 on the progress within the current side
    - `time_to_flip` / `time_to_done`: masked SmoothL1 on the seconds to the event (log1p)
    - `ready`: BCE with optional pos_weight (positive-class balancing)
    - `consistency()`: squared / SmoothL1 differences between top and angled
      predictions, averaged over the partner mask
    """

    def __init__(self, weights: dict, ready_pos_weight=None):
        super().__init__()
        self.w = {k: float(weights.get(k, 1.0)) for k in ("side", "progress", "time_to_flip", "time_to_done", "ready")}
        self.side_label_smoothing = float(weights.get("side_label_smoothing", 0.0))
        side_weights = weights.get("side_class_weights")
        # register_buffer so that side_class_weights moves with .to(device) and is saved
        self.register_buffer("side_class_weights",
                             torch.tensor(side_weights, dtype=torch.float32) if side_weights else torch.empty(0))
        self.register_buffer("ready_pos_weight", torch.tensor(float(ready_pos_weight or 1.0)))
        self.use_ready_pos_weight = ready_pos_weight is not None
        # reduction="none" because masking is handled in _masked_l1
        self.smooth = nn.SmoothL1Loss(reduction="none")

    def _masked_l1(self, pred, target, mask):
        """Mask-weighted SmoothL1: elements with mask=0 (NaN or non-applicable
        target) do not contribute to the loss. If the batch has no valid
        elements, return 0 with zero gradient (pred.sum() * 0 propagates a zero gradient)."""
        valid = mask * torch.isfinite(target).float()
        if valid.sum() < 1e-6:
            return pred.sum() * 0.0
        # replace NaNs with 0 for the computation: the loss at those points is zeroed by the mask
        target = torch.where(torch.isfinite(target), target, torch.zeros_like(target))
        return (self.smooth(pred, target) * valid).sum() / valid.sum().clamp(min=1.0)

    def forward(self, out: dict, tgt: dict):
        side_weight = self.side_class_weights.to(out["side_logits"].device) if self.side_class_weights.numel() else None
        l_side = F.cross_entropy(out["side_logits"], tgt["side_label"], weight=side_weight,
                                 label_smoothing=self.side_label_smoothing)
        # progress: masked by valid_progress_mask (0 for transition samples)
        l_prog = self._masked_l1(out["progress"], tgt["progress"],
                                 tgt.get("valid_progress_mask", torch.ones_like(tgt["progress"])))
        # ttf/ttd: masked by their respective *_mask (0 when the target is NaN)
        l_ttf = self._masked_l1(out["time_to_flip"], tgt["time_to_flip"], tgt["valid_time_to_flip_mask"])
        l_ttd = self._masked_l1(out["time_to_done"], tgt["time_to_done"], tgt["valid_time_to_done_mask"])
        pos_w = self.ready_pos_weight.to(out["ready_logit"].device) if self.use_ready_pos_weight else None
        l_ready = F.binary_cross_entropy_with_logits(out["ready_logit"], tgt["ready_label"], pos_weight=pos_w)
        total = (self.w["side"] * l_side + self.w["progress"] * l_prog + self.w["time_to_flip"] * l_ttf
                 + self.w["time_to_done"] * l_ttd + self.w["ready"] * l_ready)
        return total, {"side": float(l_side.detach()), "progress": float(l_prog.detach()),
                       "ready": float(l_ready.detach()), "total": float(total.detach())}

    def consistency(self, out_a: dict, out_b: dict, mask: torch.Tensor, weights: dict) -> torch.Tensor:
        """Squared / SmoothL1 differences between the predictions of two views
        (top vs angled) on the elements with `mask=1` (samples without a partner are ignored)."""
        # denom = number of samples in the batch that have a partner (avoids division by 0)
        denom = mask.sum().clamp(min=1.0)

        def masked_mean(per_sample):
            return (per_sample * mask).sum() / denom

        # progress: squared difference
        l_prog = masked_mean((out_a["progress"] - out_b["progress"]) ** 2)
        # ready: compared in probability space (sigmoid of the logit)
        l_ready = masked_mean((torch.sigmoid(out_a["ready_logit"]) - torch.sigmoid(out_b["ready_logit"])) ** 2)
        # side: squared L2 distance between the softmax distributions (k=3 classes)
        p_a = F.softmax(out_a["side_logits"], dim=1)
        p_b = F.softmax(out_b["side_logits"], dim=1)
        l_side = masked_mean(((p_a - p_b) ** 2).sum(dim=1))
        # time: SmoothL1 between the predicted times (already in log1p_seconds)
        l_time = masked_mean(self.smooth(out_a["time_to_flip"], out_b["time_to_flip"])
                             + self.smooth(out_a["time_to_done"], out_b["time_to_done"]))
        return (float(weights.get("progress_weight", 1.0)) * l_prog
                + float(weights.get("ready_weight", 1.0)) * l_ready
                + float(weights.get("side_weight", 1.0)) * l_side
                + float(weights.get("time_weight", 0.5)) * l_time)
