"""Loss functions. Focal loss is the default (config: training.loss=focal) since
it down-weights easy majority-class (Blast/Rust/Healthy) examples and focuses
gradient on hard/minority-class (Downy_Mildew, Leaf_Blight) examples — chosen
over plain weighted cross-entropy because the imbalance ratio here is ~340x,
which weighted CE alone tends to over/under-correct at the batch level.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, weight=self.weight, reduction="none", label_smoothing=self.label_smoothing
        )
        log_probs = F.log_softmax(logits, dim=-1)
        pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).exp()
        focal_term = (1 - pt).pow(self.gamma)
        return (focal_term * ce).mean()


def build_loss(cfg, class_weights: torch.Tensor, device: torch.device) -> nn.Module:
    training_cfg = cfg.training
    weight = class_weights.to(device) if training_cfg.class_weighting else None

    if training_cfg.loss == "focal":
        return FocalLoss(gamma=training_cfg.focal_gamma, weight=weight, label_smoothing=training_cfg.label_smoothing)
    if training_cfg.loss == "weighted_cross_entropy":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=training_cfg.label_smoothing)
    if training_cfg.loss == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=training_cfg.label_smoothing)
    raise ValueError(f"Unknown loss: {training_cfg.loss}")
