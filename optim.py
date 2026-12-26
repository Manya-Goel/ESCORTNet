"""Optimizer + LR scheduler factory."""
from __future__ import annotations

import torch


def build_optimizer(cfg, model: torch.nn.Module) -> torch.optim.Optimizer:
    t = cfg.training
    params = [p for p in model.parameters() if p.requires_grad]
    if t.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)
    if t.optimizer == "adam":
        return torch.optim.Adam(params, lr=t.lr, weight_decay=t.weight_decay)
    if t.optimizer == "sgd":
        return torch.optim.SGD(params, lr=t.lr, momentum=0.9, weight_decay=t.weight_decay)
    raise ValueError(f"Unknown optimizer: {t.optimizer}")


def build_scheduler(cfg, optimizer: torch.optim.Optimizer):
    t = cfg.training
    if t.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(t.epochs, 1))
    if t.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(t.epochs // 3, 1), gamma=0.1)
    if t.scheduler == "none":
        return None
    raise ValueError(f"Unknown scheduler: {t.scheduler}")
