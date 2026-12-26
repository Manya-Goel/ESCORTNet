"""Training engine: one train epoch, one eval epoch, and the outer loop with
early stopping + checkpointing (best + final + resume-from-last).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from escortnet.evaluation.metrics import quick_metrics
from escortnet.utils.checkpoint import load_checkpoint, save_checkpoint


def run_epoch(model, loader, criterion, optimizer, device, train: bool, max_batches=None, grad_clip_norm=None):
    model.train(mode=train)
    total_loss = 0.0
    n_samples = 0
    all_preds, all_targets = [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_idx, (images, targets) in enumerate(tqdm(loader, leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images, targets = images.to(device), targets.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if train:
                loss.backward()
                if grad_clip_norm:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            bs = targets.size(0)
            total_loss += loss.item() * bs
            n_samples += bs
            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

    y_pred = np.concatenate(all_preds) if all_preds else np.array([])
    y_true = np.concatenate(all_targets) if all_targets else np.array([])
    metrics = quick_metrics(y_true, y_pred) if len(y_true) else {"accuracy": 0.0, "f1_macro": 0.0}
    metrics["loss"] = total_loss / max(n_samples, 1)
    return metrics


def train_model(cfg, model, dataloaders, criterion, optimizer, scheduler, device, logger, run_name: str, resume: bool = True):
    t = cfg.training
    ckpt_dir = Path(cfg.paths.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / f"{run_name}_last.pt"
    best_ckpt_path = ckpt_dir / f"{run_name}_best.pt"
    final_ckpt_path = ckpt_dir / f"{run_name}_final.pt"

    history: list[dict] = []
    start_epoch = 0
    best_val_metric = -float("inf")
    epochs_without_improvement = 0

    if resume and last_ckpt_path.exists():
        payload = load_checkpoint(last_ckpt_path, model, optimizer, scheduler, map_location=device)
        start_epoch = payload["epoch"] + 1
        best_val_metric = payload["best_val_metric"]
        history = payload["history"]
        logger.info(f"Resumed from {last_ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, t.epochs):
        t0 = time.time()
        train_metrics = run_epoch(
            model, dataloaders["train"], criterion, optimizer, device, train=True,
            max_batches=t.max_train_batches, grad_clip_norm=t.grad_clip_norm,
        )
        val_metrics = run_epoch(
            model, dataloaders["val"], criterion, optimizer, device, train=False,
            max_batches=t.max_val_batches,
        )
        if scheduler is not None:
            scheduler.step()
        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"], "train_acc": train_metrics["accuracy"], "train_f1_macro": train_metrics["f1_macro"],
            "val_loss": val_metrics["loss"], "val_acc": val_metrics["accuracy"], "val_f1_macro": val_metrics["f1_macro"],
            "lr": lr, "elapsed_sec": elapsed,
        }
        history.append(record)
        logger.info(
            f"Epoch {epoch + 1}/{t.epochs} | train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"| val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1_macro']:.4f} "
            f"| lr={lr:.2e} | {elapsed:.1f}s"
        )

        save_checkpoint(last_ckpt_path, model, optimizer, scheduler, epoch, best_val_metric, history)

        val_metric_for_selection = val_metrics["f1_macro"]
        if val_metric_for_selection > best_val_metric:
            best_val_metric = val_metric_for_selection
            epochs_without_improvement = 0
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, epoch, best_val_metric, history)
            logger.info(f"New best model (val_f1_macro={best_val_metric:.4f}) saved to {best_ckpt_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= t.early_stopping_patience:
            logger.info(f"Early stopping triggered at epoch {epoch + 1} (patience={t.early_stopping_patience})")
            break

    save_checkpoint(final_ckpt_path, model, optimizer, scheduler, history[-1]["epoch"], best_val_metric, history)
    logger.info(f"Final model saved to {final_ckpt_path}")

    return {"history": history, "best_val_metric": best_val_metric, "best_ckpt": best_ckpt_path, "final_ckpt": final_ckpt_path}
