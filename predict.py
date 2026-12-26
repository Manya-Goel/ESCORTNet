"""Run a trained model over a dataloader and collect predictions/probabilities."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


@torch.no_grad()
def predict_dataset(model, loader, device) -> dict:
    model.eval()
    all_probs, all_preds, all_targets = [], [], []
    for images, targets in tqdm(loader, desc="Predicting", leave=False):
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_preds.append(probs.argmax(axis=1))
        all_targets.append(targets.numpy())

    return {
        "y_prob": np.concatenate(all_probs),
        "y_pred": np.concatenate(all_preds),
        "y_true": np.concatenate(all_targets),
        "paths": [row["path"] for row in loader.dataset.rows],
    }
