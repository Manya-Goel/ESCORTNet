"""SHAP explainability via GradientExplainer (expected-gradients), which only
needs a differentiable forward pass — unlike DeepExplainer it does not require
layer-specific hook support, so it works with the hybrid CNN+Transformer model
without custom integration.
"""
from __future__ import annotations

import numpy as np
import shap
import torch


def build_explainer(model: torch.nn.Module, background: torch.Tensor) -> "shap.GradientExplainer":
    model.eval()
    return shap.GradientExplainer(model, background)


def explain_batch(explainer: "shap.GradientExplainer", images: torch.Tensor, nsamples: int = 20) -> np.ndarray:
    """Returns shap_values as an ndarray of shape (B, C, H, W, num_classes)
    (this shap version's GradientExplainer puts the per-class output on the
    last axis, rather than returning a list of per-class arrays)."""
    shap_values = explainer.shap_values(images, nsamples=nsamples)
    return np.asarray(shap_values)


def shap_values_for_class(shap_values: np.ndarray, sample_idx: int, class_idx: int) -> np.ndarray:
    """Extract the (C, H, W) attribution map for one sample/class from the
    (B, C, H, W, num_classes) array returned by explain_batch."""
    return shap_values[sample_idx, ..., class_idx]


def shap_to_heatmap(shap_values_for_sample_class: np.ndarray) -> np.ndarray:
    """shap_values_for_sample_class: (C, H, W) for one image/class -> normalized HxW saliency in [0,1]."""
    importance = np.abs(shap_values_for_sample_class).sum(axis=0)
    if importance.max() > 0:
        importance = importance / importance.max()
    return importance
