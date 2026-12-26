"""Metric computation shared by the training engine (fast per-epoch metrics) and
the standalone evaluation script (full research-grade metric suite).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def quick_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict:
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))

    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "matthews_corrcoef": matthews_corrcoef(y_true, y_pred),
    }

    # ROC-AUC / PR-AUC: only defined for classes present in y_true (tiny classes
    # in a small verification split may have zero test samples of some class).
    present_classes = sorted(set(y_true.tolist()))
    try:
        if len(present_classes) > 1:
            result["roc_auc_macro_ovr"] = roc_auc_score(
                y_true_bin[:, present_classes], y_prob[:, present_classes], average="macro", multi_class="ovr"
            )
        else:
            result["roc_auc_macro_ovr"] = float("nan")
    except ValueError:
        result["roc_auc_macro_ovr"] = float("nan")

    result["classification_report"] = classification_report(
        y_true, y_pred, labels=list(range(n_classes)), target_names=class_names, zero_division=0, output_dict=True
    )
    result["classification_report_text"] = classification_report(
        y_true, y_pred, labels=list(range(n_classes)), target_names=class_names, zero_division=0
    )
    result["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()

    return result


def per_class_roc_pr_curves(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict:
    """Per-class ROC and PR curve points, for plotting. Skips classes absent from y_true."""
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    curves = {}
    for i, name in enumerate(class_names):
        if y_true_bin[:, i].sum() == 0 or y_true_bin[:, i].sum() == len(y_true_bin):
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        curves[name] = {
            "fpr": fpr, "tpr": tpr, "auc": roc_auc_score(y_true_bin[:, i], y_prob[:, i]),
            "precision": precision, "recall": recall,
        }
    return curves
