"""Publication-quality PNG figure generation (300 DPI)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

DPI = 300
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})


def plot_confusion_matrix(y_true, y_pred, class_names, out_path, normalize=False):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    if normalize:
        with np.errstate(all="ignore"):
            cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_display = np.nan_to_num(cm_display)
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm_display, annot=True, fmt=fmt, cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax, cbar=True)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix" + (" (normalized)" if normalize else ""))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_roc_curves(curves: dict, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC={c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest, per class)")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_pr_curves(curves: dict, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, c in curves.items():
        ax.plot(c["recall"], c["precision"], label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (One-vs-Rest, per class)")
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_training_curves(history: list[dict], out_dir: Path):
    epochs = [h["epoch"] + 1 for h in history]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, [h["train_acc"] for h in history], marker="o", label="Train Accuracy")
    ax.plot(epochs, [h["val_acc"] for h in history], marker="o", label="Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training vs Validation Accuracy")
    ax.legend()
    fig.savefig(out_dir / "accuracy_curve.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    ax.plot(epochs, [h["val_loss"] for h in history], marker="o", label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
    fig.savefig(out_dir / "loss_curve.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, [h["lr"] for h in history], marker="o", color="green")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    fig.savefig(out_dir / "learning_rate_curve.png", dpi=DPI)
    plt.close(fig)


def plot_class_distribution(class_counts: dict[str, dict[str, int]], out_path):
    classes = sorted(class_counts.keys())
    sources = sorted({s for counts in class_counts.values() for s in counts.keys()})

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bottom = np.zeros(len(classes))
    for src in sources:
        values = np.array([class_counts[c].get(src, 0) for c in classes])
        ax.bar(classes, values, bottom=bottom, label=src)
        bottom += values
    ax.set_ylabel("Number of images")
    ax.set_title("Class Distribution (merged dataset)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
