"""Standalone reporting helpers: plots, history, metrics and confusion matrix."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def save_results(output_dir, history, test, metadata, offset, num_classes):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, metric, title, ylabel in (
        (axes[0], "loss", "Cross-entropy loss", "Loss"),
        (axes[1], "accuracy", "Pitch classification accuracy", "Accuracy (%)"),
    ):
        scale = 100 if metric == "accuracy" else 1
        ax.plot(epochs, [row[f"train_{metric}"] * scale for row in history], label="Train")
        ax.plot(epochs, [row[f"valid_{metric}"] * scale for row in history], label="Validation")
        ax.axvline(metadata["best_epoch"], color="gray", linestyle="--", alpha=0.7,
                   label="Best checkpoint")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        if metric == "accuracy":
            ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(fig)

    y_true = np.asarray(test["labels"]) + offset
    y_pred = np.asarray(test["predictions"]) + offset
    pitches = np.arange(offset, offset + num_classes)
    matrix = confusion_matrix(y_true, y_pred, labels=pitches)
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_pitch/predicted_pitch", *pitches])
        writer.writerows([[pitch, *row] for pitch, row in zip(pitches, matrix)])

    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ticks = np.unique(np.r_[np.arange(0, num_classes, max(1, num_classes // 12)), num_classes - 1])
    ax.set_xticks(ticks, pitches[ticks], rotation=45, ha="right")
    ax.set_yticks(ticks, pitches[ticks])
    ax.set(title="Test confusion matrix (sample counts)",
           xlabel="Predicted MIDI pitch", ylabel="True MIDI pitch")
    fig.colorbar(image, ax=ax, label="Number of notes")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Macro average over pitches present in test predictions or true labels.
    observed = np.union1d(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=observed, zero_division=0)
    stats = classification_report(y_true, y_pred, labels=observed,
                                  zero_division=0, output_dict=True)
    metrics = {
        **metadata,
        "test_loss": float(test["loss"]),
        "test_accuracy": float(test["accuracy"]),
        "test_macro_precision": float(stats["macro avg"]["precision"]),
        "test_macro_recall": float(stats["macro avg"]["recall"]),
        "test_macro_f1": float(stats["macro avg"]["f1-score"]),
        "test_weighted_f1": float(stats["weighted avg"]["f1-score"]),
        "test_samples": len(y_true),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    text = (
        f"Probe mode: {metadata['feature_mode']}\n"
        f"Input dimension: {metadata['input_dim']}\n"
        f"Best epoch: {metadata['best_epoch']}\n"
        f"Best validation accuracy: {metadata['best_valid_accuracy']:.2%}\n"
        f"Test accuracy: {test['accuracy']:.2%}\n"
        f"Test loss: {test['loss']:.6f}\n"
        f"Test macro F1: {metrics['test_macro_f1']:.6f}\n"
        f"Test weighted F1: {metrics['test_weighted_f1']:.6f}\n"
        f"Test samples: {len(y_true)}\n\n"
        "Classification report (MIDI pitch; macro average over observed pitches):\n"
        f"{report}\n\nRun details:\n{json.dumps(metadata, indent=2)}\n"
    )
    (output_dir / "metrics.txt").write_text(text, encoding="utf-8")
    return metrics
