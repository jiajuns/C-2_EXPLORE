"""Plot teacher-supervised training history curves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_METRICS = [
    "total",
    "score_ce",
    "score_kl",
    "assignment_acc",
    "top3_acc",
    "weighted_path",
    "weighted_remain",
    "mean_teacher_margin",
]


def _load_history(history: str | Path | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(history, (str, Path)):
        return list(json.loads(Path(history).read_text(encoding="utf-8")))
    return list(history)


def plot_teacher_training_history(
    history: str | Path | Sequence[Mapping[str, Any]],
    output: str | Path,
    *,
    metrics: Sequence[str] | None = None,
) -> Path:
    """Render train/validation curves from teacher trainer history JSON."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _load_history(history)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    metrics = list(metrics or DEFAULT_METRICS)
    epochs = [int(row.get("epoch", idx + 1)) for idx, row in enumerate(rows)]
    if not epochs:
        raise ValueError("No history rows to plot")

    available: list[str] = []
    for metric in metrics:
        if any(metric in (row.get("train") or {}) or metric in (row.get("val") or {}) for row in rows):
            available.append(metric)
    if not available:
        raise ValueError("No requested metrics are present in history")

    cols = 2
    rows_n = (len(available) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(13, max(3.2, rows_n * 3.0)), squeeze=False)
    axes_flat = [ax for row_axes in axes for ax in row_axes]

    for ax, metric in zip(axes_flat, available):
        train_vals = [(row.get("train") or {}).get(metric) for row in rows]
        val_vals = [(row.get("val") or {}).get(metric) for row in rows]
        if any(value is not None for value in train_vals):
            ax.plot(epochs, train_vals, marker="o", linewidth=1.8, label=f"train_{metric}")
        if any(value is not None for value in val_vals):
            ax.plot(epochs, val_vals, marker="s", linewidth=1.8, label=f"val_{metric}")
        ax.set_title(metric)
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    for ax in axes_flat[len(available):]:
        ax.axis("off")

    fig.suptitle("Teacher Training Curves", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
