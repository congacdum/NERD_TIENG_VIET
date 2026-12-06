"""Publication-ready Matplotlib visualizations for NER benchmark evaluation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

def _ensure_headless_backend() -> None:
    """Use non-interactive Agg backend in headless terminal/test runs without overriding Jupyter inline."""
    if "ipykernel" not in sys.modules and not os.environ.get("MPLBACKEND"):
        _backend = matplotlib.get_backend().lower()
        if "inline" not in _backend and "agg" not in _backend:
            matplotlib.use("Agg", force=True)


_ensure_headless_backend()
import matplotlib.pyplot as plt
import numpy as np

from .analysis import ERROR_CATEGORIES


def _finalize_figure(fig: plt.Figure, output_path: str | Path | None) -> plt.Figure:
    fig.tight_layout()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_overall_comparison(
    model_metrics_map: Mapping[str, dict[str, Any]],
    *,
    output_path: str | Path | None = None,
    title: str = "So sánh hiệu năng NER tổng thể (Micro, IOB2 strict)",
) -> plt.Figure:
    """Plot grouped bars for micro Precision, Recall, and F1 across models."""
    models = list(model_metrics_map.keys())
    metric_keys = ("precision", "recall", "f1")
    metric_labels = ("Precision", "Recall", "Micro F1")

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(models)), 4.5))
    for offset_idx, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        values = [model_metrics_map[m]["micro"][key] * 100.0 for m in models]
        bars = ax.bar(x + (offset_idx - 1) * width, values, width=width, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.6,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Điểm số (%)")
    ax.set_ylim(0, 110)
    ax.set_title(title, pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    return _finalize_figure(fig, output_path)


def plot_per_type_f1(
    model_metrics_map: Mapping[str, dict[str, Any]],
    *,
    entity_types: Iterable[str] | None = None,
    output_path: str | Path | None = None,
    title: str = "So sánh F1 theo từng loại thực thể (PhoNER_COVID19)",
) -> plt.Figure:
    """Plot horizontal grouped bars of per-type F1 annotated with gold support."""
    models = list(model_metrics_map.keys())
    if entity_types is None:
        ordered_types = sorted(
            {
                t
                for m in model_metrics_map.values()
                for t in m.get("per_type", {}).keys()
            }
        )
    else:
        ordered_types = list(entity_types)

    first_model = model_metrics_map[models[0]]
    y_labels = [
        f"{entity_type} (n={first_model['per_type'].get(entity_type, {}).get('gold', 0)})"
        for entity_type in ordered_types
    ]

    y = np.arange(len(ordered_types))
    bar_height = min(0.8 / max(len(models), 1), 0.35)

    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.55 * len(ordered_types))))
    center = (len(models) - 1) / 2.0
    for idx, model_name in enumerate(models):
        values = [
            model_metrics_map[model_name]["per_type"].get(t, {}).get("f1", 0.0) * 100.0
            for t in ordered_types
        ]
        positions = y + (idx - center) * bar_height
        bars = ax.barh(positions, values, height=bar_height, label=model_name)
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.8,
                bar.get_y() + bar.get_height() / 2.0,
                f"{value:.1f}%",
                va="center",
                ha="left",
                fontsize=7.5,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Entity F1 (%)")
    ax.set_xlim(0, 114)
    ax.set_title(title, pad=26)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(len(models), 3), frameon=False)
    return _finalize_figure(fig, output_path)


def plot_error_breakdown(
    error_summaries_by_model: Mapping[str, dict[str, Any]],
    *,
    output_path: str | Path | None = None,
    title: str = "Phân bố các nhóm lỗi NER giữa các mô hình",
) -> plt.Figure:
    """Plot grouped counts of NER error categories across models."""
    models = list(error_summaries_by_model.keys())
    labels_vi = {
        "type_error": "Sai loại",
        "boundary_error": "Sai biên",
        "boundary_and_type_error": "Sai biên + loại",
        "false_negative": "Bỏ sót (FN)",
        "false_positive": "Dư thừa (FP)",
    }

    x = np.arange(len(ERROR_CATEGORIES))
    width = min(0.8 / max(len(models), 1), 0.35)
    center = (len(models) - 1) / 2.0

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for idx, model_name in enumerate(models):
        counts = error_summaries_by_model[model_name]["error_counts"]
        values = [counts.get(cat, 0) for cat in ERROR_CATEGORIES]
        bars = ax.bar(x + (idx - center) * width, values, width=width, label=model_name)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + max(1.0, max(values, default=0) * 0.015),
                str(value),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([labels_vi[c] for c in ERROR_CATEGORIES])
    ax.set_ylabel("Số lượng lỗi")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    return _finalize_figure(fig, output_path)
