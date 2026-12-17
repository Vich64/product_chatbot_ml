"""Classification metrics, calibration (Brier / ECE), slice breakdowns, threshold sweeps and plots."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from catalogsearch import config


def compute_classifier_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None = None,
    classes: Sequence[str] | None = None,
    labels: Sequence[str] = config.INTENT_LABELS,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""
    y_true_arr = np.asarray(list(y_true))
    y_pred_arr = np.asarray(list(y_pred))
    label_list = list(labels)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_list)
    roc_auc: float | None = None
    if y_proba is not None and len(np.unique(y_true_arr)) == 2:
        cls_list = list(classes) if classes is not None else sorted(np.unique(y_true_arr))
        if "info" in cls_list:
            pos_idx = cls_list.index("info")
            y_bin = (y_true_arr == "info").astype(int)
            roc_auc = round(float(roc_auc_score(y_bin, y_proba[:, pos_idx])), 4)

    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision_macro": round(float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "f1_search": round(float(f1_score(y_true_arr, y_pred_arr, pos_label="search", zero_division=0)), 4),
        "f1_info": round(float(f1_score(y_true_arr, y_pred_arr, pos_label="info", zero_division=0)), 4),
        "roc_auc": roc_auc,
        "labels": label_list,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true_arr, y_pred_arr, labels=label_list, zero_division=0, output_dict=True
        ),
    }


def positive_class_proba(
    y_proba: np.ndarray,
    classes: Sequence[str],
    positive: str = "info",
) -> np.ndarray:
    """Column of ``y_proba`` holding P(``positive``)."""
    return np.asarray(y_proba, dtype=float)[:, list(classes).index(positive)]


def brier_score(
    y_true: Sequence[str],
    y_proba: np.ndarray,
    classes: Sequence[str],
    positive: str = "info",
) -> float:
    """Binary Brier score (mean squared error of P(positive)); lower is better, 0 is perfect."""
    y_bin = (np.asarray(list(y_true)) == positive).astype(int)
    return round(float(brier_score_loss(y_bin, positive_class_proba(y_proba, classes, positive))), 4)


def reliability_table(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Equal-width confidence bins with mean confidence vs. empirical accuracy per bin."""
    conf = np.clip(np.asarray(list(confidences), dtype=float), 0.0, 1.0)
    correct = (np.asarray(list(y_true)) == np.asarray(list(y_pred))).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-inclusive bins so confidence 1.0 falls in the last bin.
    bin_ids = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        rows.append(
            {
                "bin_lower": round(float(edges[b]), 2),
                "bin_upper": round(float(edges[b + 1]), 2),
                "count": count,
                "mean_confidence": round(float(conf[mask].mean()), 4) if count else None,
                "accuracy": round(float(correct[mask].mean()), 4) if count else None,
            }
        )
    return rows


def expected_calibration_error(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error: sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)| (top-label)."""
    n = len(list(confidences))
    if n == 0:
        return 0.0
    ece = 0.0
    for row in reliability_table(y_true, y_pred, confidences, n_bins=n_bins):
        if row["count"]:
            ece += row["count"] / n * abs(row["accuracy"] - row["mean_confidence"])
    return round(float(ece), 4)


def overconfident_error_rate(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    threshold: float = 0.90,
) -> float:
    """Share of all predictions that are wrong *and* made with confidence >= ``threshold``."""
    y_t, y_p = np.asarray(list(y_true)), np.asarray(list(y_pred))
    conf = np.asarray(list(confidences), dtype=float)
    if len(y_t) == 0:
        return 0.0
    return round(float(((y_t != y_p) & (conf >= threshold)).mean()), 4)


_PRICE_RE = re.compile(r"\$\s*\d|\b(under|below|less than|between|budget|cheap)\b|\d+\s*(dollars|usd)\b")


def query_slices(query: str, intent: str, tags: Sequence[str] = ()) -> list[str]:
    """Slice names a benchmark query belongs to (automatic rules + curated ``tags``)."""
    text = str(query).strip().lower()
    slices = {f"intent:{intent}"}
    if len(text.split()) <= 3:
        slices.add("short")
    if intent == "info" and "?" not in text:
        slices.add("info_no_qmark")
    if intent == "search" and "?" in text:
        slices.add("search_with_qmark")
    if _PRICE_RE.search(text):
        slices.add("price")
    slices.update(str(t) for t in tags if t in {"typo", "conversational", "comparison"})
    return sorted(slices)


def compute_slice_metrics(
    queries: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    tags: Sequence[Sequence[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-slice support, error count and error rate (e.g. short / no-``?`` info / price)."""
    tags = tags if tags is not None else [()] * len(queries)
    buckets: dict[str, list[bool]] = {}
    for q, t, p, tg in zip(queries, y_true, y_pred, tags, strict=True):
        for name in query_slices(q, t, tg):
            buckets.setdefault(name, []).append(t != p)
    return {
        name: {
            "support": len(errs),
            "errors": int(sum(errs)),
            "error_rate": round(sum(errs) / len(errs), 4),
        }
        for name, errs in sorted(buckets.items())
    }


def misclassified_examples(
    queries: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
) -> list[dict[str, Any]]:
    """Misclassified queries sorted by confidence (most confidently wrong first)."""
    rows = [
        {"query": q, "true": t, "pred": p, "confidence": round(float(c), 4)}
        for q, t, p, c in zip(queries, y_true, y_pred, confidences, strict=True)
        if t != p
    ]
    return sorted(rows, key=lambda r: -r["confidence"])


def compute_calibration_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray,
    classes: Sequence[str],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Brier score, ECE, overconfident-error rate and reliability bins in one dict."""
    confidences = np.asarray(y_proba, dtype=float).max(axis=1)
    return {
        "brier_score": brier_score(y_true, y_proba, classes),
        "ece": expected_calibration_error(y_true, y_pred, confidences, n_bins=n_bins),
        "overconfident_error_rate": overconfident_error_rate(y_true, y_pred, confidences),
        "reliability": reliability_table(y_true, y_pred, confidences, n_bins=n_bins),
    }


def probabilities_matrix(
    probabilities: Sequence[Mapping[str, float]],
    classes: Sequence[str],
) -> np.ndarray:
    """Turn ``[{label: p}, ...]`` (``classify_intent`` output) into an (n, n_classes) array."""
    return np.array([[float(p.get(c, 0.0)) for c in classes] for p in probabilities], dtype=float)


def evaluate_confidence_thresholds(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    thresholds: Sequence[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
) -> pd.DataFrame:
    """Measure coverage and selective accuracy/F1 across confidence thresholds."""
    y_t = np.asarray(list(y_true))
    y_p = np.asarray(list(y_pred))
    conf = np.asarray(list(confidences), dtype=float)

    rows: list[dict[str, Any]] = []
    n = max(len(y_t), 1)
    for thr in thresholds:
        mask = conf >= thr
        covered = int(mask.sum())
        if covered == 0:
            acc = np.nan
            f1 = np.nan
        else:
            acc = float(accuracy_score(y_t[mask], y_p[mask]))
            f1 = float(f1_score(y_t[mask], y_p[mask], average="macro", zero_division=0))
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "coverage": round(covered / n, 4),
                "covered_queries": covered,
                "flagged_for_review": int(n - covered),
                "selective_accuracy": round(acc, 4) if not np.isnan(acc) else None,
                "selective_f1_macro": round(f1, 4) if not np.isnan(f1) else None,
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = config.INTENT_LABELS,
    title: str = "Intent Classifier Confusion Matrix",
    ax: Any | None = None,
) -> Any:
    """Plot a seaborn heatmap confusion matrix for intent predictions."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    label_list = list(labels)
    cm = confusion_matrix(list(y_true), list(y_pred), labels=label_list)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_list,
        yticklabels=label_list,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("True Intent")
    ax.set_title(title)
    return ax
