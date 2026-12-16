"""Monitor intent-mix drift, confidence decay, statistical shifts, and retrain gating."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from catalogsearch import config
from catalogsearch.monitoring.query_logger import load_query_logs

logger = logging.getLogger(__name__)

DRIFT_DETECTED_EXIT_CODE: int = 2
PSI_BINS: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)


def _as_valid_ratio(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num) or not (0.0 <= num <= 1.0):
        return None
    return num


def load_baseline_from_model_metadata(
    model_meta_path: Path = config.LATEST_MODEL_POINTER,
) -> dict[str, Any]:
    """Read baseline search ratio and confidence metrics dynamically from models/latest.json."""
    baseline: dict[str, Any] = {
        "source": "config_defaults",
        "model_file": None,
        "model_name": None,
        "created_at_utc": None,
        "search_ratio": config.BASELINE_SEARCH_RATIO,
        "search_ratio_source": "config_default",
        "mean_confidence": config.BASELINE_MEAN_CONFIDENCE,
        "mean_confidence_source": "config_default",
        "confidence_samples": None,
    }

    if not model_meta_path.exists():
        return baseline

    try:
        meta = json.loads(model_meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not parse model metadata at %s (%s); using config defaults.", model_meta_path, exc)
        return baseline

    if not isinstance(meta, dict):
        return baseline

    baseline["source"] = str(model_meta_path.name)
    baseline["model_file"] = meta.get("model_file")
    baseline["model_name"] = meta.get("model_name")
    baseline["created_at_utc"] = meta.get("created_at_utc")

    metrics = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else {}
    held_out = metrics.get("held_out_test") if isinstance(metrics.get("held_out_test"), dict) else {}
    explicit_baseline = meta.get("baseline") if isinstance(meta.get("baseline"), dict) else {}
    calibration = metrics.get("calibration") if isinstance(metrics.get("calibration"), dict) else {}
    class_dist = metrics.get("class_distribution") if isinstance(metrics.get("class_distribution"), dict) else {}

    # 1. Baseline search_ratio: explicit field first, else derived from held_out_test confusion matrix
    search_ratio_candidates = (
        explicit_baseline.get("search_ratio"),
        metrics.get("baseline_search_ratio"),
        metrics.get("search_ratio"),
        held_out.get("search_ratio"),
        class_dist.get("search"),
    )
    resolved_sr: float | None = None
    for candidate in search_ratio_candidates:
        resolved_sr = _as_valid_ratio(candidate)
        if resolved_sr is not None:
            break

    if resolved_sr is None:
        cm = held_out.get("confusion_matrix")
        labels = held_out.get("labels") or meta.get("classes")
        if isinstance(cm, list) and isinstance(labels, list) and "search" in labels:
            search_idx = labels.index("search")
            if search_idx < len(cm) and all(isinstance(row, list) for row in cm):
                row_sums = [sum(float(v) for v in row) for row in cm]
                total = sum(row_sums)
                if total > 0:
                    resolved_sr = row_sums[search_idx] / total

    if resolved_sr is not None:
        baseline["search_ratio"] = round(resolved_sr, 4)
        baseline["search_ratio_source"] = "model_metadata"

    # 2. Optional saved empirical confidence samples from model evaluation/training
    samples_candidates = (
        explicit_baseline.get("confidence_samples"),
        metrics.get("confidence_samples"),
        held_out.get("confidence_samples"),
        calibration.get("confidence_samples"),
    )
    for raw_samples in samples_candidates:
        if isinstance(raw_samples, list) and raw_samples:
            parsed = [_as_valid_ratio(x) for x in raw_samples]
            clean_samples = [x for x in parsed if x is not None]
            if clean_samples:
                baseline["confidence_samples"] = clean_samples
                break

    # 3. Baseline mean_confidence: explicit field first, else mean of saved confidence samples
    mean_conf_candidates = (
        explicit_baseline.get("mean_confidence"),
        metrics.get("baseline_mean_confidence"),
        metrics.get("mean_confidence"),
        held_out.get("mean_confidence"),
        calibration.get("mean_confidence"),
    )
    resolved_mc: float | None = None
    for candidate in mean_conf_candidates:
        resolved_mc = _as_valid_ratio(candidate)
        if resolved_mc is not None:
            break

    if resolved_mc is None and baseline["confidence_samples"]:
        resolved_mc = float(np.mean(baseline["confidence_samples"]))

    if resolved_mc is not None:
        baseline["mean_confidence"] = round(resolved_mc, 4)
        baseline["mean_confidence_source"] = "model_metadata"

    return baseline


def filter_demo_sessions(
    logs_df: pd.DataFrame,
    exclude_session_prefixes: Sequence[str] = config.DRIFT_EXCLUDED_SESSION_PREFIXES,
) -> tuple[pd.DataFrame, int]:
    """Exclude synthetic/demo session rows so seed logs do not dilute production drift."""
    if logs_df.empty or not exclude_session_prefixes or "session_id" not in logs_df.columns:
        return logs_df.copy(), 0

    prefixes = tuple(str(p) for p in exclude_session_prefixes if p)
    if not prefixes:
        return logs_df.copy(), 0

    session_series = logs_df["session_id"].fillna("").astype(str)
    is_demo = session_series.str.startswith(prefixes)
    excluded_count = int(is_demo.sum())
    return logs_df.loc[~is_demo].copy(), excluded_count


def select_drift_window(
    logs_df: pd.DataFrame,
    *,
    window_days: int | None = config.DRIFT_WINDOW_DAYS,
    max_queries: int | None = config.DRIFT_WINDOW_MAX_QUERIES,
    exclude_session_prefixes: Sequence[str] = config.DRIFT_EXCLUDED_SESSION_PREFIXES,
    reference_time: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Slice recent logs using a sliding time/count window after removing demo sessions.

    Returns `(window_df, prior_df, window_metadata)` where `prior_df` holds earlier
    non-demo rows outside the active window (usable as an empirical reference sample).
    """
    raw_total = int(len(logs_df))
    filtered, excluded_demo = filter_demo_sessions(logs_df, exclude_session_prefixes=exclude_session_prefixes)

    meta: dict[str, Any] = {
        "window_days": window_days,
        "max_queries": max_queries,
        "excluded_session_prefixes": list(exclude_session_prefixes),
        "total_raw_logs": raw_total,
        "excluded_demo_rows": excluded_demo,
        "non_demo_logs": int(len(filtered)),
        "window_sample_count": 0,
        "prior_sample_count": 0,
        "window_start_utc": None,
        "window_end_utc": None,
    }

    if filtered.empty:
        return filtered.reset_index(drop=True), filtered.iloc[0:0].copy(), meta

    work = filtered.copy()
    has_timestamps = "timestamp" in work.columns
    if has_timestamps:
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
        work = work.sort_values("timestamp", ascending=True, kind="mergesort")

    prior_parts: list[pd.DataFrame] = []
    in_window = work

    if window_days is not None and window_days > 0 and has_timestamps:
        valid_ts = work["timestamp"].dropna()
        if not valid_ts.empty:
            if reference_time is not None:
                anchor = pd.Timestamp(reference_time)
                anchor = anchor.tz_localize("UTC") if anchor.tzinfo is None else anchor.tz_convert("UTC")
            else:
                anchor = valid_ts.max()
            cutoff = anchor - pd.Timedelta(days=int(window_days))
            in_mask = work["timestamp"] >= cutoff
            prior_mask = work["timestamp"] < cutoff
            if prior_mask.any():
                prior_parts.append(work.loc[prior_mask])
            in_window = work.loc[in_mask]

    if max_queries is not None and max_queries > 0 and len(in_window) > int(max_queries):
        overflow = len(in_window) - int(max_queries)
        prior_parts.append(in_window.iloc[:overflow])
        in_window = in_window.iloc[overflow:]

    prior_df = (
        pd.concat(prior_parts, ignore_index=True)
        if prior_parts
        else work.iloc[0:0].copy().reset_index(drop=True)
    )
    window_df = in_window.reset_index(drop=True)

    meta["window_sample_count"] = int(len(window_df))
    meta["prior_sample_count"] = int(len(prior_df))
    if has_timestamps and not window_df.empty:
        ts_valid = window_df["timestamp"].dropna()
        if not ts_valid.empty:
            meta["window_start_utc"] = ts_valid.min().isoformat()
            meta["window_end_utc"] = ts_valid.max().isoformat()

    return window_df, prior_df, meta


def compute_psi(
    expected: Sequence[float] | np.ndarray,
    actual: Sequence[float] | np.ndarray,
    bins: Sequence[float] = PSI_BINS,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between expected and actual distributions."""
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]
    if exp_arr.size == 0 or act_arr.size == 0:
        return 0.0

    exp_counts, _ = np.histogram(exp_arr, bins=bins)
    act_counts, _ = np.histogram(act_arr, bins=bins)

    exp_props = exp_counts.astype(np.float64) / max(exp_counts.sum(), 1.0)
    act_props = act_counts.astype(np.float64) / max(act_counts.sum(), 1.0)

    exp_props = np.clip(exp_props, eps, None)
    act_props = np.clip(act_props, eps, None)
    exp_props /= exp_props.sum()
    act_props /= act_props.sum()

    psi_val = float(np.sum((act_props - exp_props) * np.log(act_props / exp_props)))
    return round(max(psi_val, 0.0), 4)


def _parametric_confidence_reference(mean_confidence: float, size: int = 200) -> np.ndarray:
    """Deterministic Beta quantile reference on [0.5, 1.0] centered at `mean_confidence`."""
    mu_unit = min(max((float(mean_confidence) - 0.5) / 0.5, 0.05), 0.95)
    concentration = 10.0
    a = mu_unit * concentration
    b = (1.0 - mu_unit) * concentration
    quantiles = np.linspace(0.01, 0.99, size)
    return 0.5 + 0.5 * stats.beta.ppf(quantiles, a, b)


def run_confidence_drift_tests(
    actual_confidences: Sequence[float] | np.ndarray,
    *,
    baseline_mean_confidence: float,
    reference_confidences: Sequence[float] | np.ndarray | None = None,
    reference_source: str = "parametric_baseline",
    alpha: float = config.DRIFT_STATISTICAL_ALPHA,
    psi_threshold: float = config.DRIFT_PSI_THRESHOLD,
) -> dict[str, Any]:
    """Run two-sample Kolmogorov-Smirnov test and PSI on confidence distributions."""
    actual = np.asarray(actual_confidences, dtype=np.float64)
    actual = actual[np.isfinite(actual)]

    is_empirical = reference_confidences is not None and len(reference_confidences) >= 2
    if is_empirical:
        expected = np.asarray(reference_confidences, dtype=np.float64)
        expected = expected[np.isfinite(expected)]
        alternative = "two-sided"
    else:
        expected = _parametric_confidence_reference(baseline_mean_confidence)
        # One-sided test: H1 is F_actual(x) > F_expected(x), i.e., actual confidences shifted lower
        alternative = "greater"
        reference_source = "parametric_baseline"

    ks_result = stats.ks_2samp(actual, expected, alternative=alternative)
    ks_stat = round(float(ks_result.statistic), 4)
    ks_pval = round(float(ks_result.pvalue), 6)

    psi_val = compute_psi(expected, actual)
    if psi_val >= psi_threshold:
        psi_severity = "significant"
    elif psi_val >= psi_threshold * 0.5:
        psi_severity = "moderate"
    else:
        psi_severity = "none"

    actual_mean = float(np.mean(actual)) if actual.size > 0 else baseline_mean_confidence
    if is_empirical:
        ks_significant = bool(ks_pval < alpha)
        psi_significant = bool(psi_val >= psi_threshold)
    else:
        # Against a parametric prior, only alarm when confidence actually declined
        degraded = actual_mean < baseline_mean_confidence
        ks_significant = bool(degraded and ks_pval < alpha)
        psi_significant = bool(degraded and psi_val >= psi_threshold)

    return {
        "ks": {
            "statistic": ks_stat,
            "p_value": ks_pval,
            "alternative": alternative,
            "reference_source": reference_source,
            "significant": ks_significant,
        },
        "psi": {
            "value": psi_val,
            "threshold": round(float(psi_threshold), 4),
            "severity": psi_severity,
            "reference_source": reference_source,
            "significant": psi_significant,
        },
    }


def run_intent_proportion_tests(
    search_count: int,
    total: int,
    baseline_search_ratio: float,
    *,
    alpha: float = config.DRIFT_STATISTICAL_ALPHA,
) -> dict[str, Any]:
    """Run exact two-sided Binomial test and Pearson Chi-squared goodness-of-fit test."""
    p0 = min(max(float(baseline_search_ratio), 1e-6), 1.0 - 1e-6)
    info_count = max(int(total) - int(search_count), 0)

    binom_res = stats.binomtest(int(search_count), n=int(total), p=p0, alternative="two-sided")
    binom_pval = round(float(binom_res.pvalue), 6)

    exp_search = float(total) * p0
    exp_info = float(total) * (1.0 - p0)
    chi2_res = stats.chisquare(f_obs=[int(search_count), info_count], f_exp=[exp_search, exp_info])
    chi2_stat = round(float(chi2_res.statistic), 4)
    chi2_pval = round(float(chi2_res.pvalue), 6)
    valid_expected = bool(min(exp_search, exp_info) >= 5.0)

    return {
        "binomial": {
            "observed_search": int(search_count),
            "total": int(total),
            "expected_ratio": round(p0, 4),
            "p_value": binom_pval,
            "significant": bool(binom_pval < alpha),
        },
        "chi_square": {
            "statistic": chi2_stat,
            "p_value": chi2_pval,
            "valid_expected_counts": valid_expected,
            "significant": bool(valid_expected and chi2_pval < alpha),
        },
    }


def flag_low_confidence_queries(
    logs_df: pd.DataFrame,
    threshold: float = config.LOW_CONFIDENCE_THRESHOLD,
    *,
    exclude_session_prefixes: Sequence[str] = (),
) -> pd.DataFrame:
    """Return unique low-confidence queries sorted from lowest to highest confidence."""
    cols = ["timestamp", "query", "intent", "confidence", "session_id"]
    if logs_df.empty:
        return pd.DataFrame(columns=cols)

    work = logs_df
    if exclude_session_prefixes:
        work, _ = filter_demo_sessions(work, exclude_session_prefixes=exclude_session_prefixes)
    if work.empty:
        return pd.DataFrame(columns=cols)

    flagged = work[work["confidence"] < threshold].copy()
    if flagged.empty:
        return flagged[[c for c in cols if c in flagged.columns]]

    return (
        flagged.sort_values("confidence", ascending=True)
        .drop_duplicates(subset=["query"], keep="first")
        .reset_index(drop=True)
    )


def intent_distribution_over_time(
    logs_df: pd.DataFrame,
    freq: str = "D",
) -> pd.DataFrame:
    """Aggregate query counts and mean confidence by time bucket and intent."""
    cols = ["bucket", "search", "info", "total", "search_ratio", "mean_confidence"]
    if logs_df.empty:
        return pd.DataFrame(columns=cols)

    work = logs_df.dropna(subset=["timestamp"]).copy()
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp"])
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["bucket"] = work["timestamp"].dt.tz_convert("UTC").dt.floor(freq)
    pivot = (
        work.groupby(["bucket", "intent"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(config.INTENT_LABELS), fill_value=0)
    )
    pivot["total"] = pivot["search"] + pivot["info"]
    pivot["search_ratio"] = (pivot["search"] / pivot["total"].clip(lower=1)).round(4)
    pivot["mean_confidence"] = work.groupby("bucket")["confidence"].mean().round(4)
    return pivot.reset_index()


def detect_drift(
    logs_df: pd.DataFrame,
    baseline_search_ratio: float | None = None,
    baseline_mean_confidence: float | None = None,
    intent_shift_threshold: float = config.DRIFT_INTENT_SHIFT_THRESHOLD,
    confidence_drop_threshold: float = config.DRIFT_CONFIDENCE_DROP_THRESHOLD,
    low_conf_rate_threshold: float = config.DRIFT_LOW_CONFIDENCE_RATE_THRESHOLD,
    min_samples: int = config.MIN_LOGS_FOR_DRIFT,
    *,
    window_days: int | None = config.DRIFT_WINDOW_DAYS,
    max_queries: int | None = config.DRIFT_WINDOW_MAX_QUERIES,
    exclude_session_prefixes: Sequence[str] = config.DRIFT_EXCLUDED_SESSION_PREFIXES,
    reference_time: datetime | None = None,
    model_meta_path: Path = config.LATEST_MODEL_POINTER,
    reference_confidences: Sequence[float] | None = None,
    alpha: float = config.DRIFT_STATISTICAL_ALPHA,
    psi_threshold: float = config.DRIFT_PSI_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate intent-mix and confidence drift over a sliding production window.

    Features:
    - Excludes synthetic `demo-session-*` rows by default.
    - Evaluates a sliding window (`window_days` and `max_queries`).
    - Reads dynamic baseline metrics from `models/latest.json` when not overridden.
    - Runs statistical tests: Binomial + Chi-squared for intent proportions,
      two-sample KS test + PSI for confidence distribution.
    """
    model_baseline = load_baseline_from_model_metadata(model_meta_path=model_meta_path)

    eff_search_ratio = (
        float(baseline_search_ratio)
        if baseline_search_ratio is not None
        else float(model_baseline["search_ratio"])
    )
    eff_mean_confidence = (
        float(baseline_mean_confidence)
        if baseline_mean_confidence is not None
        else float(model_baseline["mean_confidence"])
    )

    baseline_info = {
        "source": "explicit_override"
        if (baseline_search_ratio is not None and baseline_mean_confidence is not None)
        else model_baseline["source"],
        "model_file": model_baseline["model_file"],
        "model_name": model_baseline["model_name"],
        "search_ratio": round(eff_search_ratio, 4),
        "mean_confidence": round(eff_mean_confidence, 4),
    }

    window_df, prior_df, window_meta = select_drift_window(
        logs_df,
        window_days=window_days,
        max_queries=max_queries,
        exclude_session_prefixes=exclude_session_prefixes,
        reference_time=reference_time,
    )

    total = int(len(window_df))
    if total < min_samples:
        return {
            "status": "insufficient_data",
            "drift_detected": False,
            "retrain_recommended": False,
            "sample_count": total,
            "reasons": [
                f"Need at least {min_samples} non-demo queries in the active window to evaluate drift (have {total})."
            ],
            "metrics": {},
            "statistical_tests": {},
            "window": window_meta,
            "baseline": baseline_info,
        }

    search_count = int((window_df["intent"] == "search").sum())
    search_ratio = float(search_count / total)
    confidences = pd.to_numeric(window_df["confidence"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    mean_confidence = float(np.mean(confidences)) if confidences.size > 0 else 0.0
    low_conf_rate = float((confidences < config.LOW_CONFIDENCE_THRESHOLD).mean()) if confidences.size > 0 else 0.0

    intent_shift = abs(search_ratio - eff_search_ratio)
    confidence_drop = eff_mean_confidence - mean_confidence

    # Resolve empirical reference confidences in priority order:
    # 1) explicit caller reference -> 2) model metadata samples -> 3) prior historical window -> 4) parametric baseline
    ref_confs: Sequence[float] | np.ndarray | None = None
    ref_source = "parametric_baseline"
    if reference_confidences is not None and len(reference_confidences) >= 2:
        ref_confs = reference_confidences
        ref_source = "explicit_reference"
    elif model_baseline.get("confidence_samples") and len(model_baseline["confidence_samples"]) >= 2:
        ref_confs = model_baseline["confidence_samples"]
        ref_source = "model_metadata"
    elif len(prior_df) >= min_samples and "confidence" in prior_df.columns:
        prior_confs = pd.to_numeric(prior_df["confidence"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if prior_confs.size >= min_samples:
            ref_confs = prior_confs
            ref_source = "prior_window"

    intent_tests = run_intent_proportion_tests(
        search_count=search_count,
        total=total,
        baseline_search_ratio=eff_search_ratio,
        alpha=alpha,
    )
    conf_tests = run_confidence_drift_tests(
        actual_confidences=confidences,
        baseline_mean_confidence=eff_mean_confidence,
        reference_confidences=ref_confs,
        reference_source=ref_source,
        alpha=alpha,
        psi_threshold=psi_threshold,
    )

    reasons: list[str] = []
    if intent_shift > intent_shift_threshold:
        reasons.append(
            f"Intent mix shifted by {intent_shift:.2%} "
            f"(search_ratio={search_ratio:.2%} vs baseline={eff_search_ratio:.2%})."
        )
    if intent_tests["binomial"]["significant"]:
        reasons.append(
            f"Intent proportion shift is statistically significant "
            f"(binomial p={intent_tests['binomial']['p_value']:.4f} < {alpha}, "
            f"chi2={intent_tests['chi_square']['statistic']:.3f}, "
            f"chi2 p={intent_tests['chi_square']['p_value']:.4f})."
        )
    if confidence_drop > confidence_drop_threshold:
        reasons.append(
            f"Mean confidence dropped by {confidence_drop:.3f} "
            f"(current={mean_confidence:.3f} vs baseline={eff_mean_confidence:.3f})."
        )
    if low_conf_rate > low_conf_rate_threshold:
        reasons.append(
            f"Low-confidence query rate is {low_conf_rate:.2%} "
            f"(exceeds threshold {low_conf_rate_threshold:.2%})."
        )
    if conf_tests["ks"]["significant"]:
        reasons.append(
            f"Confidence distribution shifted significantly on KS test "
            f"(D={conf_tests['ks']['statistic']:.3f}, p={conf_tests['ks']['p_value']:.4f} < {alpha}, "
            f"ref={conf_tests['ks']['reference_source']})."
        )
    if conf_tests["psi"]["significant"]:
        reasons.append(
            f"Confidence PSI={conf_tests['psi']['value']:.3f} reached/exceeded "
            f"threshold {psi_threshold:.2f} (ref={conf_tests['psi']['reference_source']})."
        )

    drift_detected = len(reasons) > 0
    return {
        "status": "drift_detected" if drift_detected else "healthy",
        "drift_detected": drift_detected,
        "retrain_recommended": drift_detected,
        "sample_count": total,
        "reasons": reasons or ["No statistically significant drift detected."],
        "metrics": {
            "search_ratio": round(search_ratio, 4),
            "baseline_search_ratio": round(eff_search_ratio, 4),
            "intent_shift": round(intent_shift, 4),
            "mean_confidence": round(mean_confidence, 4),
            "baseline_mean_confidence": round(eff_mean_confidence, 4),
            "confidence_drop": round(confidence_drop, 4),
            "low_confidence_rate": round(low_conf_rate, 4),
            "confidence_psi": conf_tests["psi"]["value"],
            "confidence_ks_pvalue": conf_tests["ks"]["p_value"],
            "intent_binomial_pvalue": intent_tests["binomial"]["p_value"],
            "intent_chi2_pvalue": intent_tests["chi_square"]["p_value"],
        },
        "statistical_tests": {
            "alpha": round(float(alpha), 4),
            "intent_binomial": intent_tests["binomial"],
            "intent_chi_square": intent_tests["chi_square"],
            "confidence_ks": conf_tests["ks"],
            "confidence_psi": conf_tests["psi"],
        },
        "window": window_meta,
        "baseline": baseline_info,
    }


def main(argv: list[str] | None = None) -> int:
    """Automated retrain-gating CLI check over sliding-window query logs."""
    parser = argparse.ArgumentParser(
        description="Run sliding-window statistical drift detection and retrain gating."
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=config.QUERY_LOG_PATH,
        help="Path to JSONL query logs (ignored if PostgreSQL DATABASE_URL is active for default path).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Optional PostgreSQL DSN override (pass empty string '' to force local JSONL).",
    )
    parser.add_argument(
        "--model-meta",
        type=Path,
        default=config.LATEST_MODEL_POINTER,
        help="Path to models/latest.json for dynamic baseline metrics.",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        default=config.DRIFT_WINDOW_DAYS,
        help="Sliding window length in days (<=0 disables time cutoff).",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=config.DRIFT_WINDOW_MAX_QUERIES,
        help="Maximum most-recent queries evaluated in the sliding window (<=0 disables cap).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=config.MIN_LOGS_FOR_DRIFT,
        help="Minimum samples required in the window before flagging drift.",
    )
    parser.add_argument(
        "--include-demo",
        action="store_true",
        help="Include demo-session-* rows instead of filtering them out.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=config.DRIFT_STATISTICAL_ALPHA,
        help="Statistical significance threshold (p-value alpha).",
    )
    parser.add_argument(
        "--psi-threshold",
        type=float,
        default=config.DRIFT_PSI_THRESHOLD,
        help="Population Stability Index (PSI) threshold for confidence drift.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit the full drift report as JSON.",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help=f"Exit with code {DRIFT_DETECTED_EXIT_CODE} when drift is detected and retraining is recommended.",
    )
    args = parser.parse_args(argv)

    logs_df = load_query_logs(log_path=args.log_path, database_url=args.database_url)
    report = detect_drift(
        logs_df,
        min_samples=args.min_samples,
        window_days=args.window_days if args.window_days > 0 else None,
        max_queries=args.max_queries if args.max_queries > 0 else None,
        exclude_session_prefixes=() if args.include_demo else config.DRIFT_EXCLUDED_SESSION_PREFIXES,
        model_meta_path=args.model_meta,
        alpha=args.alpha,
        psi_threshold=args.psi_threshold,
    )

    if args.output_json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(f"Drift Status:        {report['status']}")
        print(f"Retrain Recommended: {report['retrain_recommended']}")
        print(
            f"Window Samples:      {report['sample_count']} "
            f"(raw={report['window']['total_raw_logs']}, "
            f"excluded_demo={report['window']['excluded_demo_rows']})"
        )
        print(
            f"Baseline Source:     {report['baseline']['source']} "
            f"(model={report['baseline'].get('model_file')})"
        )
        if report["metrics"]:
            print("Metrics:")
            for key, val in report["metrics"].items():
                print(f"  {key}: {val}")
        print("Reasons:")
        for reason in report["reasons"]:
            print(f"  - {reason}")

    if args.fail_on_drift and report["retrain_recommended"]:
        return DRIFT_DETECTED_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
