"""IR metrics (nDCG@k, MAP, P@k, R@k, MRR) plus paired significance tests between methods."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from catalogsearch import config


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of top-k retrieved documents that are relevant."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / float(k)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant documents captured within the top-k results."""
    if not relevant or k <= 0:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / float(len(relevant))


def average_precision(retrieved: Sequence[str], relevant: set[str]) -> float:
    """Average Precision (AP) for a single query."""
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / float(rank)
    return precision_sum / float(len(relevant))


def mean_average_precision(
    rankings_by_query: Mapping[str, Sequence[str]],
    relevant_by_query: Mapping[str, set[str]],
) -> float:
    """Mean Average Precision (MAP) across queries."""
    scores = [
        average_precision(rankings_by_query.get(q, []), rel)
        for q, rel in relevant_by_query.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """Reciprocal rank of the first relevant document."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / float(rank)
    return 0.0


def mean_reciprocal_rank(
    rankings_by_query: Mapping[str, Sequence[str]],
    relevant_by_query: Mapping[str, set[str]],
) -> float:
    """Mean Reciprocal Rank (MRR) across queries."""
    scores = [
        reciprocal_rank(rankings_by_query.get(q, []), rel)
        for q, rel in relevant_by_query.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted Cumulative Gain using 2^rel - 1 gain formula."""
    if k <= 0:
        return 0.0
    total = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        gain = (2.0 ** float(rel)) - 1.0
        discount = math.log2(rank + 1.0)
        total += gain / discount
    return total


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance_map: Mapping[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at rank k for graded relevance (0-3)."""
    if k <= 0 or not relevance_map:
        return 0.0
    actual_rels = [float(relevance_map.get(doc_id, 0.0)) for doc_id in retrieved[:k]]
    ideal_rels = sorted((float(v) for v in relevance_map.values() if v > 0), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(actual_rels, k) / idcg


def load_relevance_judgments(
    path: Path = config.RELEVANCE_JUDGMENTS_PATH,
) -> dict[str, dict[str, int]]:
    """Load relevance_judgments.csv into {query: {product_id: relevance_grade}}."""
    df = pd.read_csv(path)
    qrels: dict[str, dict[str, int]] = {}
    for _, row in df.iterrows():
        q = str(row["query"]).strip()
        pid = str(row["product_id"]).strip()
        rel = int(row["relevance"])
        qrels.setdefault(q, {})[pid] = rel
    return qrels


def evaluate_ir_rankings(
    rankings_by_query: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    ks: Sequence[int] = config.IR_EVAL_KS,
    relevance_threshold: float = 1.0,
) -> dict[str, float]:
    """Compute aggregate IR metrics (MAP, MRR, P@k, R@k, nDCG@k) across a set of queries."""
    relevant_sets = {
        q: {pid for pid, rel in rels.items() if rel >= relevance_threshold}
        for q, rels in qrels.items()
    }
    queries = [q for q, rels in relevant_sets.items() if rels]
    if not queries:
        return {"MAP": 0.0, "MRR": 0.0}

    metrics: dict[str, float] = {
        "MAP": round(mean_average_precision(rankings_by_query, relevant_sets), 4),
        "MRR": round(mean_reciprocal_rank(rankings_by_query, relevant_sets), 4),
    }
    for k in ks:
        p_scores = [precision_at_k(rankings_by_query.get(q, []), relevant_sets[q], k) for q in queries]
        r_scores = [recall_at_k(rankings_by_query.get(q, []), relevant_sets[q], k) for q in queries]
        n_scores = [ndcg_at_k(rankings_by_query.get(q, []), qrels[q], k) for q in queries]
        metrics[f"P@{k}"] = round(float(np.mean(p_scores)), 4)
        metrics[f"R@{k}"] = round(float(np.mean(r_scores)), 4)
        metrics[f"nDCG@{k}"] = round(float(np.mean(n_scores)), 4)
    return metrics


def per_query_scores(
    rankings_by_query: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    metric: str = "nDCG@10",
    relevance_threshold: float = 1.0,
) -> dict[str, float]:
    """Score every judged query with one metric (``nDCG@k``, ``P@k``, ``R@k``, ``AP`` or ``RR``).

    Per-query scores are the unit of analysis for paired significance tests.
    """
    name, _, k_str = metric.partition("@")
    k = int(k_str) if k_str else 0
    scores: dict[str, float] = {}
    for q, rels in qrels.items():
        relevant = {pid for pid, rel in rels.items() if rel >= relevance_threshold}
        if not relevant:
            continue
        ranked = rankings_by_query.get(q, [])
        if name == "nDCG":
            scores[q] = ndcg_at_k(ranked, rels, k)
        elif name == "P":
            scores[q] = precision_at_k(ranked, relevant, k)
        elif name == "R":
            scores[q] = recall_at_k(ranked, relevant, k)
        elif name in {"AP", "MAP"}:
            scores[q] = average_precision(ranked, relevant)
        elif name in {"RR", "MRR"}:
            scores[q] = reciprocal_rank(ranked, relevant)
        else:
            raise ValueError(f"Unsupported per-query metric '{metric}'.")
    return scores


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap over queries for mean(B - A).

    Returns the observed mean difference, a percentile confidence interval and a two-sided
    p-value (share of resampled means on the opposite side of zero, doubled).
    """
    a = np.asarray(list(scores_a), dtype=float)
    b = np.asarray(list(scores_b), dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired bootstrap needs two non-empty score lists of equal length.")
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    observed = float(diffs.mean())
    if observed >= 0:
        p_one = float((means <= 0).mean())
    else:
        p_one = float((means >= 0).mean())
    alpha = 1.0 - confidence
    return {
        "mean_diff": round(observed, 4),
        "ci_low": round(float(np.quantile(means, alpha / 2)), 4),
        "ci_high": round(float(np.quantile(means, 1 - alpha / 2)), 4),
        "p_value": round(min(1.0, 2.0 * p_one), 4),
    }


def paired_t_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict[str, float | None]:
    """Paired Student t-test on per-query scores (``scipy.stats.ttest_rel``)."""
    from scipy import stats

    a = np.asarray(list(scores_a), dtype=float)
    b = np.asarray(list(scores_b), dtype=float)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("Paired t-test needs two score lists of equal length >= 2.")
    if np.allclose(a, b):
        return {"t_stat": 0.0, "p_value": 1.0}
    res = stats.ttest_rel(b, a)
    t_stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "t_stat": round(t_stat, 4) if np.isfinite(t_stat) else None,
        "p_value": round(p_val, 4) if np.isfinite(p_val) else None,
    }


def compare_methods_significance(
    per_query_by_method: Mapping[str, Mapping[str, float]],
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Pairwise (A vs. B) paired bootstrap + t-test over the queries every method scored."""
    rows: list[dict[str, Any]] = []
    for method_a, method_b in combinations(list(per_query_by_method), 2):
        sa, sb = per_query_by_method[method_a], per_query_by_method[method_b]
        queries = sorted(set(sa) & set(sb))
        if len(queries) < 2:
            continue
        a = [sa[q] for q in queries]
        b = [sb[q] for q in queries]
        boot = paired_bootstrap_test(a, b, n_resamples=n_resamples, seed=seed)
        ttest = paired_t_test(a, b)
        rows.append(
            {
                "method_a": method_a,
                "method_b": method_b,
                "n_queries": len(queries),
                "mean_a": round(float(np.mean(a)), 4),
                "mean_b": round(float(np.mean(b)), 4),
                "mean_diff_b_minus_a": boot["mean_diff"],
                "bootstrap_ci_low": boot["ci_low"],
                "bootstrap_ci_high": boot["ci_high"],
                "bootstrap_p_value": boot["p_value"],
                "t_stat": ttest["t_stat"],
                "t_test_p_value": ttest["p_value"],
                "significant": bool(
                    boot["p_value"] < alpha
                    and ttest["p_value"] is not None
                    and ttest["p_value"] < alpha
                ),
            }
        )
    return rows
