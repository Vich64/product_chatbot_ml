"""RAG answer quality and end-to-end routing metrics.

Pure functions (no model / network access) so they are cheap to unit test; the orchestration that
actually calls the classifier, router and RAG pipeline lives in :mod:`evaluate`.

Routing error cost
------------------
Not every routing mistake hurts the user equally, so routes are scored with a cost matrix
(``ROUTING_COSTS``, 0 = ideal, 1 = useless):

* ``info`` question sent to ``retrieval``: the user gets a bare product list and no answer -> 1.0
* ``search`` query sent to ``rag``: products are still shown inside a slower prose answer -> 0.5
* any query sent to ``hybrid`` (low-confidence): both products and advice, extra latency -> 0.2
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

ROUTE_FOR_INTENT: dict[str, str] = {"search": "retrieval", "info": "rag"}

ROUTING_COSTS: dict[tuple[str, str], float] = {
    ("search", "retrieval"): 0.0,
    ("info", "rag"): 0.0,
    ("search", "hybrid"): 0.2,
    ("info", "hybrid"): 0.2,
    ("search", "rag"): 0.5,
    ("info", "retrieval"): 1.0,
}

_BRACKET_CITATION = re.compile(r"\[(\d{1,2})\]")
_PRODUCT_ID = re.compile(r"(?<![\w:])[a-z][a-z_]*:[A-Za-z0-9][A-Za-z0-9_\-]*(?<!-)")


def recall_at_k_expected(retrieved_ids: Sequence[str], expected_ids: Sequence[str], k: int = 5) -> float:
    """Gold-product recall@k, normalized by ``min(|expected|, k)`` so a perfect top-k scores 1.0.

    ``expected_product_ids`` can list more than ``k`` equally good products; plain recall would
    then be capped below 1 even for an ideal ranking.
    """
    expected = set(expected_ids)
    if not expected or k <= 0:
        return 0.0
    hits = len(set(list(retrieved_ids)[:k]) & expected)
    return hits / float(min(len(expected), k))


def hit_at_k(retrieved_ids: Sequence[str], expected_ids: Sequence[str], k: int = 5) -> float:
    """1.0 if at least one gold product appears in the top-k, else 0.0."""
    return 1.0 if set(list(retrieved_ids)[:k]) & set(expected_ids) else 0.0


def latency_summary(latencies_ms: Iterable[float]) -> dict[str, float | None]:
    """p50 / p95 / mean / max latency in milliseconds."""
    arr = np.asarray([float(x) for x in latencies_ms], dtype=float)
    if arr.size == 0:
        return {"p50_ms": None, "p95_ms": None, "mean_ms": None, "max_ms": None}
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def extract_citations(
    answer: str,
    retrieved_ids: Sequence[str],
    known_ids: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Find product citations in an answer.

    Recognizes explicit catalog product ids (e.g. ``amazon:B09F8ZVXJ5``) and numbered ``[n]``
    references to the n-th retrieved product. Returns ``valid`` (points at a retrieved product)
    and ``invalid`` (unknown index or a catalog id that was *not* retrieved = ungrounded).
    """
    text = str(answer or "")
    retrieved = list(retrieved_ids)
    retrieved_set = set(retrieved)
    valid: list[str] = []
    invalid: list[str] = []

    # Whole-token id matching (so "ptc_computer:29" never matches inside "ptc_computer:2954"),
    # restricted to known source prefixes so "Rating:4.5"-style text is ignored.
    sources = {pid.split(":", 1)[0].lower() for pid in set(known_ids) | retrieved_set if ":" in pid}
    for match in _PRODUCT_ID.finditer(text):
        token = match.group(0)
        if token.split(":", 1)[0].lower() not in sources:
            continue
        target = valid if token in retrieved_set else invalid
        if token not in target:
            target.append(token)

    for match in _BRACKET_CITATION.finditer(text):
        n = int(match.group(1))
        if 1 <= n <= len(retrieved):
            pid = retrieved[n - 1]
            if pid not in valid:
                valid.append(pid)
        else:
            invalid.append(f"[{n}]")
    return {"valid": valid, "invalid": invalid}


def summarize_rag_results(
    records: Sequence[Mapping[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """Aggregate per-query RAG records into report metrics.

    Each record needs ``retrieved_ids``, ``expected_ids``, ``grounded``, ``used_fallback``,
    ``citations`` (output of :func:`extract_citations`) and ``latency_ms``.
    """
    n = len(records)
    if n == 0:
        return {"n_queries": 0}
    recall = [recall_at_k_expected(r["retrieved_ids"], r["expected_ids"], k) for r in records]
    hits = [hit_at_k(r["retrieved_ids"], r["expected_ids"], k) for r in records]
    valid = sum(len(r["citations"]["valid"]) for r in records)
    invalid = sum(len(r["citations"]["invalid"]) for r in records)
    cited_answers = sum(1 for r in records if r["citations"]["valid"] or r["citations"]["invalid"])
    gold_cited = sum(
        1 for r in records if set(r["citations"]["valid"]) & set(r["expected_ids"])
    )
    return {
        "n_queries": n,
        f"retrieval_recall@{k}": round(float(np.mean(recall)), 4),
        f"retrieval_hit_rate@{k}": round(float(np.mean(hits)), 4),
        "grounding_pass_rate": round(sum(bool(r["grounded"]) for r in records) / n, 4),
        "fallback_rate": round(sum(bool(r["used_fallback"]) for r in records) / n, 4),
        "citation_rate": round(cited_answers / n, 4),
        "citation_accuracy": round(valid / (valid + invalid), 4) if (valid + invalid) else None,
        "gold_citation_rate": round(gold_cited / n, 4),
        "latency": latency_summary(r["latency_ms"] for r in records),
    }


def routing_cost(true_intent: str, route: str) -> float:
    """Cost of serving a query of ``true_intent`` through ``route`` (see module docstring)."""
    return ROUTING_COSTS.get((true_intent, route), 1.0)


def summarize_routing(records: Sequence[Mapping[str, Any]], k: int = 5) -> dict[str, Any]:
    """End-to-end routing metrics from ``{true_intent, route, latency_ms, product_ids, expected_ids}``."""
    n = len(records)
    if n == 0:
        return {"n_queries": 0}
    costs = [routing_cost(r["true_intent"], r["route"]) for r in records]
    wrong = [r["route"] != ROUTE_FOR_INTENT.get(r["true_intent"]) and r["route"] != "hybrid"
             for r in records]
    route_counts: dict[str, int] = {}
    for r in records:
        route_counts[r["route"]] = route_counts.get(r["route"], 0) + 1
    hits = [hit_at_k(r.get("product_ids", []), r.get("expected_ids", []), k) for r in records]
    return {
        "n_queries": n,
        "routing_error_rate": round(sum(wrong) / n, 4),
        "hybrid_rate": round(route_counts.get("hybrid", 0) / n, 4),
        "mean_routing_cost": round(float(np.mean(costs)), 4),
        "total_routing_cost": round(float(np.sum(costs)), 4),
        "route_counts": route_counts,
        f"end_to_end_hit_rate@{k}": round(float(np.mean(hits)), 4),
        "latency": latency_summary(r["latency_ms"] for r in records),
    }
