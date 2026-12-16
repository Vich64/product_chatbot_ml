"""Unit tests for confidence-threshold routing (Member 1)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from catalogsearch import config
from catalogsearch.deployment.rag import GroundedFallbackClient
from catalogsearch.deployment.router import (
    ROUTE_HYBRID,
    ROUTE_RAG,
    ROUTE_RETRIEVAL,
    is_ambiguous,
    merge_hybrid_products,
    route_query,
)
from tests.test_deployment import _sample_retriever


class StubClassifier:
    """Returns a fixed prediction so routing can be tested independently of the model."""

    def __init__(self, label: str, confidence: float) -> None:
        self.label = label
        self.confidence = confidence

    def predict(self, query: str) -> dict[str, Any]:
        other = "info" if self.label == "search" else "search"
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": {self.label: self.confidence, other: round(1 - self.confidence, 4)},
        }


def _route(query: str, classifier: StubClassifier, tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    return asyncio.run(
        route_query(
            query,
            classifier=classifier,
            retriever=_sample_retriever(),
            llm_client=GroundedFallbackClient(),
            log_path=tmp_path / "logs.jsonl",
            **kwargs,
        )
    )


def test_is_ambiguous_uses_confidence_threshold():
    assert config.CONFIDENCE_THRESHOLD == 0.60
    assert is_ambiguous(0.55)
    assert not is_ambiguous(0.60)
    assert not is_ambiguous(0.95)
    assert is_ambiguous(0.75, threshold=0.80)


def test_confident_predictions_keep_single_route(tmp_path: Path):
    search = _route("sony wh-1000xm5", StubClassifier("search", 0.92), tmp_path)
    assert search["route"] == ROUTE_RETRIEVAL
    assert isinstance(search["result"], list)

    info = _route("which laptop is best for programming?", StubClassifier("info", 0.88), tmp_path)
    assert info["route"] == ROUTE_RAG
    assert "answer" in info["result"]


def test_low_confidence_query_gets_hybrid_products_and_advice(tmp_path: Path):
    out = _route("best budget earbuds under $50", StubClassifier("search", 0.55), tmp_path, top_k=3)

    assert out["route"] == ROUTE_HYBRID
    assert out["intent"] == "search"
    assert out["low_confidence"] is True
    assert set(out["intent_probabilities"]) == {"search", "info"}

    result = out["result"]
    assert isinstance(result["answer"], str) and result["answer"]
    assert "grounded" in result
    ids = [p["product_id"] for p in result["retrieved_products"]]
    assert 1 <= len(ids) <= 3
    assert len(ids) == len(set(ids))

    log_line = (tmp_path / "logs.jsonl").read_text().strip().splitlines()[-1]
    assert '"route": "hybrid"' in log_line


def test_threshold_can_be_overridden(tmp_path: Path):
    out = _route("sony wh-1000xm5", StubClassifier("search", 0.92), tmp_path, confidence_threshold=0.95)
    assert out["route"] == ROUTE_HYBRID


def test_merge_hybrid_products_dedupes_and_keeps_rag_first():
    rag = [{"product_id": "a"}, {"product_id": "b"}]
    ir = [{"product_id": "b"}, {"product_id": "c"}, {"product_id": "d"}]
    merged = merge_hybrid_products(rag, ir, limit=3)
    assert [p["product_id"] for p in merged] == ["a", "b", "c"]
