"""ML-driven query router dispatching queries to classical IR or the RAG chatbot."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from catalogsearch import config
from catalogsearch.deployment.predict import IntentClassifierService, classify_intent
from catalogsearch.deployment.rag import BaseLLMClient, generate_answer
from catalogsearch.deployment.retrieval import ProductRetriever
from catalogsearch.monitoring.query_logger import log_query_event


ROUTE_RETRIEVAL = "retrieval"
ROUTE_RAG = "rag"
ROUTE_HYBRID = "hybrid"


def is_ambiguous(confidence: float, threshold: float = config.CONFIDENCE_THRESHOLD) -> bool:
    """True when the classifier is not confident enough to commit to a single route."""
    return float(confidence) < float(threshold)


def merge_hybrid_products(
    rag_products: list[dict[str, Any]],
    search_products: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """RAG-cited products first (so citations stay valid), then unseen IR hits, capped at ``limit``."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for product in [*rag_products, *search_products]:
        pid = str(product.get("product_id", ""))
        if pid in seen:
            continue
        seen.add(pid)
        merged.append(product)
        if len(merged) >= limit:
            break
    return merged


def _run_retrieval(
    query: str,
    method: str,
    top_k: int,
    category: str | None,
    max_price: float | None,
    retriever: ProductRetriever | None,
) -> list[dict[str, Any]]:
    if retriever is None:
        from catalogsearch.deployment.retrieval import get_retriever

        retriever = get_retriever()
    return retriever.retrieve(
        query=query,
        method=method,
        top_k=top_k,
        category=category,
        max_price=max_price,
    )


async def route_query(
    query: str,
    session_id: str = "default",
    method: str = config.DEFAULT_RETRIEVAL_METHOD,
    top_k: int = config.DEFAULT_TOP_K,
    category: str | None = None,
    max_price: float | None = None,
    history: list[dict[str, str]] | None = None,
    classifier: IntentClassifierService | None = None,
    retriever: ProductRetriever | None = None,
    llm_client: BaseLLMClient | None = None,
    log_path: Path | None = config.QUERY_LOG_PATH,
    confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Module contract:
    1. classify_intent(query)
    2. if confidence < confidence_threshold: route 'hybrid' -> retrieve() AND generate_answer()
    3. elif label == 'search': call retrieve()
    4. elif label == 'info': call generate_answer()
    5. Return {'intent', 'confidence', 'intent_probabilities', 'low_confidence', 'route', 'latency_ms', 'result'}

    The hybrid result has the RAG shape ({'answer', 'retrieved_products', 'grounded', ...}) with
    the top ranked IR products merged into ``retrieved_products``.
    """
    t0 = time.perf_counter()
    prediction = classifier.predict(query) if classifier is not None else classify_intent(query)
    intent = prediction["label"]
    confidence = float(prediction["confidence"])
    rag_k = min(top_k, config.RAG_TOP_K)

    if is_ambiguous(confidence, confidence_threshold):
        search_products = _run_retrieval(query, method, top_k, category, max_price, retriever)
        rag_result = await generate_answer(
            query=query,
            history=history,
            top_k=rag_k,
            retriever=retriever,
            llm_client=llm_client,
        )
        result: Any = {
            **rag_result,
            "retrieved_products": merge_hybrid_products(
                rag_result.get("retrieved_products", []), search_products, limit=top_k
            ),
        }
        route_name = ROUTE_HYBRID
    elif intent == "search":
        result = _run_retrieval(query, method, top_k, category, max_price, retriever)
        route_name = ROUTE_RETRIEVAL
    else:
        result = await generate_answer(
            query=query,
            history=history,
            top_k=rag_k,
            retriever=retriever,
            llm_client=llm_client,
        )
        route_name = ROUTE_RAG

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    low_confidence = confidence < config.LOW_CONFIDENCE_THRESHOLD

    if log_path is not None:
        log_query_event(
            query=query,
            intent=intent,
            confidence=confidence,
            latency_ms=latency_ms,
            session_id=session_id,
            route=route_name,
            log_path=log_path,
        )

    return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "intent_probabilities": prediction.get("probabilities"),
        "low_confidence": low_confidence,
        "route": route_name,
        "latency_ms": latency_ms,
        "result": result,
    }
