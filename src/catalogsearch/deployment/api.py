"""CatalogSearch ML Backend API (FastAPI) designed to serve a separate frontend repo."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import math
import re
import secrets
import threading
import time
from typing import Any, AsyncIterator, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from catalogsearch import __version__, config
from catalogsearch.data_collection.label_queries import add_labeled_query
from catalogsearch.deployment.predict import classify_intent, get_classifier_service
from catalogsearch.deployment import rag as rag_mod
from catalogsearch.deployment.rag import generate_answer
from catalogsearch.deployment.retrieval import get_retriever
from catalogsearch.deployment.router import route_query
from catalogsearch.monitoring.drift import detect_drift, flag_low_confidence_queries
from catalogsearch.monitoring.query_logger import (
    close_db_pools,
    ensure_monitoring_tables,
    load_query_logs,
    save_feedback_label,
    summarize_query_logs,
)

logger = logging.getLogger(__name__)

INTERNAL_SERVER_ERROR_DETAIL = "An internal server error occurred. Please try again later."
_TOKEN_CHUNK_RE = re.compile(r"\S+\s*")


# ---------------------------------------------------------------------------
# Request & Response Schemas (auto-exported to /openapi.json for frontend codegen)
# ---------------------------------------------------------------------------
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ProductItem(BaseModel):
    product_id: str
    title: str
    brand: str = "Unknown"
    category: str = "other"
    price: float | None = None
    rating: float | None = None
    source: str = ""
    description: str = ""
    specs: dict[str, Any] = Field(default_factory=dict)
    image_url: str = ""
    source_url: str = ""
    score: float | None = None
    retrieval_method: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    model_loaded: bool
    catalog_size: int


class ClassifyRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User query text to classify.")


class ClassifyResponse(BaseModel):
    query: str
    label: Literal["search", "info"]
    confidence: float
    low_confidence: bool
    model_file: str | None = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User search query or informational question.")
    session_id: str = Field(default="default", description="Client session identifier.")
    method: Literal["tfidf", "bm25", "dense", "hybrid"] = Field(
        default=config.DEFAULT_RETRIEVAL_METHOD,
        description="IR ranking method when routed to product search.",
    )
    top_k: int = Field(default=config.DEFAULT_TOP_K, ge=1, le=50)
    category: str | None = Field(default=None, description="Optional canonical category filter.")
    max_price: float | None = Field(default=None, gt=0, description="Optional maximum price in USD.")
    history: list[ChatTurn] | None = Field(default=None, description="Optional chat history for RAG.")


class ChatResponse(BaseModel):
    answer: str
    retrieved_products: list[ProductItem]
    grounded: bool


class QueryResponse(BaseModel):
    intent: Literal["search", "info"]
    confidence: float
    low_confidence: bool
    route: Literal["retrieval", "rag"]
    latency_ms: float
    result: list[ProductItem] | ChatResponse


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    method: Literal["tfidf", "bm25", "dense", "hybrid"] = Field(
        default=config.DEFAULT_RETRIEVAL_METHOD
    )
    top_k: int = Field(default=config.DEFAULT_TOP_K, ge=1, le=50)
    category: str | None = Field(default=None)
    max_price: float | None = Field(default=None, gt=0)


class SearchResponse(BaseModel):
    query: str
    method: Literal["tfidf", "bm25", "dense", "hybrid"]
    count: int
    results: list[ProductItem]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    history: list[ChatTurn] | None = Field(default=None)
    top_k: int = Field(default=config.RAG_TOP_K, ge=1, le=20)


class ProductListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: list[ProductItem]


class CategoryFacet(BaseModel):
    category: str
    count: int
    is_target: bool
    min_price: float | None = None
    max_price: float | None = None


class CategoriesResponse(BaseModel):
    total_products: int
    categories: list[CategoryFacet]


class ModelInfoResponse(BaseModel):
    model: dict[str, Any]
    indices: dict[str, Any]
    thresholds: dict[str, float]


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1)
    label: Literal["search", "info"]


class FeedbackResponse(BaseModel):
    saved: bool
    query: str
    label: Literal["search", "info"]
    dataset_size: int
    storage: Literal["postgres", "csv"] = "csv"


# ---------------------------------------------------------------------------
# Pre-Sanitized Catalog Cache (built once at startup for O(1) lookups)
# ---------------------------------------------------------------------------
def _sanitize_product(prod: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(prod)
    for field in ("price", "rating"):
        val = cleaned.get(field)
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            cleaned[field] = None
    if not isinstance(cleaned.get("specs"), dict):
        cleaned["specs"] = {}
    return cleaned


@dataclass(frozen=True)
class CatalogCache:
    """Immutable pre-sanitized catalog snapshot for O(1) product/category/health reads."""

    source_products_id: int
    products: tuple[dict[str, Any], ...]
    products_by_id: dict[str, dict[str, Any]]
    catalog_size: int
    categories_response: CategoriesResponse


_CATALOG_CACHE_LOCK = threading.Lock()
_CATALOG_CACHE: CatalogCache | None = None


def _build_catalog_cache(raw_products: list[dict[str, Any]]) -> CatalogCache:
    sanitized = tuple(_sanitize_product(p) for p in raw_products)
    products_by_id: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    min_prices: dict[str, float] = {}
    max_prices: dict[str, float] = {}

    for prod in sanitized:
        pid = str(prod["product_id"])
        products_by_id[pid] = prod
        cat = str(prod.get("category") or "other")
        counts[cat] += 1
        price = prod.get("price")
        if price is not None:
            price_f = float(price)
            if cat not in min_prices or price_f < min_prices[cat]:
                min_prices[cat] = price_f
            if cat not in max_prices or price_f > max_prices[cat]:
                max_prices[cat] = price_f

    facets = [
        CategoryFacet(
            category=cat,
            count=count,
            is_target=cat in config.TARGET_CATEGORIES,
            min_price=min_prices.get(cat),
            max_price=max_prices.get(cat),
        )
        for cat, count in counts.most_common()
    ]
    categories_resp = CategoriesResponse(total_products=len(sanitized), categories=facets)
    return CatalogCache(
        source_products_id=id(raw_products),
        products=sanitized,
        products_by_id=products_by_id,
        catalog_size=len(sanitized),
        categories_response=categories_resp,
    )


def _get_catalog_cache() -> CatalogCache:
    global _CATALOG_CACHE
    bundle = get_retriever()._ensure_loaded()
    raw_products = bundle["products"]
    raw_id = id(raw_products)

    cache = _CATALOG_CACHE
    if cache is not None and cache.source_products_id == raw_id:
        return cache

    with _CATALOG_CACHE_LOCK:
        cache = _CATALOG_CACHE
        if cache is None or cache.source_products_id != raw_id:
            cache = _build_catalog_cache(raw_products)
            _CATALOG_CACHE = cache
        return cache


def invalidate_catalog_cache() -> None:
    """Clear the cached catalog snapshot (useful in tests or after index reload)."""
    global _CATALOG_CACHE
    with _CATALOG_CACHE_LOCK:
        _CATALOG_CACHE = None


# ---------------------------------------------------------------------------
# Security: Optional ADMIN_API_KEY Auth & Sliding-Window Rate Limiting
# ---------------------------------------------------------------------------
class InMemoryRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (bucket, client_ip)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def check(
        self,
        bucket: str,
        client_key: str,
        *,
        max_requests: int | None = None,
        window_seconds: int | None = None,
    ) -> tuple[bool, int]:
        limit = config.RATE_LIMIT_REQUESTS if max_requests is None else max_requests
        window = config.RATE_LIMIT_WINDOW_SECONDS if window_seconds is None else window_seconds
        if limit <= 0 or window <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - float(window)
        key = (bucket, client_key)

        with self._lock:
            dq = self._hits.get(key)
            if dq is None:
                dq = deque()
                self._hits[key] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                retry_after = max(1, math.ceil(float(window) - (now - dq[0])))
                return False, retry_after

            dq.append(now)

            # Opportunistic cleanup so stale IP entries cannot grow unboundedly
            if len(self._hits) > 1000:
                stale_keys = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for stale_key in stale_keys:
                    self._hits.pop(stale_key, None)

        return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def _get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        first_ip = forwarded_for.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def require_admin_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce optional `ADMIN_API_KEY` header check on admin/monitoring endpoints."""
    expected = (config.ADMIN_API_KEY or "").strip()
    if not expected:
        return

    provided: str | None = None
    if x_api_key is not None and x_api_key.strip():
        provided = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if token:
            provided = token

    if provided is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Supply a valid X-API-Key header.",
        )
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=403,
            detail="Invalid API key.",
        )


def _make_rate_limit_dependency(bucket: str):
    def _enforce_rate_limit(request: Request) -> None:
        limiter: InMemoryRateLimiter = request.app.state.rate_limiter
        allowed, retry_after = limiter.check(bucket, _get_client_ip(request))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    return _enforce_rate_limit


# ---------------------------------------------------------------------------
# SSE Formatting Helpers for POST /api/v1/chat/stream
# ---------------------------------------------------------------------------
def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


async def _stream_chat_events(
    query: str,
    history: list[dict[str, str]] | None,
    top_k: int,
) -> AsyncIterator[str]:
    """Yield SSE frames from `rag.generate_answer_stream` if available, else adapt `generate_answer`."""
    try:
        stream_fn = getattr(rag_mod, "generate_answer_stream", None)
        if callable(stream_fn):
            sent_done = False
            async for chunk in stream_fn(query=query, history=history, top_k=top_k):
                if isinstance(chunk, str):
                    yield _format_sse("token", {"token": chunk})
                elif isinstance(chunk, dict):
                    if "event" in chunk:
                        event_name = str(chunk["event"])
                        if "data" in chunk and set(chunk.keys()) <= {"event", "data"}:
                            data_obj = chunk["data"]
                        else:
                            data_obj = {k: v for k, v in chunk.items() if k != "event"}
                    elif "type" in chunk:
                        event_name = str(chunk["type"])
                        data_obj = chunk
                    else:
                        event_name = "message"
                        data_obj = chunk

                    if event_name == "done":
                        sent_done = True
                    yield _format_sse(event_name, data_obj)
                else:
                    yield _format_sse("token", {"token": str(chunk)})

            if not sent_done:
                yield _format_sse("done", {"done": True})
            return

        # Fallback adapter until Member 3's generate_answer_stream is merged
        out = await generate_answer(query=query, history=history, top_k=top_k)
        sanitized_products = [
            ProductItem(**_sanitize_product(item)).model_dump()
            for item in out.get("retrieved_products", [])
        ]
        yield _format_sse("sources", {"retrieved_products": sanitized_products})

        answer = str(out.get("answer") or "")
        for token in _TOKEN_CHUNK_RE.findall(answer):
            yield _format_sse("token", {"token": token})
            await asyncio.sleep(0)

        done_payload: dict[str, Any] = {
            "answer": answer,
            "grounded": bool(out.get("grounded", False)),
            "retrieved_products": sanitized_products,
        }
        if "used_fallback" in out:
            done_payload["used_fallback"] = bool(out["used_fallback"])
        if "provider" in out:
            done_payload["provider"] = out["provider"]
        yield _format_sse("done", done_payload)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Unhandled error during /api/v1/chat/stream")
        yield _format_sse("error", {"detail": INTERNAL_SERVER_ERROR_DETAIL})


# ---------------------------------------------------------------------------
# FastAPI Lifespan & App Factory
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload ML classifier, search indices, catalog cache, and DB schema once at startup."""
    get_classifier_service()._ensure_loaded()
    get_retriever()._ensure_loaded()
    _get_catalog_cache()
    if (config.DATABASE_URL or "").strip():
        try:
            ensure_monitoring_tables()
        except Exception as exc:
            logger.warning("Could not initialize PostgreSQL monitoring tables at startup: %s", exc)
    try:
        yield
    finally:
        close_db_pools()


def create_app() -> FastAPI:
    application = FastAPI(
        title="CatalogSearch ML Backend API",
        version=__version__,
        description=(
            "Standalone ML backend for CatalogSearch. Classifies user query intent "
            "(`search` vs `info`) and routes to classical/hybrid IR or grounded RAG, "
            "plus catalog browsing, facets, feedback, streaming chat, and drift analytics."
        ),
        lifespan=lifespan,
    )
    application.state.rate_limiter = InMemoryRateLimiter()

    allow_all = "*" in config.CORS_ORIGINS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else config.CORS_ORIGINS,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": INTERNAL_SERVER_ERROR_DETAIL},
        )

    rate_limit_analytics = _make_rate_limit_dependency("analytics")
    rate_limit_feedback = _make_rate_limit_dependency("feedback")

    # -----------------------------------------------------------------------
    # Versioned API router (/api/v1)
    # -----------------------------------------------------------------------
    v1 = APIRouter(prefix="/api/v1", tags=["v1"])

    @v1.get("/health", response_model=HealthResponse, tags=["system"])
    def v1_health() -> HealthResponse:
        clf_service = get_classifier_service()
        clf_service._ensure_loaded()
        cache = _get_catalog_cache()
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=True,
            catalog_size=cache.catalog_size,
        )

    @v1.post("/classify", response_model=ClassifyResponse, tags=["ml"])
    def v1_classify(payload: ClassifyRequest) -> ClassifyResponse:
        pred = classify_intent(payload.query)
        meta = get_classifier_service().metadata
        return ClassifyResponse(
            query=payload.query,
            label=pred["label"],
            confidence=pred["confidence"],
            low_confidence=pred["confidence"] < config.LOW_CONFIDENCE_THRESHOLD,
            model_file=meta.get("model_file"),
        )

    @v1.post("/query", response_model=QueryResponse, tags=["search-and-rag"])
    async def v1_query(payload: QueryRequest) -> dict[str, Any]:
        """Classify query intent with the ML model and route to IR or RAG."""
        try:
            history = [turn.model_dump() for turn in payload.history] if payload.history else None
            return await route_query(
                query=payload.query,
                session_id=payload.session_id,
                method=payload.method,
                top_k=payload.top_k,
                category=payload.category,
                max_price=payload.max_price,
                history=history,
            )
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unhandled error in /api/v1/query")
            raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR_DETAIL) from None

    @v1.post("/search", response_model=SearchResponse, tags=["search-and-rag"])
    def v1_search(payload: SearchRequest) -> SearchResponse:
        """Direct classical/hybrid IR search bypassing intent routing."""
        results = get_retriever().retrieve(
            query=payload.query,
            method=payload.method,
            top_k=payload.top_k,
            category=payload.category,
            max_price=payload.max_price,
        )
        return SearchResponse(
            query=payload.query,
            method=payload.method,
            count=len(results),
            results=[ProductItem(**item) for item in results],
        )

    @v1.post("/chat", response_model=ChatResponse, tags=["search-and-rag"])
    async def v1_chat(payload: ChatRequest) -> ChatResponse:
        """Direct grounded RAG chatbot endpoint."""
        try:
            history = [turn.model_dump() for turn in payload.history] if payload.history else None
            out = await generate_answer(
                query=payload.query,
                history=history,
                top_k=payload.top_k,
            )
            return ChatResponse(**out)
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unhandled error in /api/v1/chat")
            raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR_DETAIL) from None

    @v1.post("/chat/stream", tags=["search-and-rag"])
    async def v1_chat_stream(payload: ChatRequest) -> StreamingResponse:
        """Streaming Server-Sent Events (SSE) endpoint for the grounded RAG chatbot."""
        history = [turn.model_dump() for turn in payload.history] if payload.history else None
        return StreamingResponse(
            _stream_chat_events(query=payload.query, history=history, top_k=payload.top_k),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @v1.get("/products", response_model=ProductListResponse, tags=["catalog"])
    def v1_list_products(
        category: str | None = Query(default=None),
        brand: str | None = Query(default=None),
        min_price: float | None = Query(default=None, ge=0),
        max_price: float | None = Query(default=None, ge=0),
        sort: Literal["default", "price_asc", "price_desc", "rating_desc"] = Query(default="default"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> ProductListResponse:
        """Browse and filter catalog products for frontend listing pages."""
        filtered: list[dict[str, Any]] | tuple[dict[str, Any], ...] = _get_catalog_cache().products

        if category:
            cat_low = category.strip().lower()
            filtered = [p for p in filtered if str(p.get("category", "")).lower() == cat_low]
        if brand:
            brand_low = brand.strip().lower()
            filtered = [p for p in filtered if str(p.get("brand", "")).lower() == brand_low]
        if min_price is not None:
            filtered = [p for p in filtered if p.get("price") is not None and float(p["price"]) >= min_price]
        if max_price is not None:
            filtered = [p for p in filtered if p.get("price") is not None and float(p["price"]) <= max_price]

        if sort == "price_asc":
            filtered = sorted(filtered, key=lambda p: (p.get("price") is None, p.get("price") or 0.0))
        elif sort == "price_desc":
            filtered = sorted(filtered, key=lambda p: (p.get("price") is None, -(p.get("price") or 0.0)))
        elif sort == "rating_desc":
            filtered = sorted(filtered, key=lambda p: (p.get("rating") is None, -(p.get("rating") or 0.0)))

        total = len(filtered)
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
        start = (page - 1) * page_size
        page_items = filtered[start : start + page_size]

        return ProductListResponse(
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            items=[ProductItem(**item) for item in page_items],
        )

    @v1.get("/products/{product_id:path}", response_model=ProductItem, tags=["catalog"])
    def v1_get_product(product_id: str) -> ProductItem:
        """Fetch a single product by its product_id in O(1) (supports colons such as angkor_meas:15619)."""
        prod = _get_catalog_cache().products_by_id.get(product_id)
        if prod is None:
            raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")
        return ProductItem(**prod)

    @v1.get("/categories", response_model=CategoriesResponse, tags=["catalog"])
    def v1_categories() -> CategoriesResponse:
        """Return precomputed normalized categories with counts and price ranges in O(1)."""
        return _get_catalog_cache().categories_response

    @v1.get("/model/info", response_model=ModelInfoResponse, tags=["ml"])
    def v1_model_info() -> ModelInfoResponse:
        """Return active versioned classifier metadata and loaded search index info."""
        meta = get_classifier_service().metadata
        bundle = get_retriever()._ensure_loaded()
        return ModelInfoResponse(
            model=meta,
            indices={
                "products_indexed": len(bundle["products"]),
                "tfidf_vocab_size": int(bundle["tfidf_matrix"].shape[1]),
                "dense_backend": bundle["dense_backend"],
                "dense_dim": int(bundle["dense_embeddings"].shape[1]),
            },
            thresholds={
                "confidence_threshold": config.CONFIDENCE_THRESHOLD,
                "low_confidence_threshold": config.LOW_CONFIDENCE_THRESHOLD,
            },
        )

    @v1.get("/analytics", tags=["monitoring"])
    def v1_analytics(
        _auth: None = Depends(require_admin_api_key),
        _rl: None = Depends(rate_limit_analytics),
    ) -> dict[str, Any]:
        """Return operational query log summary, sliding-window drift report, and flagged queries."""
        logs_df = load_query_logs()
        summary = summarize_query_logs(logs_df)
        drift = detect_drift(logs_df)
        flagged = flag_low_confidence_queries(
            logs_df,
            exclude_session_prefixes=config.DRIFT_EXCLUDED_SESSION_PREFIXES,
        ).head(20)
        flagged_records = (
            flagged[["query", "intent", "confidence"]].to_dict(orient="records")
            if not flagged.empty
            else []
        )
        return {
            "summary": summary,
            "drift": drift,
            "flagged_for_relabel": flagged_records,
        }

    @v1.post("/feedback", response_model=FeedbackResponse, tags=["monitoring"])
    def v1_feedback(
        payload: FeedbackRequest,
        _auth: None = Depends(require_admin_api_key),
        _rl: None = Depends(rate_limit_feedback),
    ) -> FeedbackResponse:
        """Persist a verified query intent label to PostgreSQL (or file-locked CSV locally)."""
        try:
            saved = save_feedback_label(
                payload.query,
                payload.label,
                csv_writer=add_labeled_query,
            )
            return FeedbackResponse(**saved)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except Exception:
            logger.exception("Unhandled error in /api/v1/feedback")
            raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR_DETAIL) from None

    application.include_router(v1)

    # -----------------------------------------------------------------------
    # Root compatibility routes (/health, /query, /search, /chat, /chat/stream, /analytics)
    # -----------------------------------------------------------------------
    application.add_api_route("/health", v1_health, methods=["GET"], response_model=HealthResponse, tags=["compat"])
    application.add_api_route("/query", v1_query, methods=["POST"], response_model=QueryResponse, tags=["compat"])
    application.add_api_route("/search", v1_search, methods=["POST"], response_model=SearchResponse, tags=["compat"])
    application.add_api_route("/chat", v1_chat, methods=["POST"], response_model=ChatResponse, tags=["compat"])
    application.add_api_route("/chat/stream", v1_chat_stream, methods=["POST"], tags=["compat"])
    application.add_api_route("/analytics", v1_analytics, methods=["GET"], tags=["compat"])

    return application


app = create_app()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to launch the CatalogSearch ML Backend API via uvicorn."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the CatalogSearch ML Backend API.")
    parser.add_argument("--host", default=config.API_HOST)
    parser.add_argument("--port", type=int, default=config.API_PORT)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)
    uvicorn.run(
        "catalogsearch.deployment.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
