"""CatalogSearch ML Backend API (FastAPI) designed to serve a separate frontend repo."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import asynccontextmanager
import math
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from catalogsearch import __version__, config
from catalogsearch.data_collection.label_queries import add_labeled_query
from catalogsearch.deployment.predict import classify_intent, get_classifier_service
from catalogsearch.deployment.rag import generate_answer
from catalogsearch.deployment.retrieval import get_retriever
from catalogsearch.deployment.router import route_query
from catalogsearch.monitoring.drift import detect_drift, flag_low_confidence_queries
from catalogsearch.monitoring.query_logger import load_query_logs, summarize_query_logs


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
    route: Literal["retrieval", "rag", "hybrid"]  # "hybrid" = low-confidence IR + RAG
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


# ---------------------------------------------------------------------------
# FastAPI Lifespan & App Factory
# ---------------------------------------------------------------------------
def _sanitize_product(prod: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(prod)
    for field in ("price", "rating"):
        val = cleaned.get(field)
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            cleaned[field] = None
    return cleaned


def _get_catalog_products() -> list[dict[str, Any]]:
    bundle = get_retriever()._ensure_loaded()
    return [_sanitize_product(p) for p in bundle["products"]]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the ML classifier and search indices once on backend startup."""
    get_classifier_service()._ensure_loaded()
    get_retriever()._ensure_loaded()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="CatalogSearch ML Backend API",
        version=__version__,
        description=(
            "Standalone ML backend for CatalogSearch. Classifies user query intent "
            "(`search` vs `info`) and routes to classical/hybrid IR or grounded RAG, "
            "plus catalog browsing, facets, feedback, and drift analytics."
        ),
        lifespan=lifespan,
    )

    allow_all = "*" in config.CORS_ORIGINS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else config.CORS_ORIGINS,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -----------------------------------------------------------------------
    # Versioned API router (/api/v1)
    # -----------------------------------------------------------------------
    v1 = APIRouter(prefix="/api/v1", tags=["v1"])

    @v1.get("/health", response_model=HealthResponse, tags=["system"])
    async def v1_health() -> HealthResponse:
        clf_service = get_classifier_service()
        clf_service._ensure_loaded()
        products = _get_catalog_products()
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=True,
            catalog_size=len(products),
        )

    @v1.post("/classify", response_model=ClassifyResponse, tags=["ml"])
    async def v1_classify(payload: ClassifyRequest) -> ClassifyResponse:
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
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @v1.post("/search", response_model=SearchResponse, tags=["search-and-rag"])
    async def v1_search(payload: SearchRequest) -> SearchResponse:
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
        history = [turn.model_dump() for turn in payload.history] if payload.history else None
        out = await generate_answer(
            query=payload.query,
            history=history,
            top_k=payload.top_k,
        )
        return ChatResponse(**out)

    @v1.get("/products", response_model=ProductListResponse, tags=["catalog"])
    async def v1_list_products(
        category: str | None = Query(default=None),
        brand: str | None = Query(default=None),
        min_price: float | None = Query(default=None, ge=0),
        max_price: float | None = Query(default=None, ge=0),
        sort: Literal["default", "price_asc", "price_desc", "rating_desc"] = Query(default="default"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> ProductListResponse:
        """Browse and filter catalog products for frontend listing pages."""
        products = _get_catalog_products()
        filtered = products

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
    async def v1_get_product(product_id: str) -> ProductItem:
        """Fetch a single product by its product_id (supports colons such as angkor_meas:15619)."""
        for prod in _get_catalog_products():
            if prod["product_id"] == product_id:
                return ProductItem(**prod)
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")

    @v1.get("/categories", response_model=CategoriesResponse, tags=["catalog"])
    async def v1_categories() -> CategoriesResponse:
        """Return normalized categories with counts and price ranges for frontend filters."""
        products = _get_catalog_products()
        counts = Counter(p.get("category", "other") for p in products)
        prices_by_cat: dict[str, list[float]] = {}
        for p in products:
            if p.get("price") is not None:
                prices_by_cat.setdefault(p.get("category", "other"), []).append(float(p["price"]))

        facets = [
            CategoryFacet(
                category=cat,
                count=count,
                is_target=cat in config.TARGET_CATEGORIES,
                min_price=min(prices_by_cat[cat]) if cat in prices_by_cat else None,
                max_price=max(prices_by_cat[cat]) if cat in prices_by_cat else None,
            )
            for cat, count in counts.most_common()
        ]
        return CategoriesResponse(total_products=len(products), categories=facets)

    @v1.get("/model/info", response_model=ModelInfoResponse, tags=["ml"])
    async def v1_model_info() -> ModelInfoResponse:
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
    async def v1_analytics() -> dict[str, Any]:
        """Return operational query log summary, drift report, and low-confidence queries."""
        logs_df = load_query_logs()
        summary = summarize_query_logs(logs_df)
        drift = detect_drift(logs_df)
        flagged = flag_low_confidence_queries(logs_df).head(20)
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
    async def v1_feedback(payload: FeedbackRequest) -> FeedbackResponse:
        """Record a verified query intent label for active-learning retraining."""
        df = add_labeled_query(payload.query, payload.label)
        return FeedbackResponse(
            saved=True,
            query=payload.query.strip(),
            label=payload.label,
            dataset_size=len(df),
        )

    application.include_router(v1)

    # -----------------------------------------------------------------------
    # Root compatibility routes (/health, /query, /search, /chat, /analytics)
    # -----------------------------------------------------------------------
    application.add_api_route("/health", v1_health, methods=["GET"], response_model=HealthResponse, tags=["compat"])
    application.add_api_route("/query", v1_query, methods=["POST"], response_model=QueryResponse, tags=["compat"])
    application.add_api_route("/search", v1_search, methods=["POST"], response_model=SearchResponse, tags=["compat"])
    application.add_api_route("/chat", v1_chat, methods=["POST"], response_model=ChatResponse, tags=["compat"])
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
