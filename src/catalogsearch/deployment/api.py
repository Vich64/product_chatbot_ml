"""CatalogSearch ML Backend API (FastAPI) designed to serve a separate frontend repo."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import re
import threading
import time
from typing import Any, AsyncIterator, Callable, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from catalogsearch import __version__, config
from catalogsearch.data_collection.label_queries import add_labeled_query
from catalogsearch.deployment.auth import (
    AuthTokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    dummy_verify_password,
    get_current_user,
    get_optional_current_user,
    hash_password,
    hash_token,
    normalize_and_validate_email,
    public_user_dict,
    require_admin_access,
    verify_password,
)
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
from catalogsearch.monitoring.user_store import (
    ConversationNotFoundError,
    DuplicateEmailError,
    auto_title_from_query,
    get_user_store,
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
    conversation_id: str | None = Field(
        default=None,
        description="Optional saved conversation ID to continue when routed to RAG (requires auth).",
    )


class ChatResponse(BaseModel):
    answer: str
    retrieved_products: list[ProductItem]
    grounded: bool
    conversation_id: str | None = None


class QueryResponse(BaseModel):
    intent: Literal["search", "info"]
    confidence: float
    low_confidence: bool
    route: Literal["retrieval", "rag", "hybrid"]  # "hybrid" = low-confidence IR + RAG
    latency_ms: float
    result: list[ProductItem] | ChatResponse
    conversation_id: str | None = None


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
    conversation_id: str | None = Field(
        default=None,
        description="Optional saved conversation ID to continue (requires auth).",
    )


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


# --- Auth, Conversation & Search History Schemas ---
class SignupRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    display_name: str = Field(default="", max_length=100)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return normalize_and_validate_email(value)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return normalize_and_validate_email(value)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=1)


class LogoutRequest(BaseModel):
    refresh_token: str | None = None
    all_sessions: bool = False


class UserPublic(BaseModel):
    id: str
    email: str
    display_name: str = ""
    role: Literal["user", "admin"] = "user"
    created_at: str


class AuthResponse(BaseModel):
    user: UserPublic
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class ConversationSummary(BaseModel):
    id: str
    title: str
    message_count: int = 0
    last_message_preview: str = ""
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    total: int
    items: list[ConversationSummary]


class ChatMessageItem(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    retrieved_products: list[ProductItem] = Field(default_factory=list)
    grounded: bool | None = None
    created_at: str


class ConversationDetail(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ChatMessageItem]


class SearchHistoryItem(BaseModel):
    id: int
    query: str
    intent: str | None = None
    route: str | None = None
    method: str | None = None
    category: str | None = None
    max_price: float | None = None
    result_count: int = 0
    conversation_id: str | None = None
    created_at: str


class SearchHistoryListResponse(BaseModel):
    total: int
    items: list[SearchHistoryItem]


class LatestSearchResponse(BaseModel):
    search: SearchHistoryItem | None = None


class ClearHistoryResponse(BaseModel):
    deleted: int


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
# Security: Sliding-Window Rate Limiting & Auth Helpers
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


def _make_rate_limit_dependency(
    bucket: str,
    *,
    max_requests_fn: Callable[[], int] | None = None,
    window_seconds_fn: Callable[[], int] | None = None,
):
    def _enforce_rate_limit(request: Request) -> None:
        limiter: InMemoryRateLimiter = request.app.state.rate_limiter
        allowed, retry_after = limiter.check(
            bucket,
            _get_client_ip(request),
            max_requests=max_requests_fn() if max_requests_fn is not None else None,
            window_seconds=window_seconds_fn() if window_seconds_fn is not None else None,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    return _enforce_rate_limit


def _issue_auth_tokens(user: dict[str, Any]) -> AuthResponse:
    access_token, expires_in = create_access_token(user)
    refresh_token, token_id, expires_at = create_refresh_token(user)
    get_user_store().store_refresh_token(
        token_id=token_id,
        user_id=str(user["id"]),
        token_hash=hash_token(refresh_token),
        expires_at=expires_at,
    )
    return AuthResponse(
        user=UserPublic(**public_user_dict(user)),
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
    )


def _resolve_conversation_context(
    current_user: dict[str, Any] | None,
    conversation_id: str | None,
    provided_history: list[dict[str, str]] | None,
    query_for_title: str,
    *,
    auto_create: bool,
) -> tuple[str | None, list[dict[str, str]] | None]:
    """Validate ownership of `conversation_id`, load stored turns, or auto-create a thread."""
    if conversation_id and current_user is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required to access or continue a saved conversation.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if current_user is None:
        return None, provided_history

    store = get_user_store()
    user_id = str(current_user["id"])

    if conversation_id:
        stored_history = store.get_recent_messages_for_rag(
            user_id=user_id,
            conversation_id=conversation_id,
            max_messages=config.CHAT_HISTORY_CONTEXT_TURNS,
        )
        if stored_history is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
        effective_history = provided_history if provided_history else (stored_history or None)
        return conversation_id, effective_history

    if auto_create:
        conv = store.create_conversation(
            user_id=user_id,
            title=auto_title_from_query(query_for_title),
        )
        return str(conv["id"]), provided_history

    return None, provided_history


def _sanitize_products_for_storage(products: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not products:
        return []
    return [ProductItem(**_sanitize_product(item)).model_dump() for item in products]


# ---------------------------------------------------------------------------
# SSE Formatting Helpers for POST /api/v1/chat/stream
# ---------------------------------------------------------------------------
def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


async def _persist_streamed_turn(
    user_id: str | None,
    conversation_id: str | None,
    query: str,
    answer: str,
    retrieved_products: list[dict[str, Any]],
    grounded: bool | None,
) -> None:
    if not user_id or not conversation_id:
        return
    try:
        await asyncio.to_thread(
            get_user_store().append_conversation_turn,
            user_id,
            conversation_id,
            user_content=query,
            assistant_content=answer,
            retrieved_products=retrieved_products,
            grounded=grounded,
        )
    except Exception as exc:
        logger.warning("Failed to persist streamed chat turn for conversation %s: %s", conversation_id, exc)


async def _stream_chat_events(
    query: str,
    history: list[dict[str, str]] | None,
    top_k: int,
    *,
    user_id: str | None = None,
    conversation_id: str | None = None,
) -> AsyncIterator[str]:
    """Yield SSE frames from `rag.generate_answer_stream` if available, else adapt `generate_answer`."""
    try:
        stream_fn = getattr(rag_mod, "generate_answer_stream", None)
        if callable(stream_fn):
            sent_done = False
            collected_tokens: list[str] = []
            collected_products: list[dict[str, Any]] = []
            collected_grounded: bool | None = None

            async for chunk in stream_fn(query=query, history=history, top_k=top_k):
                if isinstance(chunk, str):
                    collected_tokens.append(chunk)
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

                    if isinstance(data_obj, dict):
                        if "token" in data_obj and isinstance(data_obj["token"], str):
                            collected_tokens.append(data_obj["token"])
                        elif "delta" in data_obj and isinstance(data_obj["delta"], str):
                            collected_tokens.append(data_obj["delta"])
                        if "retrieved_products" in data_obj and isinstance(data_obj["retrieved_products"], list):
                            collected_products = _sanitize_products_for_storage(data_obj["retrieved_products"])
                        if "grounded" in data_obj:
                            collected_grounded = bool(data_obj["grounded"])

                    if event_name == "sources" and conversation_id and isinstance(data_obj, dict):
                        data_obj = {**data_obj, "conversation_id": conversation_id}

                    if event_name == "done":
                        sent_done = True
                        final_answer = (
                            str(data_obj["answer"])
                            if isinstance(data_obj, dict) and data_obj.get("answer")
                            else "".join(collected_tokens)
                        )
                        await _persist_streamed_turn(
                            user_id=user_id,
                            conversation_id=conversation_id,
                            query=query,
                            answer=final_answer,
                            retrieved_products=collected_products,
                            grounded=collected_grounded,
                        )
                        if conversation_id and isinstance(data_obj, dict):
                            data_obj = {**data_obj, "conversation_id": conversation_id}

                    yield _format_sse(event_name, data_obj)
                else:
                    text = str(chunk)
                    collected_tokens.append(text)
                    yield _format_sse("token", {"token": text})

            if not sent_done:
                await _persist_streamed_turn(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    query=query,
                    answer="".join(collected_tokens),
                    retrieved_products=collected_products,
                    grounded=collected_grounded,
                )
                done_tail: dict[str, Any] = {"done": True}
                if conversation_id:
                    done_tail["conversation_id"] = conversation_id
                yield _format_sse("done", done_tail)
            return

        # Fallback adapter until Member 3's generate_answer_stream is merged
        out = await generate_answer(query=query, history=history, top_k=top_k)
        sanitized_products = _sanitize_products_for_storage(out.get("retrieved_products", []))
        sources_payload: dict[str, Any] = {"retrieved_products": sanitized_products}
        if conversation_id:
            sources_payload["conversation_id"] = conversation_id
        yield _format_sse("sources", sources_payload)

        answer = str(out.get("answer") or "")
        for token in _TOKEN_CHUNK_RE.findall(answer):
            yield _format_sse("token", {"token": token})
            await asyncio.sleep(0)

        grounded_flag = bool(out.get("grounded", False))
        await _persist_streamed_turn(
            user_id=user_id,
            conversation_id=conversation_id,
            query=query,
            answer=answer,
            retrieved_products=sanitized_products,
            grounded=grounded_flag,
        )

        done_payload: dict[str, Any] = {
            "answer": answer,
            "grounded": grounded_flag,
            "retrieved_products": sanitized_products,
        }
        if conversation_id:
            done_payload["conversation_id"] = conversation_id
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
            logger.warning("Could not initialize PostgreSQL tables at startup: %s", exc)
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
            "plus user auth/RBAC, persistent chat & search history, catalog browsing, "
            "facets, feedback, streaming chat, and drift analytics."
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
    rate_limit_auth_signup = _make_rate_limit_dependency(
        "auth_signup",
        max_requests_fn=lambda: config.AUTH_RATE_LIMIT_REQUESTS,
        window_seconds_fn=lambda: config.AUTH_RATE_LIMIT_WINDOW_SECONDS,
    )
    rate_limit_auth_login = _make_rate_limit_dependency(
        "auth_login",
        max_requests_fn=lambda: config.AUTH_RATE_LIMIT_REQUESTS,
        window_seconds_fn=lambda: config.AUTH_RATE_LIMIT_WINDOW_SECONDS,
    )
    rate_limit_auth_refresh = _make_rate_limit_dependency(
        "auth_refresh",
        max_requests_fn=lambda: config.AUTH_RATE_LIMIT_REQUESTS,
        window_seconds_fn=lambda: config.AUTH_RATE_LIMIT_WINDOW_SECONDS,
    )

    # -----------------------------------------------------------------------
    # Versioned API router (/api/v1)
    # -----------------------------------------------------------------------
    v1 = APIRouter(prefix="/api/v1", tags=["v1"])

    # --- Auth Endpoints ---
    @v1.post("/auth/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED, tags=["auth"])
    def v1_auth_signup(
        payload: SignupRequest,
        _rl: None = Depends(rate_limit_auth_signup),
    ) -> AuthResponse:
        """Register a new user account and return access + refresh JWT tokens."""
        pw_hash = hash_password(payload.password)
        try:
            user = get_user_store().create_user(
                email=payload.email,
                password_hash=pw_hash,
                display_name=payload.display_name,
                role="user",
            )
        except DuplicateEmailError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            ) from None
        return _issue_auth_tokens(user)

    @v1.post("/auth/login", response_model=AuthResponse, tags=["auth"])
    def v1_auth_login(
        payload: LoginRequest,
        _rl: None = Depends(rate_limit_auth_login),
    ) -> AuthResponse:
        """Sign in with email and password and return access + refresh JWT tokens."""
        user = get_user_store().get_user_by_email(payload.email)
        if user is None:
            dummy_verify_password(payload.password)
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

        if not verify_password(payload.password, user["password_hash"]):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

        if not user.get("is_active", True):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled.")

        return _issue_auth_tokens(user)

    @v1.post("/auth/refresh", response_model=AuthResponse, tags=["auth"])
    def v1_auth_refresh(
        payload: RefreshRequest,
        _rl: None = Depends(rate_limit_auth_refresh),
    ) -> AuthResponse:
        """Rotate a valid refresh token and issue a fresh access + refresh token pair."""
        try:
            claims = decode_token(payload.refresh_token, expected_type="refresh")
        except AuthTokenError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from None

        store = get_user_store()
        token_hash = hash_token(payload.refresh_token)
        stored = store.get_refresh_token_by_hash(token_hash)
        if stored is None or stored["revoked"]:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token has been revoked or is invalid.",
            )

        expires_at = datetime.fromisoformat(stored["expires_at"])
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= expires_at:
            store.revoke_refresh_token_by_hash(token_hash)
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token has expired.")

        user = store.get_user_by_id(str(claims["sub"]))
        if user is None or not user.get("is_active", True):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User account not found or inactive.")

        # Rotate: revoke old refresh token before issuing new pair
        store.revoke_refresh_token_by_hash(token_hash)
        return _issue_auth_tokens(user)

    @v1.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT, tags=["auth"])
    def v1_auth_logout(
        payload: LogoutRequest | None = None,
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> Response:
        """Revoke the current refresh token (or all active sessions for the user)."""
        body = payload or LogoutRequest()
        store = get_user_store()
        if body.refresh_token:
            store.revoke_refresh_token_by_hash(hash_token(body.refresh_token))
        if body.all_sessions:
            current_user = get_current_user(authorization=authorization)
            store.revoke_all_user_refresh_tokens(str(current_user["id"]))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @v1.get("/auth/me", response_model=UserPublic, tags=["auth"])
    def v1_auth_me(
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> UserPublic:
        """Return the authenticated user's profile."""
        return UserPublic(**public_user_dict(current_user))

    # --- Chat Conversation History Endpoints (Authenticated, Strictly Owner-Scoped) ---
    @v1.get("/conversations", response_model=ConversationListResponse, tags=["history"])
    def v1_list_conversations(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> ConversationListResponse:
        """List the authenticated user's past chat assistant conversations (newest updated first)."""
        total, items = get_user_store().list_conversations(
            str(current_user["id"]),
            limit=limit,
            offset=offset,
        )
        return ConversationListResponse(
            total=total,
            items=[ConversationSummary(**item) for item in items],
        )

    @v1.post(
        "/conversations",
        response_model=ConversationSummary,
        status_code=status.HTTP_201_CREATED,
        tags=["history"],
    )
    def v1_create_conversation(
        payload: ConversationCreateRequest | None = None,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> ConversationSummary:
        """Start a brand-new chat assistant conversation for the authenticated user."""
        title = payload.title if payload else None
        conv = get_user_store().create_conversation(str(current_user["id"]), title=title)
        return ConversationSummary(**conv)

    @v1.get("/conversations/{conversation_id}", response_model=ConversationDetail, tags=["history"])
    def v1_get_conversation(
        conversation_id: str,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> ConversationDetail:
        """Fetch a saved conversation and its full ordered message history."""
        conv = get_user_store().get_conversation(str(current_user["id"]), conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")

        messages = [
            ChatMessageItem(
                id=msg["id"],
                role=msg["role"],
                content=msg["content"],
                retrieved_products=[ProductItem(**_sanitize_product(p)) for p in msg.get("retrieved_products", [])],
                grounded=msg.get("grounded"),
                created_at=msg["created_at"],
            )
            for msg in conv["messages"]
        ]
        return ConversationDetail(
            id=conv["id"],
            title=conv["title"],
            created_at=conv["created_at"],
            updated_at=conv["updated_at"],
            messages=messages,
        )

    @v1.patch("/conversations/{conversation_id}", response_model=ConversationSummary, tags=["history"])
    def v1_rename_conversation(
        conversation_id: str,
        payload: ConversationRenameRequest,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> ConversationSummary:
        """Rename one of the authenticated user's conversations."""
        updated = get_user_store().rename_conversation(
            str(current_user["id"]),
            conversation_id,
            payload.title,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
        return ConversationSummary(**updated)

    @v1.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["history"])
    def v1_delete_conversation(
        conversation_id: str,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> Response:
        """Delete one of the authenticated user's conversations and all its messages."""
        deleted = get_user_store().delete_conversation(str(current_user["id"]), conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # --- Previous Search History Endpoints (Authenticated, Strictly Owner-Scoped) ---
    @v1.get("/history/searches", response_model=SearchHistoryListResponse, tags=["history"])
    def v1_list_search_history(
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> SearchHistoryListResponse:
        """List the authenticated user's previous searches (newest first)."""
        total, items = get_user_store().list_search_history(
            str(current_user["id"]),
            limit=limit,
            offset=offset,
        )
        return SearchHistoryListResponse(
            total=total,
            items=[SearchHistoryItem(**item) for item in items],
        )

    @v1.get("/history/searches/latest", response_model=LatestSearchResponse, tags=["history"])
    def v1_get_latest_search(
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> LatestSearchResponse:
        """Return the authenticated user's last previous search (for quick resume in the UI)."""
        latest = get_user_store().get_latest_search(str(current_user["id"]))
        return LatestSearchResponse(search=SearchHistoryItem(**latest) if latest else None)

    @v1.delete("/history/searches/{search_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["history"])
    def v1_delete_search_entry(
        search_id: int,
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> Response:
        """Delete a single search history entry owned by the authenticated user."""
        deleted = get_user_store().delete_search_entry(str(current_user["id"]), search_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Search history item '{search_id}' not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @v1.delete("/history/searches", response_model=ClearHistoryResponse, tags=["history"])
    def v1_clear_search_history(
        current_user: dict[str, Any] = Depends(get_current_user),
    ) -> ClearHistoryResponse:
        """Clear all previous search history for the authenticated user."""
        count = get_user_store().clear_search_history(str(current_user["id"]))
        return ClearHistoryResponse(deleted=count)

    # --- System, ML, Search, RAG & Catalog Endpoints ---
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
    async def v1_query(
        payload: QueryRequest,
        current_user: dict[str, Any] | None = Depends(get_optional_current_user),
    ) -> dict[str, Any]:
        """Classify query intent with the ML model and route to IR or RAG."""
        try:
            provided_history = [turn.model_dump() for turn in payload.history] if payload.history else None
            active_conv_id, effective_history = await asyncio.to_thread(
                _resolve_conversation_context,
                current_user,
                payload.conversation_id,
                provided_history,
                payload.query,
                auto_create=False,
            )

            out = await route_query(
                query=payload.query,
                session_id=payload.session_id,
                method=payload.method,
                top_k=payload.top_k,
                category=payload.category,
                max_price=payload.max_price,
                history=effective_history,
            )

            if current_user is not None:
                user_id = str(current_user["id"])
                store = get_user_store()
                result_count = 0

                if out.get("route") == "rag" and isinstance(out.get("result"), dict):
                    rag_result = out["result"]
                    sanitized_prods = _sanitize_products_for_storage(rag_result.get("retrieved_products", []))
                    result_count = len(sanitized_prods)
                    try:
                        if active_conv_id is None:
                            created = await asyncio.to_thread(
                                store.create_conversation,
                                user_id,
                                auto_title_from_query(payload.query),
                            )
                            active_conv_id = str(created["id"])
                        await asyncio.to_thread(
                            store.append_conversation_turn,
                            user_id,
                            active_conv_id,
                            user_content=payload.query,
                            assistant_content=str(rag_result.get("answer") or ""),
                            retrieved_products=sanitized_prods,
                            grounded=bool(rag_result.get("grounded", False)),
                        )
                        rag_result["conversation_id"] = active_conv_id
                        out["conversation_id"] = active_conv_id
                    except ConversationNotFoundError:
                        raise HTTPException(status_code=404, detail=f"Conversation '{active_conv_id}' not found.") from None
                    except Exception as exc:
                        logger.warning("Failed persisting RAG turn from /query: %s", exc)
                elif isinstance(out.get("result"), list):
                    result_count = len(out["result"])

                try:
                    await asyncio.to_thread(
                        store.record_search,
                        user_id,
                        payload.query,
                        intent=out.get("intent"),
                        route=out.get("route"),
                        method=payload.method,
                        category=payload.category,
                        max_price=payload.max_price,
                        result_count=result_count,
                        conversation_id=active_conv_id,
                    )
                except Exception as exc:
                    logger.warning("Failed recording search_history from /query: %s", exc)

            return out
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unhandled error in /api/v1/query")
            raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR_DETAIL) from None

    @v1.post("/search", response_model=SearchResponse, tags=["search-and-rag"])
    def v1_search(
        payload: SearchRequest,
        current_user: dict[str, Any] | None = Depends(get_optional_current_user),
    ) -> SearchResponse:
        """Direct classical/hybrid IR search bypassing intent routing."""
        results = get_retriever().retrieve(
            query=payload.query,
            method=payload.method,
            top_k=payload.top_k,
            category=payload.category,
            max_price=payload.max_price,
        )
        if current_user is not None:
            try:
                get_user_store().record_search(
                    str(current_user["id"]),
                    payload.query,
                    intent="search",
                    route="retrieval",
                    method=payload.method,
                    category=payload.category,
                    max_price=payload.max_price,
                    result_count=len(results),
                )
            except Exception as exc:
                logger.warning("Failed recording search_history from /search: %s", exc)

        return SearchResponse(
            query=payload.query,
            method=payload.method,
            count=len(results),
            results=[ProductItem(**item) for item in results],
        )

    @v1.post("/chat", response_model=ChatResponse, tags=["search-and-rag"])
    async def v1_chat(
        payload: ChatRequest,
        current_user: dict[str, Any] | None = Depends(get_optional_current_user),
    ) -> ChatResponse:
        """Direct grounded RAG chatbot endpoint (persists turns when authenticated)."""
        try:
            provided_history = [turn.model_dump() for turn in payload.history] if payload.history else None
            active_conv_id, effective_history = await asyncio.to_thread(
                _resolve_conversation_context,
                current_user,
                payload.conversation_id,
                provided_history,
                payload.query,
                auto_create=True,
            )

            out = await generate_answer(
                query=payload.query,
                history=effective_history,
                top_k=payload.top_k,
            )

            if current_user is not None and active_conv_id is not None:
                sanitized_prods = _sanitize_products_for_storage(out.get("retrieved_products", []))
                try:
                    await asyncio.to_thread(
                        get_user_store().append_conversation_turn,
                        str(current_user["id"]),
                        active_conv_id,
                        user_content=payload.query,
                        assistant_content=str(out.get("answer") or ""),
                        retrieved_products=sanitized_prods,
                        grounded=bool(out.get("grounded", False)),
                    )
                except Exception as exc:
                    logger.warning("Failed persisting /chat turn for conversation %s: %s", active_conv_id, exc)

            return ChatResponse(**{**out, "conversation_id": active_conv_id})
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unhandled error in /api/v1/chat")
            raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR_DETAIL) from None

    @v1.post("/chat/stream", tags=["search-and-rag"])
    async def v1_chat_stream(
        payload: ChatRequest,
        current_user: dict[str, Any] | None = Depends(get_optional_current_user),
    ) -> StreamingResponse:
        """Streaming Server-Sent Events (SSE) endpoint for the grounded RAG chatbot."""
        provided_history = [turn.model_dump() for turn in payload.history] if payload.history else None
        active_conv_id, effective_history = await asyncio.to_thread(
            _resolve_conversation_context,
            current_user,
            payload.conversation_id,
            provided_history,
            payload.query,
            auto_create=True,
        )
        return StreamingResponse(
            _stream_chat_events(
                query=payload.query,
                history=effective_history,
                top_k=payload.top_k,
                user_id=str(current_user["id"]) if current_user is not None else None,
                conversation_id=active_conv_id,
            ),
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
        _auth: None = Depends(require_admin_access),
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
        _auth: None = Depends(require_admin_access),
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
