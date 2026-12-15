"""Unit tests for deployment: classifier inference, retrieval, RAG, router, and FastAPI."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient

from catalogsearch import config
from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.deployment import api as api_mod
from catalogsearch.deployment.api import INTERNAL_SERVER_ERROR_DETAIL, app, create_app
from catalogsearch.deployment.predict import IntentClassifierService
from catalogsearch.deployment.rag import GroundedFallbackClient, check_grounding, generate_answer
from catalogsearch.deployment.retrieval import ProductRetriever
from catalogsearch.deployment.router import route_query
from catalogsearch.preprocessing.clean_products import clean_product_record
from catalogsearch.training.train_classifier import build_classifier_pipeline


def _sample_retriever() -> ProductRetriever:
    products = [
        clean_product_record(
            {
                "product_id": "p_sony",
                "title": "Sony WH-1000XM5 Wireless ANC Headphones",
                "description": "Premium active noise cancelling Bluetooth headphones.",
                "brand": "Sony",
                "category": "headphones",
                "price": 279.0,
                "rating": 4.8,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p_iphone",
                "title": "Apple iPhone 15 Pro Max 256GB Titanium",
                "description": "Flagship Apple smartphone with 256GB storage.",
                "brand": "Apple",
                "category": "smartphone",
                "price": 999.0,
                "rating": 4.9,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p_charger",
                "title": "Anker 65W USB-C GaN Fast Charger",
                "description": "Compact 65W GaN USB-C charger for laptops and phones.",
                "brand": "Anker",
                "category": "charger",
                "price": 35.0,
                "rating": 4.7,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p_laptop",
                "title": "ASUS ROG Gaming Laptop RTX 4060 16GB RAM",
                "description": "High performance gaming and programming laptop.",
                "brand": "ASUS",
                "category": "laptop",
                "price": 1199.0,
                "rating": 4.6,
                "source": "test",
            }
        ),
    ]
    return ProductRetriever.from_products(products)


def _sample_classifier() -> IntentClassifierService:
    df = load_intent_dataset()
    pipe = build_classifier_pipeline("logistic_regression")
    pipe.fit(df["query"].astype(str), df["label"].astype(str))
    return IntentClassifierService(model=pipe)


def test_retrieval_methods_return_expected_top_hit():
    retriever = _sample_retriever()
    for method in ("tfidf", "bm25", "dense", "hybrid"):
        hits = retriever.retrieve("sony wh-1000xm5 headphones", method=method, top_k=3)
        assert len(hits) == 3
        assert hits[0]["product_id"] == "p_sony"
        assert hits[0]["retrieval_method"] == method


def test_rag_pipeline_produces_grounded_answer():
    retriever = _sample_retriever()
    res = asyncio.run(
        generate_answer(
            "which headphones have active noise cancelling?",
            top_k=2,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
        )
    )
    assert isinstance(res["answer"], str) and len(res["answer"]) > 10
    assert len(res["retrieved_products"]) >= 1
    assert res["retrieved_products"][0]["category"] == "headphones"
    assert res["grounded"] is True
    assert check_grounding("Completely unrelated text about gardening", res["retrieved_products"]) is False

    # Category-aware RAG should return laptops when user asks for a budget student laptop
    laptop_res = asyncio.run(
        generate_answer(
            "what is best budget window laptop for student",
            top_k=2,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
        )
    )
    assert laptop_res["retrieved_products"][0]["category"] == "laptop"
    assert "nan/5" not in laptop_res["answer"].lower()


def test_router_dispatches_search_and_info(tmp_path: Path):
    clf = _sample_classifier()
    retriever = _sample_retriever()
    log_path = tmp_path / "query_logs.jsonl"

    search_out = asyncio.run(
        route_query(
            "sony wh-1000xm5",
            session_id="s1",
            classifier=clf,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
            log_path=log_path,
        )
    )
    assert search_out["intent"] == "search"
    assert isinstance(search_out["result"], list)
    assert search_out["result"][0]["product_id"] == "p_sony"

    info_out = asyncio.run(
        route_query(
            "which laptop is best for programming?",
            session_id="s1",
            classifier=clf,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
            log_path=log_path,
        )
    )
    assert info_out["intent"] == "info"
    assert isinstance(info_out["result"], dict)
    assert "answer" in info_out["result"]
    assert log_path.exists()


def test_fastapi_endpoints(monkeypatch, tmp_path: Path):
    # Redirect feedback writes during tests so real intent_queries.csv is untouched
    temp_csv = tmp_path / "intent_queries.csv"
    temp_csv.write_text("query,label\n\"iphone 15\",search\n", encoding="utf-8")
    from catalogsearch.data_collection import label_queries as lq
    from catalogsearch.deployment import api as api_mod

    monkeypatch.setattr(
        api_mod,
        "add_labeled_query",
        lambda q, lbl: lq.add_labeled_query(q, lbl, path=temp_csv),
    )

    with TestClient(app) as client:
        # Health + CORS preflight for a separate frontend origin (Vite default)
        resp = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["model_loaded"] is True
        assert resp.json()["catalog_size"] > 0
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # Standalone ML intent classification endpoint
        cls_resp = client.post("/api/v1/classify", json={"query": "which laptop is best for coding?"})
        assert cls_resp.status_code == 200
        assert cls_resp.json()["label"] == "info"

        # Direct IR search with category filter
        search_resp = client.post(
            "/api/v1/search",
            json={"query": "sony wh-1000xm5", "method": "hybrid", "top_k": 3, "category": "headphones"},
        )
        assert search_resp.status_code == 200
        body = search_resp.json()
        assert body["count"] == 3
        assert all(item["category"] == "headphones" for item in body["results"])

        # Unified ML-routed query (both /api/v1/query and root /query compatibility alias)
        query_resp = client.post("/api/v1/query", json={"query": "sony wh-1000xm5", "session_id": "test-api"})
        assert query_resp.status_code == 200
        qbody = query_resp.json()
        assert qbody["intent"] == "search"
        assert qbody["route"] == "retrieval"
        assert "confidence" in qbody and isinstance(qbody["result"], list)

        # Catalog browse + single product detail + category facets
        list_resp = client.get("/api/v1/products?category=headphones&page=1&page_size=5&sort=price_asc")
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["total"] > 0
        assert len(list_body["items"]) <= 5

        first_id = list_body["items"][0]["product_id"]
        detail_resp = client.get(f"/api/v1/products/{first_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["product_id"] == first_id

        cat_resp = client.get("/api/v1/categories")
        assert cat_resp.status_code == 200
        assert len(cat_resp.json()["categories"]) > 0

        # Model metadata + analytics + active-learning feedback + OpenAPI schema
        model_resp = client.get("/api/v1/model/info")
        assert model_resp.status_code == 200
        assert model_resp.json()["indices"]["products_indexed"] > 0

        analytics_resp = client.get("/api/v1/analytics")
        assert analytics_resp.status_code == 200
        assert "summary" in analytics_resp.json()
        assert "drift" in analytics_resp.json()

        fb_resp = client.post("/api/v1/feedback", json={"query": "best monitor for coding?", "label": "info"})
        assert fb_resp.status_code == 200
        assert fb_resp.json()["saved"] is True
        assert fb_resp.json()["dataset_size"] == 2

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        assert "/api/v1/query" in openapi_resp.json()["paths"]
        assert "/api/v1/chat/stream" in openapi_resp.json()["paths"]


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _iter_api_routes(routes):
    for route in routes:
        if hasattr(route, "original_router"):
            yield from _iter_api_routes(route.original_router.routes)
        elif hasattr(route, "routes"):
            yield from _iter_api_routes(route.routes)
        else:
            yield route


def test_api_sync_handlers_and_catalog_cache_o1(monkeypatch):
    test_app = create_app()
    route_by_path_method = {}
    for route in _iter_api_routes(test_app.routes):
        path = getattr(route, "path", "")
        methods = getattr(route, "methods", None) or ()
        endpoint = getattr(route, "endpoint", None)
        for method in methods:
            route_by_path_method[(path, method)] = endpoint

    # Blocking CPU/pandas/file routes must be sync `def` so FastAPI runs them in its threadpool
    sync_routes = [
        ("/api/v1/health", "GET"),
        ("/api/v1/classify", "POST"),
        ("/api/v1/search", "POST"),
        ("/api/v1/products", "GET"),
        ("/api/v1/products/{product_id:path}", "GET"),
        ("/api/v1/categories", "GET"),
        ("/api/v1/model/info", "GET"),
        ("/api/v1/analytics", "GET"),
        ("/api/v1/feedback", "POST"),
    ]
    for key in sync_routes:
        endpoint = route_by_path_method[key]
        assert endpoint is not None
        assert not inspect.iscoroutinefunction(endpoint), f"{key} should be sync def"

    # Async routes stay async def
    for key in (("/api/v1/query", "POST"), ("/api/v1/chat", "POST"), ("/api/v1/chat/stream", "POST")):
        assert inspect.iscoroutinefunction(route_by_path_method[key])

    with TestClient(test_app) as client:
        # Warm cache has already sanitized all products once during startup lifespan
        first_list = client.get("/api/v1/products?page=1&page_size=1").json()
        sample_id = first_list["items"][0]["product_id"]

        sanitize_calls = 0
        orig_sanitize = api_mod._sanitize_product

        def _counting_sanitize(prod):
            nonlocal sanitize_calls
            sanitize_calls += 1
            return orig_sanitize(prod)

        monkeypatch.setattr(api_mod, "_sanitize_product", _counting_sanitize)

        # Repeated calls to /health, /categories, /products/{id}, /products must not re-copy/sanitize all products
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/categories").status_code == 200
        assert client.get(f"/api/v1/products/{sample_id}").status_code == 200
        assert client.get("/api/v1/products?page=1&page_size=5").status_code == 200
        assert sanitize_calls == 0

        missing = client.get("/api/v1/products/nonexistent:999999")
        assert missing.status_code == 404


def test_api_admin_auth_and_rate_limiting(monkeypatch, tmp_path: Path):
    temp_csv = tmp_path / "intent_queries.csv"
    temp_csv.write_text("query,label\n\"iphone 15\",search\n", encoding="utf-8")
    from catalogsearch.data_collection import label_queries as lq

    monkeypatch.setattr(
        api_mod,
        "add_labeled_query",
        lambda q, lbl: lq.add_labeled_query(q, lbl, path=temp_csv),
    )
    monkeypatch.setattr(config, "ADMIN_API_KEY", "test-secret-admin-key")
    monkeypatch.setattr(config, "RATE_LIMIT_REQUESTS", 3)
    monkeypatch.setattr(config, "RATE_LIMIT_WINDOW_SECONDS", 60)

    test_app = create_app()
    with TestClient(test_app) as client:
        # Missing key -> 401 on /api/v1/analytics, compat /analytics, and /api/v1/feedback
        assert client.get("/api/v1/analytics").status_code == 401
        assert client.get("/analytics").status_code == 401
        assert client.post("/api/v1/feedback", json={"query": "iphone 16", "label": "search"}).status_code == 401

        # Wrong key -> 403
        assert client.get("/api/v1/analytics", headers={"X-API-Key": "wrong-key"}).status_code == 403
        assert (
            client.post(
                "/api/v1/feedback",
                json={"query": "iphone 16", "label": "search"},
                headers={"Authorization": "Bearer wrong-key"},
            ).status_code
            == 403
        )

        # Valid X-API-Key & Bearer token succeed up to rate limit (3 requests)
        ok_headers = {"X-API-Key": "test-secret-admin-key", "X-Forwarded-For": "203.0.113.10"}
        for _ in range(3):
            resp = client.get("/api/v1/analytics", headers=ok_headers)
            assert resp.status_code == 200

        # 4th request from same IP -> 429 Too Many Requests with Retry-After
        throttled = client.get("/api/v1/analytics", headers=ok_headers)
        assert throttled.status_code == 429
        assert int(throttled.headers["retry-after"]) >= 1

        # Different client IP is unaffected
        other_ip = client.get(
            "/api/v1/analytics",
            headers={"Authorization": "Bearer test-secret-admin-key", "X-Forwarded-For": "203.0.113.20"},
        )
        assert other_ip.status_code == 200

        # Valid feedback with Bearer token succeeds
        fb_ok = client.post(
            "/api/v1/feedback",
            json={"query": "best laptop under 800", "label": "info"},
            headers={"Authorization": "Bearer test-secret-admin-key", "X-Forwarded-For": "203.0.113.30"},
        )
        assert fb_ok.status_code == 200
        assert fb_ok.json()["saved"] is True
        assert fb_ok.json()["storage"] == "csv"


def test_api_500_hides_internal_exceptions(monkeypatch, caplog):
    async def _boom_route(**_kwargs):
        raise RuntimeError("SENSITIVE_POSTGRES_DSN_LEAK")

    def _boom_classify(_query: str):
        raise RuntimeError("SENSITIVE_MODEL_PATH_LEAK")

    monkeypatch.setattr(api_mod, "route_query", _boom_route)
    monkeypatch.setattr(api_mod, "classify_intent", _boom_classify)

    test_app = create_app()
    with caplog.at_level(logging.ERROR, logger="catalogsearch.deployment.api"):
        with TestClient(test_app, raise_server_exceptions=False) as client:
            q_resp = client.post("/api/v1/query", json={"query": "sony wh-1000xm5"})
            assert q_resp.status_code == 500
            assert q_resp.json()["detail"] == INTERNAL_SERVER_ERROR_DETAIL
            assert "SENSITIVE_POSTGRES_DSN_LEAK" not in q_resp.text

            c_resp = client.post("/api/v1/classify", json={"query": "sony wh-1000xm5"})
            assert c_resp.status_code == 500
            assert c_resp.json()["detail"] == INTERNAL_SERVER_ERROR_DETAIL
            assert "SENSITIVE_MODEL_PATH_LEAK" not in c_resp.text

    assert any("SENSITIVE_POSTGRES_DSN_LEAK" in rec.exc_text or "Unhandled error" in rec.message for rec in caplog.records if rec.exc_text or rec.message)


def test_api_chat_stream_sse_fallback_and_member3_hook(monkeypatch):
    from catalogsearch.deployment import rag as rag_mod

    test_app = create_app()
    with TestClient(test_app) as client:
        # 1. Default adapter (using generate_answer when generate_answer_stream is not yet merged)
        async def _fake_generate_answer(query: str, history=None, top_k: int = 5):
            return {
                "answer": "Consider Sony WH-1000XM5 for ANC.",
                "retrieved_products": [
                    {
                        "product_id": "p_sony",
                        "title": "Sony WH-1000XM5",
                        "brand": "Sony",
                        "category": "headphones",
                        "price": 279.0,
                        "rating": 4.8,
                        "source": "test",
                        "description": "ANC headphones",
                        "specs": {},
                        "image_url": "",
                        "source_url": "",
                    }
                ],
                "grounded": True,
            }

        monkeypatch.setattr(api_mod, "generate_answer", _fake_generate_answer)
        resp = client.post(
            "/api/v1/chat/stream",
            json={"query": "best anc headphones?", "top_k": 2},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert resp.headers.get("cache-control") == "no-cache"
        events = _parse_sse_events(resp.text)
        event_names = [name for name, _ in events]
        assert event_names[0] == "sources"
        assert "token" in event_names
        assert event_names[-1] == "done"
        reconstructed = "".join(data["token"] for name, data in events if name == "token").strip()
        assert reconstructed == "Consider Sony WH-1000XM5 for ANC."
        assert events[-1][1]["grounded"] is True

        # 2. Member 3 streaming generator hook (`rag.generate_answer_stream`)
        async def _member3_stream(query: str, history=None, top_k: int = 5):
            yield {"event": "sources", "data": {"retrieved_products": []}}
            yield "Hello "
            yield "from Member 3!"
            yield {"event": "done", "data": {"grounded": True, "used_fallback": False}}

        monkeypatch.setattr(rag_mod, "generate_answer_stream", _member3_stream, raising=False)
        resp2 = client.post("/api/v1/chat/stream", json={"query": "hello?", "top_k": 2})
        assert resp2.status_code == 200
        events2 = _parse_sse_events(resp2.text)
        tokens2 = "".join(data["token"] for name, data in events2 if name == "token")
        assert tokens2 == "Hello from Member 3!"
        assert events2[-1] == ("done", {"grounded": True, "used_fallback": False})

        # 3. Error inside stream emits generic SSE error event without leaking internals
        async def _broken_stream(query: str, history=None, top_k: int = 5):
            if False:
                yield ""
            raise RuntimeError("SECRET_LLM_API_KEY_12345")

        monkeypatch.setattr(rag_mod, "generate_answer_stream", _broken_stream, raising=False)
        resp3 = client.post("/api/v1/chat/stream", json={"query": "trigger error"})
        assert resp3.status_code == 200
        assert "SECRET_LLM_API_KEY_12345" not in resp3.text
        events3 = _parse_sse_events(resp3.text)
        assert events3[-1] == ("error", {"detail": INTERNAL_SERVER_ERROR_DETAIL})
