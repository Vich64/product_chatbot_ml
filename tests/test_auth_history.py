"""Unit and API tests for user auth, RBAC, chat conversation history, and search history."""

from __future__ import annotations

import base64
import inspect
import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from catalogsearch import config
from catalogsearch.deployment import api as api_mod
from catalogsearch.deployment.api import create_app
from catalogsearch.deployment.auth import (
    AuthTokenError,
    _b64url_encode,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from catalogsearch.monitoring import user_store as us_mod
from catalogsearch.monitoring.user_store import UserStore, set_user_store


def _setup_isolated_store(monkeypatch, tmp_path: Path) -> UserStore:
    store = UserStore(database_url="", sqlite_path=tmp_path / "test_auth.db")
    monkeypatch.setattr(config, "JWT_SECRET_KEY", "unit-test-super-secret-jwt-key-123456")
    monkeypatch.setattr(config, "DATABASE_URL", "")
    set_user_store(store)
    return store


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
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


# ---------------------------------------------------------------------------
# 1. Password hashing & HS256 JWT security primitives
# ---------------------------------------------------------------------------
def test_password_hashing_and_jwt_security(monkeypatch):
    monkeypatch.setattr(config, "JWT_SECRET_KEY", "unit-test-jwt-secret-key-987654")

    h1 = hash_password("StrongPass!123")
    h2 = hash_password("StrongPass!123")
    assert h1 != h2  # unique random salts
    assert h1.startswith("scrypt$")
    assert verify_password("StrongPass!123", h1) is True
    assert verify_password("WrongPass!123", h1) is False
    assert verify_password("StrongPass!123", "corrupted-hash") is False

    user = {"id": "u-1", "email": "alice@example.com", "role": "user"}
    access, exp_sec = create_access_token(user)
    refresh, token_id, _ = create_refresh_token(user)
    assert exp_sec >= 60
    assert token_id

    claims = decode_token(access, expected_type="access")
    assert claims["sub"] == "u-1"
    assert claims["role"] == "user"

    # Refresh token cannot be used as access token (and vice versa)
    with pytest.raises(AuthTokenError):
        decode_token(refresh, expected_type="access")
    with pytest.raises(AuthTokenError):
        decode_token(access, expected_type="refresh")

    # Tampered payload fails signature verification
    head, body, sig = access.split(".")
    tampered_body = _b64url_encode(
        json.dumps({"sub": "u-1", "role": "admin", "type": "access", "exp": int(time.time()) + 3600}).encode()
    )
    with pytest.raises(AuthTokenError):
        decode_token(f"{head}.{tampered_body}.{sig}", expected_type="access")

    # alg=none forgery is rejected
    none_header = _b64url_encode(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    with pytest.raises(AuthTokenError):
        decode_token(f"{none_header}.{body}.", expected_type="access")


# ---------------------------------------------------------------------------
# 2. Signup, Login, Me, Refresh Rotation & Logout
# ---------------------------------------------------------------------------
def test_signup_login_me_refresh_rotation_and_logout(monkeypatch, tmp_path: Path):
    _setup_isolated_store(monkeypatch, tmp_path)
    try:
        test_app = create_app()
        with TestClient(test_app) as client:
            # Validation: weak password / bad email -> 422
            assert client.post(
                "/api/v1/auth/signup",
                json={"email": "not-an-email", "password": "StrongPassword1"},
            ).status_code == 422
            assert client.post(
                "/api/v1/auth/signup",
                json={"email": "alice@example.com", "password": "short"},
            ).status_code == 422

            # Signup -> 201
            signup = client.post(
                "/api/v1/auth/signup",
                json={
                    "email": "  Alice@Example.com ",
                    "password": "StrongPassword1!",
                    "display_name": "Alice",
                },
            )
            assert signup.status_code == 201
            body = signup.json()
            assert body["user"]["email"] == "alice@example.com"
            assert body["user"]["display_name"] == "Alice"
            assert body["user"]["role"] == "user"
            assert "password_hash" not in body["user"]
            assert body["token_type"] == "bearer"
            access1 = body["access_token"]
            refresh1 = body["refresh_token"]

            # Duplicate signup (case-insensitive) -> 409
            dup = client.post(
                "/api/v1/auth/signup",
                json={"email": "alice@example.com", "password": "AnotherPassword1!"},
            )
            assert dup.status_code == 409

            # /auth/me requires valid access token
            assert client.get("/api/v1/auth/me").status_code == 401
            assert client.get("/api/v1/auth/me", headers=_auth_header(refresh1)).status_code == 401
            me = client.get("/api/v1/auth/me", headers=_auth_header(access1))
            assert me.status_code == 200
            assert me.json()["email"] == "alice@example.com"

            # Login with wrong password or unknown email -> 401
            assert client.post(
                "/api/v1/auth/login",
                json={"email": "alice@example.com", "password": "WrongPassword!"},
            ).status_code == 401
            assert client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@example.com", "password": "StrongPassword1!"},
            ).status_code == 401

            # Login success -> 200
            login = client.post(
                "/api/v1/auth/login",
                json={"email": "ALICE@example.com", "password": "StrongPassword1!"},
            )
            assert login.status_code == 200
            refresh2 = login.json()["refresh_token"]

            # Refresh rotation: refresh1 yields fresh tokens and invalidates refresh1
            refreshed = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh1})
            assert refreshed.status_code == 200
            refresh3 = refreshed.json()["refresh_token"]
            assert refresh3 != refresh1

            # Reusing rotated refresh1 fails -> 401
            reuse = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh1})
            assert reuse.status_code == 401

            # Logout revokes refresh3 -> 204; subsequent refresh fails -> 401
            logout = client.post("/api/v1/auth/logout", json={"refresh_token": refresh3})
            assert logout.status_code == 204
            assert client.post("/api/v1/auth/refresh", json={"refresh_token": refresh3}).status_code == 401

            # Logout all_sessions revokes remaining refresh2 as well
            logout_all = client.post(
                "/api/v1/auth/logout",
                json={"all_sessions": True},
                headers=_auth_header(login.json()["access_token"]),
            )
            assert logout_all.status_code == 204
            assert client.post("/api/v1/auth/refresh", json={"refresh_token": refresh2}).status_code == 401
    finally:
        set_user_store(None)


# ---------------------------------------------------------------------------
# 3. Auth Rate Limiting, Admin RBAC & Non-Blocking Sync Handlers
# ---------------------------------------------------------------------------
def test_auth_rate_limiting_admin_rbac_and_sync_handlers(monkeypatch, tmp_path: Path):
    store = _setup_isolated_store(monkeypatch, tmp_path)
    temp_csv = tmp_path / "intent_queries.csv"
    temp_csv.write_text("query,label\n\"iphone 15\",search\n", encoding="utf-8")
    from catalogsearch.data_collection import label_queries as lq

    monkeypatch.setattr(api_mod, "add_labeled_query", lambda q, lbl: lq.add_labeled_query(q, lbl, path=temp_csv))
    monkeypatch.setattr(config, "ADMIN_API_KEY", "configured-admin-api-key")
    monkeypatch.setattr(config, "AUTH_RATE_LIMIT_REQUESTS", 3)
    monkeypatch.setattr(config, "AUTH_RATE_LIMIT_WINDOW_SECONDS", 60)

    try:
        test_app = create_app()

        # Verify all new DB/crypto endpoints are sync `def` (executed in FastAPI threadpool)
        route_map = {}
        for r in _iter_api_routes(test_app.routes):
            for method in getattr(r, "methods", None) or ():
                route_map[(getattr(r, "path", ""), method)] = getattr(r, "endpoint", None)

        for key in (
            ("/api/v1/auth/signup", "POST"),
            ("/api/v1/auth/login", "POST"),
            ("/api/v1/auth/refresh", "POST"),
            ("/api/v1/auth/logout", "POST"),
            ("/api/v1/auth/me", "GET"),
            ("/api/v1/conversations", "GET"),
            ("/api/v1/conversations", "POST"),
            ("/api/v1/conversations/{conversation_id}", "GET"),
            ("/api/v1/conversations/{conversation_id}", "PATCH"),
            ("/api/v1/conversations/{conversation_id}", "DELETE"),
            ("/api/v1/history/searches", "GET"),
            ("/api/v1/history/searches/latest", "GET"),
            ("/api/v1/history/searches/{search_id}", "DELETE"),
            ("/api/v1/history/searches", "DELETE"),
        ):
            assert not inspect.iscoroutinefunction(route_map[key]), f"{key} must be sync def"

        # Seed one regular user and one admin user
        regular = store.create_user("user@example.com", hash_password("UserPass123!"), role="user")
        admin = store.create_user("admin@example.com", hash_password("AdminPass123!"), role="admin")
        user_token, _ = create_access_token(regular)
        admin_token, _ = create_access_token(admin)

        with TestClient(test_app) as client:
            # Regular user JWT is forbidden on admin endpoints -> 403
            assert client.get("/api/v1/analytics", headers=_auth_header(user_token)).status_code == 403
            assert (
                client.post(
                    "/api/v1/feedback",
                    json={"query": "best laptop?", "label": "info"},
                    headers=_auth_header(user_token),
                ).status_code
                == 403
            )

            # Admin user JWT is authorized on admin endpoints -> 200
            assert client.get("/api/v1/analytics", headers=_auth_header(admin_token)).status_code == 200
            fb_admin = client.post(
                "/api/v1/feedback",
                json={"query": "best oled monitor?", "label": "info"},
                headers=_auth_header(admin_token),
            )
            assert fb_admin.status_code == 200
            assert fb_admin.json()["saved"] is True

            # Login rate limiting triggers 429 on 4th attempt from same IP
            ip_headers = {"X-Forwarded-For": "198.51.100.7"}
            for _ in range(3):
                resp = client.post(
                    "/api/v1/auth/login",
                    json={"email": "user@example.com", "password": "wrong"},
                    headers=ip_headers,
                )
                assert resp.status_code == 401
            throttled = client.post(
                "/api/v1/auth/login",
                json={"email": "user@example.com", "password": "wrong"},
                headers=ip_headers,
            )
            assert throttled.status_code == 429
            assert int(throttled.headers["retry-after"]) >= 1
    finally:
        set_user_store(None)


# ---------------------------------------------------------------------------
# 4. Chat Conversation History: Start New, Continue Old (/chat & /chat/stream), Rename, Delete
# ---------------------------------------------------------------------------
def test_chat_conversation_start_new_and_continue_old(monkeypatch, tmp_path: Path):
    _setup_isolated_store(monkeypatch, tmp_path)
    captured_histories: list[list[dict[str, str]] | None] = []

    async def _fake_generate_answer(query: str, history=None, top_k: int = 5):
        captured_histories.append(history)
        return {
            "answer": f"Grounded reply for: {query}",
            "retrieved_products": [
                {
                    "product_id": "p_laptop_1",
                    "title": "ASUS Zenbook 14 OLED",
                    "brand": "ASUS",
                    "category": "laptop",
                    "price": 899.0,
                    "rating": 4.7,
                    "source": "test",
                    "description": "Lightweight OLED laptop.",
                    "specs": {},
                    "image_url": "",
                    "source_url": "",
                }
            ],
            "grounded": True,
        }

    monkeypatch.setattr(api_mod, "generate_answer", _fake_generate_answer)

    try:
        test_app = create_app()
        with TestClient(test_app) as client:
            token = client.post(
                "/api/v1/auth/signup",
                json={"email": "chat@example.com", "password": "ChatPassword1!"},
            ).json()["access_token"]
            headers = _auth_header(token)

            # 1) Turn 1 on /api/v1/chat without conversation_id auto-creates a saved thread
            t1 = client.post(
                "/api/v1/chat",
                json={"query": "best laptop for programming?"},
                headers=headers,
            )
            assert t1.status_code == 200
            conv_id = t1.json()["conversation_id"]
            assert conv_id is not None
            assert captured_histories[-1] is None

            # 2) Turn 2 continues the old conversation WITHOUT passing client history;
            #    backend automatically loads Turn 1 from DB as multi-turn RAG history!
            t2 = client.post(
                "/api/v1/chat",
                json={"query": "what about under $800?", "conversation_id": conv_id},
                headers=headers,
            )
            assert t2.status_code == 200
            assert t2.json()["conversation_id"] == conv_id
            assert captured_histories[-1] == [
                {"role": "user", "content": "best laptop for programming?"},
                {"role": "assistant", "content": "Grounded reply for: best laptop for programming?"},
            ]

            # 3) GET /api/v1/conversations/{id} returns all 4 messages in chronological order
            detail = client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
            assert detail.status_code == 200
            dbody = detail.json()
            assert dbody["title"] == "best laptop for programming?"
            assert len(dbody["messages"]) == 4
            assert [m["role"] for m in dbody["messages"]] == ["user", "assistant", "user", "assistant"]
            assert dbody["messages"][1]["grounded"] is True
            assert dbody["messages"][1]["retrieved_products"][0]["product_id"] == "p_laptop_1"

            # 4) Explicitly start a brand-new conversation & stream into it via /api/v1/chat/stream
            new_conv = client.post("/api/v1/conversations", json={}, headers=headers)
            assert new_conv.status_code == 201
            conv2_id = new_conv.json()["id"]
            assert new_conv.json()["title"] == "New conversation"

            stream_resp = client.post(
                "/api/v1/chat/stream",
                json={"query": "compare sony xm5 vs bose qc", "conversation_id": conv2_id},
                headers=headers,
            )
            assert stream_resp.status_code == 200
            events = _parse_sse_events(stream_resp.text)
            assert events[0][0] == "sources"
            assert events[0][1]["conversation_id"] == conv2_id
            assert events[-1][0] == "done"
            assert events[-1][1]["conversation_id"] == conv2_id

            # Default title auto-updated to first prompt & messages saved
            conv2_detail = client.get(f"/api/v1/conversations/{conv2_id}", headers=headers).json()
            assert conv2_detail["title"] == "compare sony xm5 vs bose qc"
            assert len(conv2_detail["messages"]) == 2

            # List conversations returns both, newest updated first
            listing = client.get("/api/v1/conversations", headers=headers).json()
            assert listing["total"] == 2
            assert listing["items"][0]["id"] == conv2_id
            assert listing["items"][1]["id"] == conv_id
            assert listing["items"][1]["message_count"] == 4

            # Rename & delete
            renamed = client.patch(
                f"/api/v1/conversations/{conv_id}",
                json={"title": "Laptop Shopping Research"},
                headers=headers,
            )
            assert renamed.status_code == 200
            assert renamed.json()["title"] == "Laptop Shopping Research"

            deleted = client.delete(f"/api/v1/conversations/{conv_id}", headers=headers)
            assert deleted.status_code == 204
            assert client.get(f"/api/v1/conversations/{conv_id}", headers=headers).status_code == 404
    finally:
        set_user_store(None)


# ---------------------------------------------------------------------------
# 5. Cross-User Authorization Isolation & Guest Guard
# ---------------------------------------------------------------------------
def test_cross_user_authorization_isolation(monkeypatch, tmp_path: Path):
    _setup_isolated_store(monkeypatch, tmp_path)

    async def _fake_generate_answer(query: str, history=None, top_k: int = 5):
        return {"answer": f"Reply: {query}", "retrieved_products": [], "grounded": False}

    monkeypatch.setattr(api_mod, "generate_answer", _fake_generate_answer)

    try:
        test_app = create_app()
        with TestClient(test_app) as client:
            alice_tok = client.post(
                "/api/v1/auth/signup",
                json={"email": "alice@example.com", "password": "AlicePassword1!"},
            ).json()["access_token"]
            bob_tok = client.post(
                "/api/v1/auth/signup",
                json={"email": "bob@example.com", "password": "BobPassword1!"},
            ).json()["access_token"]

            alice_h = _auth_header(alice_tok)
            bob_h = _auth_header(bob_tok)

            # Alice creates a conversation and a search entry
            conv_id = client.post("/api/v1/chat", json={"query": "best phone?"}, headers=alice_h).json()["conversation_id"]
            client.post("/api/v1/search", json={"query": "sony wh-1000xm5", "top_k": 2}, headers=alice_h)
            alice_search_id = client.get("/api/v1/history/searches/latest", headers=alice_h).json()["search"]["id"]

            # Bob cannot see, read, rename, delete, or continue Alice's conversation or search history
            assert client.get("/api/v1/conversations", headers=bob_h).json()["total"] == 0
            assert client.get(f"/api/v1/conversations/{conv_id}", headers=bob_h).status_code == 404
            assert client.patch(f"/api/v1/conversations/{conv_id}", json={"title": "Hijack"}, headers=bob_h).status_code == 404
            assert client.delete(f"/api/v1/conversations/{conv_id}", headers=bob_h).status_code == 404
            assert client.post("/api/v1/chat", json={"query": "hi", "conversation_id": conv_id}, headers=bob_h).status_code == 404
            assert client.post("/api/v1/chat/stream", json={"query": "hi", "conversation_id": conv_id}, headers=bob_h).status_code == 404
            assert client.get("/api/v1/history/searches", headers=bob_h).json()["total"] == 0
            assert client.delete(f"/api/v1/history/searches/{alice_search_id}", headers=bob_h).status_code == 404

            # Anonymous requests supplying a conversation_id are rejected with 401
            assert client.post("/api/v1/chat", json={"query": "hi", "conversation_id": conv_id}).status_code == 401
            assert client.post("/api/v1/chat/stream", json={"query": "hi", "conversation_id": conv_id}).status_code == 401
            assert client.post("/api/v1/query", json={"query": "hi", "conversation_id": conv_id}).status_code == 401
    finally:
        set_user_store(None)


# ---------------------------------------------------------------------------
# 6. Previous Search History & Last Previous Search Resume
# ---------------------------------------------------------------------------
def test_search_history_and_last_previous_search(monkeypatch, tmp_path: Path):
    _setup_isolated_store(monkeypatch, tmp_path)

    async def _fake_route_query(**kwargs):
        q = kwargs["query"]
        if "which" in q.lower():
            return {
                "intent": "info",
                "confidence": 0.96,
                "low_confidence": False,
                "route": "rag",
                "latency_ms": 15.0,
                "result": {
                    "answer": "Try ASUS ROG or ThinkPad.",
                    "retrieved_products": [],
                    "grounded": False,
                },
            }
        return {
            "intent": "search",
            "confidence": 0.98,
            "low_confidence": False,
            "route": "retrieval",
            "latency_ms": 8.5,
            "result": [
                {
                    "product_id": "p_iphone",
                    "title": "Apple iPhone 15 Pro Max",
                    "brand": "Apple",
                    "category": "phone",
                    "price": 1099.0,
                    "rating": 4.9,
                    "source": "test",
                    "description": "Flagship phone.",
                    "specs": {},
                    "image_url": "",
                    "source_url": "",
                    "score": 0.95,
                    "retrieval_method": "hybrid",
                }
            ],
        }

    monkeypatch.setattr(api_mod, "route_query", _fake_route_query)

    try:
        test_app = create_app()
        with TestClient(test_app) as client:
            tok = client.post(
                "/api/v1/auth/signup",
                json={"email": "searcher@example.com", "password": "SearchPass1!"},
            ).json()["access_token"]
            headers = _auth_header(tok)

            # Empty initially
            latest0 = client.get("/api/v1/history/searches/latest", headers=headers)
            assert latest0.status_code == 200
            assert latest0.json()["search"] is None

            # 1) Direct /search
            r1 = client.post(
                "/api/v1/search",
                json={"query": "sony wh-1000xm5", "method": "hybrid", "top_k": 3, "category": "headphones", "max_price": 400},
                headers=headers,
            )
            assert r1.status_code == 200

            # 2) /query routed to RAG -> auto-creates conversation AND logs search history linked to conversation_id
            r2 = client.post(
                "/api/v1/query",
                json={"query": "which laptop is best for programming?"},
                headers=headers,
            )
            assert r2.status_code == 200
            rag_conv_id = r2.json()["conversation_id"]
            assert rag_conv_id is not None

            # 3) /query routed to retrieval
            r3 = client.post(
                "/api/v1/query",
                json={"query": "iphone 15 pro max", "category": "phone", "max_price": 1200},
                headers=headers,
            )
            assert r3.status_code == 200

            # Check last previous search
            latest = client.get("/api/v1/history/searches/latest", headers=headers).json()["search"]
            assert latest["query"] == "iphone 15 pro max"
            assert latest["route"] == "retrieval"
            assert latest["category"] == "phone"
            assert latest["max_price"] == 1200.0
            assert latest["result_count"] == 1

            # Check full history (newest first)
            hist = client.get("/api/v1/history/searches", headers=headers).json()
            assert hist["total"] == 3
            assert [item["query"] for item in hist["items"]] == [
                "iphone 15 pro max",
                "which laptop is best for programming?",
                "sony wh-1000xm5",
            ]
            assert hist["items"][1]["conversation_id"] == rag_conv_id

            # Delete single entry
            del_one = client.delete(f"/api/v1/history/searches/{latest['id']}", headers=headers)
            assert del_one.status_code == 204
            latest_after = client.get("/api/v1/history/searches/latest", headers=headers).json()["search"]
            assert latest_after["query"] == "which laptop is best for programming?"

            # Clear all remaining search history
            cleared = client.delete("/api/v1/history/searches", headers=headers)
            assert cleared.status_code == 200
            assert cleared.json()["deleted"] == 2
            assert client.get("/api/v1/history/searches", headers=headers).json()["total"] == 0
    finally:
        set_user_store(None)


# ---------------------------------------------------------------------------
# 7. Verify UserStore PostgreSQL execution path
# ---------------------------------------------------------------------------
def test_user_store_postgres_delegation(monkeypatch):
    executed: list[str] = []

    class _MockCur:
        def __init__(self):
            self._rows: list[tuple[Any, ...]] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute(self, sql: str, params=None):
            executed.append(" ".join(sql.lower().split()))
            if "insert into users" in executed[-1]:
                self._rows = [
                    (params[0], params[1], params[2], params[3], params[4], True, params[6], params[7])
                ]
            elif "insert into chat_conversations" in executed[-1]:
                self._rows = [(params[0], params[2], params[3], params[4])]
            elif "insert into search_history" in executed[-1]:
                self._rows = [
                    (1, params[1], params[2], params[3], params[4], params[5], params[6], params[7], params[8], params[9])
                ]

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _MockConn:
        def cursor(self):
            return _MockCur()

    monkeypatch.setattr(us_mod, "ensure_monitoring_tables", lambda database_url=None: True)
    monkeypatch.setattr(us_mod, "_run_with_pg_connection", lambda _url, op: op(_MockConn()))

    pg_store = UserStore(database_url="postgresql://user:pass@ep-demo.neon.tech/db")
    assert pg_store.backend == "postgres"
    u = pg_store.create_user("pg@example.com", "scrypt$fake", display_name="PG User")
    assert u["email"] == "pg@example.com"
    conv = pg_store.create_conversation(u["id"], title="PG Chat")
    assert conv["title"] == "PG Chat"
    sh = pg_store.record_search(u["id"], "anker charger", intent="search", route="retrieval", result_count=5)
    assert sh["query"] == "anker charger"
    assert any("insert into users" in q for q in executed)
    assert any("insert into chat_conversations" in q for q in executed)
    assert any("insert into search_history" in q for q in executed)
