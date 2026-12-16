"""Persistent storage for users, refresh tokens, chat conversations, and search history.

Uses PostgreSQL via the shared pool in `query_logger.py` whenever `DATABASE_URL`
is configured, and falls back seamlessly to a local SQLite database
(`logs/catalogsearch_auth.db`) for zero-setup local development and tests.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator
import uuid

from catalogsearch import config
from catalogsearch.monitoring.query_logger import (
    _run_with_pg_connection,
    ensure_monitoring_tables,
)

logger = logging.getLogger(__name__)

DEFAULT_CONVERSATION_TITLE = "New conversation"
VALID_ROLES: frozenset[str] = frozenset({"user", "admin"})

_SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    display_name  TEXT NOT NULL DEFAULT '',
    role          TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

CREATE TABLE IF NOT EXISTS refresh_tokens (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash  TEXT NOT NULL UNIQUE,
    expires_at  TEXT NOT NULL,
    revoked     INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user_id ON refresh_tokens(user_id);

CREATE TABLE IF NOT EXISTS chat_conversations (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_conversations_user_updated
    ON chat_conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id    TEXT NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
    role               TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content            TEXT NOT NULL,
    retrieved_products TEXT NOT NULL DEFAULT '[]',
    grounded           INTEGER,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_conv_created
    ON chat_messages(conversation_id, created_at ASC, id ASC);

CREATE TABLE IF NOT EXISTS search_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    query           TEXT NOT NULL,
    intent          TEXT,
    route           TEXT,
    method          TEXT,
    category        TEXT,
    max_price       REAL,
    result_count    INTEGER NOT NULL DEFAULT 0,
    conversation_id TEXT REFERENCES chat_conversations(id) ON DELETE SET NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_history_user_created
    ON search_history(user_id, created_at DESC, id DESC);
"""


class DuplicateEmailError(ValueError):
    """Raised when attempting to register an email that already exists."""


class ConversationNotFoundError(LookupError):
    """Raised when a conversation does not exist or belongs to another user."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_iso(value: Any) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    return str(value)


def _parse_json_list(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def auto_title_from_query(query: str, max_len: int = 80) -> str:
    """Derive a clean short conversation title from the first user prompt."""
    collapsed = " ".join(str(query or "").split()).strip()
    if not collapsed:
        return DEFAULT_CONVERSATION_TITLE
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed[: max_len - 3].rsplit(" ", 1)[0].strip()
    return f"{cut or collapsed[: max_len - 3]}..."


def _normalize_title(title: str | None) -> str:
    collapsed = " ".join(str(title or "").split()).strip()
    if not collapsed:
        return DEFAULT_CONVERSATION_TITLE
    return collapsed[:120]


class UserStore:
    """Dual-backend repository (PostgreSQL when `DATABASE_URL` is set, else local SQLite)."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        sqlite_path: Path | None = None,
    ) -> None:
        self._explicit_database_url = database_url
        self._sqlite_path = sqlite_path or config.LOCAL_AUTH_DB_PATH
        self._custom_sqlite = sqlite_path is not None
        self._sqlite_lock = threading.Lock()
        self._sqlite_initialized = False

    def _resolve_pg_url(self) -> str | None:
        if self._explicit_database_url is not None:
            cleaned = self._explicit_database_url.strip()
            return cleaned or None
        if self._custom_sqlite:
            return None
        env_url = (config.DATABASE_URL or "").strip()
        return env_url or None

    @property
    def backend(self) -> str:
        return "postgres" if self._resolve_pg_url() else "sqlite"

    @contextmanager
    def _sqlite_conn(self) -> Iterator[sqlite3.Connection]:
        with self._sqlite_lock:
            self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._sqlite_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                if not self._sqlite_initialized:
                    conn.execute("PRAGMA journal_mode = WAL;")
                    conn.executescript(_SQLITE_SCHEMA_SQL)
                    conn.commit()
                    self._sqlite_initialized = True
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _run_pg(self, db_url: str, op):
        ensure_monitoring_tables(database_url=db_url)
        return _run_with_pg_connection(db_url, op)

    # -----------------------------------------------------------------------
    # Users
    # -----------------------------------------------------------------------
    @staticmethod
    def _row_to_user(row: tuple[Any, ...] | sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row[0]),
            "email": str(row[1]),
            "password_hash": str(row[2]),
            "display_name": str(row[3] or ""),
            "role": str(row[4]),
            "is_active": bool(row[5]),
            "created_at": _to_iso(row[6]),
            "updated_at": _to_iso(row[7]),
        }

    def create_user(
        self,
        email: str,
        password_hash: str,
        *,
        display_name: str = "",
        role: str = "user",
    ) -> dict[str, Any]:
        clean_email = str(email or "").strip().lower()
        clean_role = str(role or "user").strip().lower()
        if clean_role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Expected one of {sorted(VALID_ROLES)}.")

        user_id = str(uuid.uuid4())
        now_iso = _utc_now_iso()
        clean_name = str(display_name or "").strip()[:100]

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                INSERT INTO users (id, email, password_hash, display_name, role, is_active, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id, email, password_hash, display_name, role, is_active, created_at, updated_at;
            """

            def _op(conn: Any) -> dict[str, Any]:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (user_id, clean_email, password_hash, clean_name, clean_role, True, now_iso, now_iso),
                    )
                    row = cur.fetchone()
                return self._row_to_user(row)

            try:
                return self._run_pg(db_url, _op)
            except Exception as exc:
                if getattr(exc, "pgcode", None) == "23505" or "unique" in str(exc).lower():
                    raise DuplicateEmailError("An account with this email already exists.") from exc
                raise

        with self._sqlite_conn() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO users (id, email, password_hash, display_name, role, is_active, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (user_id, clean_email, password_hash, clean_name, clean_role, 1, now_iso, now_iso),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateEmailError("An account with this email already exists.") from exc
            row = conn.execute(
                "SELECT id, email, password_hash, display_name, role, is_active, created_at, updated_at FROM users WHERE id = ?;",
                (user_id,),
            ).fetchone()
            return self._row_to_user(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        clean_email = str(email or "").strip().lower()
        if not clean_email:
            return None

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                SELECT id, email, password_hash, display_name, role, is_active, created_at, updated_at
                FROM users
                WHERE email = %s;
            """

            def _op(conn: Any) -> dict[str, Any] | None:
                with conn.cursor() as cur:
                    cur.execute(sql, (clean_email,))
                    row = cur.fetchone()
                return self._row_to_user(row) if row else None

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            row = conn.execute(
                """
                SELECT id, email, password_hash, display_name, role, is_active, created_at, updated_at
                FROM users
                WHERE email = ?;
                """,
                (clean_email,),
            ).fetchone()
            return self._row_to_user(row) if row else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        if not user_id:
            return None

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                SELECT id, email, password_hash, display_name, role, is_active, created_at, updated_at
                FROM users
                WHERE id = %s;
            """

            def _op(conn: Any) -> dict[str, Any] | None:
                with conn.cursor() as cur:
                    cur.execute(sql, (user_id,))
                    row = cur.fetchone()
                return self._row_to_user(row) if row else None

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            row = conn.execute(
                """
                SELECT id, email, password_hash, display_name, role, is_active, created_at, updated_at
                FROM users
                WHERE id = ?;
                """,
                (user_id,),
            ).fetchone()
            return self._row_to_user(row) if row else None

    # -----------------------------------------------------------------------
    # Refresh Tokens
    # -----------------------------------------------------------------------
    def store_refresh_token(
        self,
        token_id: str,
        user_id: str,
        token_hash: str,
        expires_at: datetime,
    ) -> None:
        now_iso = _utc_now_iso()
        exp_iso = _to_iso(expires_at)

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                INSERT INTO refresh_tokens (id, user_id, token_hash, expires_at, revoked, created_at)
                VALUES (%s, %s, %s, %s, FALSE, %s);
            """

            def _op(conn: Any) -> None:
                with conn.cursor() as cur:
                    cur.execute(sql, (token_id, user_id, token_hash, exp_iso, now_iso))

            self._run_pg(db_url, _op)
            return

        with self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO refresh_tokens (id, user_id, token_hash, expires_at, revoked, created_at)
                VALUES (?, ?, ?, ?, 0, ?);
                """,
                (token_id, user_id, token_hash, exp_iso, now_iso),
            )

    def get_refresh_token_by_hash(self, token_hash: str) -> dict[str, Any] | None:
        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                SELECT id, user_id, token_hash, expires_at, revoked, created_at
                FROM refresh_tokens
                WHERE token_hash = %s;
            """

            def _op(conn: Any) -> dict[str, Any] | None:
                with conn.cursor() as cur:
                    cur.execute(sql, (token_hash,))
                    row = cur.fetchone()
                if not row:
                    return None
                return {
                    "id": str(row[0]),
                    "user_id": str(row[1]),
                    "token_hash": str(row[2]),
                    "expires_at": _to_iso(row[3]),
                    "revoked": bool(row[4]),
                    "created_at": _to_iso(row[5]),
                }

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            row = conn.execute(
                """
                SELECT id, user_id, token_hash, expires_at, revoked, created_at
                FROM refresh_tokens
                WHERE token_hash = ?;
                """,
                (token_hash,),
            ).fetchone()
            if not row:
                return None
            return {
                "id": str(row[0]),
                "user_id": str(row[1]),
                "token_hash": str(row[2]),
                "expires_at": _to_iso(row[3]),
                "revoked": bool(row[4]),
                "created_at": _to_iso(row[5]),
            }

    def revoke_refresh_token_by_hash(self, token_hash: str) -> bool:
        db_url = self._resolve_pg_url()
        if db_url:
            def _op(conn: Any) -> bool:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE refresh_tokens SET revoked = TRUE WHERE token_hash = %s AND revoked = FALSE;",
                        (token_hash,),
                    )
                    return cur.rowcount > 0

            return bool(self._run_pg(db_url, _op))

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE token_hash = ? AND revoked = 0;",
                (token_hash,),
            )
            return cur.rowcount > 0

    def revoke_all_user_refresh_tokens(self, user_id: str) -> int:
        db_url = self._resolve_pg_url()
        if db_url:
            def _op(conn: Any) -> int:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE refresh_tokens SET revoked = TRUE WHERE user_id = %s AND revoked = FALSE;",
                        (user_id,),
                    )
                    return int(cur.rowcount)

            return int(self._run_pg(db_url, _op))

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE user_id = ? AND revoked = 0;",
                (user_id,),
            )
            return int(cur.rowcount)

    # -----------------------------------------------------------------------
    # Chat Conversations & Messages (strictly scoped by user_id)
    # -----------------------------------------------------------------------
    def create_conversation(
        self,
        user_id: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        conv_id = str(uuid.uuid4())
        clean_title = _normalize_title(title)
        now_iso = _utc_now_iso()

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                INSERT INTO chat_conversations (id, user_id, title, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, title, created_at, updated_at;
            """

            def _op(conn: Any) -> dict[str, Any]:
                with conn.cursor() as cur:
                    cur.execute(sql, (conv_id, user_id, clean_title, now_iso, now_iso))
                    row = cur.fetchone()
                return {
                    "id": str(row[0]),
                    "title": str(row[1]),
                    "message_count": 0,
                    "last_message_preview": "",
                    "created_at": _to_iso(row[2]),
                    "updated_at": _to_iso(row[3]),
                }

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO chat_conversations (id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (conv_id, user_id, clean_title, now_iso, now_iso),
            )
            return {
                "id": conv_id,
                "title": clean_title,
                "message_count": 0,
                "last_message_preview": "",
                "created_at": now_iso,
                "updated_at": now_iso,
            }

    def list_conversations(
        self,
        user_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        db_url = self._resolve_pg_url()
        if db_url:
            count_sql = "SELECT COUNT(*) FROM chat_conversations WHERE user_id = %s;"
            list_sql = """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.conversation_id = c.id) AS message_count,
                    (SELECT m.content FROM chat_messages m WHERE m.conversation_id = c.id ORDER BY m.created_at DESC, m.id DESC LIMIT 1) AS last_preview
                FROM chat_conversations c
                WHERE c.user_id = %s
                ORDER BY c.updated_at DESC, c.created_at DESC
                LIMIT %s OFFSET %s;
            """

            def _op(conn: Any) -> tuple[int, list[dict[str, Any]]]:
                with conn.cursor() as cur:
                    cur.execute(count_sql, (user_id,))
                    total = int(cur.fetchone()[0])
                    cur.execute(list_sql, (user_id, int(limit), int(offset)))
                    rows = cur.fetchall()
                items = [
                    {
                        "id": str(r[0]),
                        "title": str(r[1]),
                        "created_at": _to_iso(r[2]),
                        "updated_at": _to_iso(r[3]),
                        "message_count": int(r[4] or 0),
                        "last_message_preview": str(r[5] or "")[:140],
                    }
                    for r in rows
                ]
                return total, items

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chat_conversations WHERE user_id = ?;",
                    (user_id,),
                ).fetchone()[0]
            )
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.conversation_id = c.id) AS message_count,
                    (SELECT m.content FROM chat_messages m WHERE m.conversation_id = c.id ORDER BY m.created_at DESC, m.id DESC LIMIT 1) AS last_preview
                FROM chat_conversations c
                WHERE c.user_id = ?
                ORDER BY c.updated_at DESC, c.created_at DESC
                LIMIT ? OFFSET ?;
                """,
                (user_id, int(limit), int(offset)),
            ).fetchall()
            items = [
                {
                    "id": str(r[0]),
                    "title": str(r[1]),
                    "created_at": _to_iso(r[2]),
                    "updated_at": _to_iso(r[3]),
                    "message_count": int(r[4] or 0),
                    "last_message_preview": str(r[5] or "")[:140],
                }
                for r in rows
            ]
            return total, items

    def get_conversation(
        self,
        user_id: str,
        conversation_id: str,
    ) -> dict[str, Any] | None:
        db_url = self._resolve_pg_url()
        if db_url:
            conv_sql = """
                SELECT id, title, created_at, updated_at
                FROM chat_conversations
                WHERE id = %s AND user_id = %s;
            """
            msg_sql = """
                SELECT id, role, content, retrieved_products, grounded, created_at
                FROM chat_messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC, id ASC;
            """

            def _op(conn: Any) -> dict[str, Any] | None:
                with conn.cursor() as cur:
                    cur.execute(conv_sql, (conversation_id, user_id))
                    conv = cur.fetchone()
                    if not conv:
                        return None
                    cur.execute(msg_sql, (conversation_id,))
                    msg_rows = cur.fetchall()
                return {
                    "id": str(conv[0]),
                    "title": str(conv[1]),
                    "created_at": _to_iso(conv[2]),
                    "updated_at": _to_iso(conv[3]),
                    "messages": [
                        {
                            "id": int(m[0]),
                            "role": str(m[1]),
                            "content": str(m[2]),
                            "retrieved_products": _parse_json_list(m[3]),
                            "grounded": None if m[4] is None else bool(m[4]),
                            "created_at": _to_iso(m[5]),
                        }
                        for m in msg_rows
                    ],
                }

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            conv = conn.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM chat_conversations
                WHERE id = ? AND user_id = ?;
                """,
                (conversation_id, user_id),
            ).fetchone()
            if not conv:
                return None
            msg_rows = conn.execute(
                """
                SELECT id, role, content, retrieved_products, grounded, created_at
                FROM chat_messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, id ASC;
                """,
                (conversation_id,),
            ).fetchall()
            return {
                "id": str(conv[0]),
                "title": str(conv[1]),
                "created_at": _to_iso(conv[2]),
                "updated_at": _to_iso(conv[3]),
                "messages": [
                    {
                        "id": int(m[0]),
                        "role": str(m[1]),
                        "content": str(m[2]),
                        "retrieved_products": _parse_json_list(m[3]),
                        "grounded": None if m[4] is None else bool(m[4]),
                        "created_at": _to_iso(m[5]),
                    }
                    for m in msg_rows
                ],
            }

    def rename_conversation(
        self,
        user_id: str,
        conversation_id: str,
        title: str,
    ) -> dict[str, Any] | None:
        clean_title = _normalize_title(title)
        now_iso = _utc_now_iso()

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                UPDATE chat_conversations
                SET title = %s, updated_at = %s
                WHERE id = %s AND user_id = %s
                RETURNING
                    id,
                    title,
                    created_at,
                    updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.conversation_id = chat_conversations.id),
                    (SELECT m.content FROM chat_messages m WHERE m.conversation_id = chat_conversations.id ORDER BY m.created_at DESC, m.id DESC LIMIT 1);
            """

            def _op(conn: Any) -> dict[str, Any] | None:
                with conn.cursor() as cur:
                    cur.execute(sql, (clean_title, now_iso, conversation_id, user_id))
                    row = cur.fetchone()
                if not row:
                    return None
                return {
                    "id": str(row[0]),
                    "title": str(row[1]),
                    "created_at": _to_iso(row[2]),
                    "updated_at": _to_iso(row[3]),
                    "message_count": int(row[4] or 0),
                    "last_message_preview": str(row[5] or "")[:140],
                }

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                """
                UPDATE chat_conversations
                SET title = ?, updated_at = ?
                WHERE id = ? AND user_id = ?;
                """,
                (clean_title, now_iso, conversation_id, user_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.conversation_id = c.id),
                    (SELECT m.content FROM chat_messages m WHERE m.conversation_id = c.id ORDER BY m.created_at DESC, m.id DESC LIMIT 1)
                FROM chat_conversations c
                WHERE c.id = ? AND c.user_id = ?;
                """,
                (conversation_id, user_id),
            ).fetchone()
            return {
                "id": str(row[0]),
                "title": str(row[1]),
                "created_at": _to_iso(row[2]),
                "updated_at": _to_iso(row[3]),
                "message_count": int(row[4] or 0),
                "last_message_preview": str(row[5] or "")[:140],
            }

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        db_url = self._resolve_pg_url()
        if db_url:
            def _op(conn: Any) -> bool:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM chat_conversations WHERE id = %s AND user_id = %s;",
                        (conversation_id, user_id),
                    )
                    return cur.rowcount > 0

            return bool(self._run_pg(db_url, _op))

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM chat_conversations WHERE id = ? AND user_id = ?;",
                (conversation_id, user_id),
            )
            return cur.rowcount > 0

    def get_recent_messages_for_rag(
        self,
        user_id: str,
        conversation_id: str,
        *,
        max_messages: int = config.CHAT_HISTORY_CONTEXT_TURNS,
    ) -> list[dict[str, str]] | None:
        """Verify ownership and return up to `max_messages` recent turns in chronological order."""
        conv = self.get_conversation(user_id=user_id, conversation_id=conversation_id)
        if conv is None:
            return None
        messages = conv["messages"]
        if max_messages > 0 and len(messages) > max_messages:
            messages = messages[-max_messages:]
        return [{"role": m["role"], "content": m["content"]} for m in messages]

    def append_conversation_turn(
        self,
        user_id: str,
        conversation_id: str,
        *,
        user_content: str,
        assistant_content: str,
        retrieved_products: list[dict[str, Any]] | None = None,
        grounded: bool | None = None,
    ) -> dict[str, Any]:
        """Atomically persist a user + assistant message pair and update conversation metadata."""
        now_user = _utc_now_iso()
        now_assistant = _utc_now_iso()
        products_json = json.dumps(retrieved_products or [], ensure_ascii=False, default=str)
        auto_title = auto_title_from_query(user_content)

        db_url = self._resolve_pg_url()
        if db_url:
            def _op(conn: Any) -> dict[str, Any]:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT title FROM chat_conversations WHERE id = %s AND user_id = %s;",
                        (conversation_id, user_id),
                    )
                    row = cur.fetchone()
                    if not row:
                        raise ConversationNotFoundError(f"Conversation '{conversation_id}' not found.")
                    current_title = str(row[0] or "")
                    new_title = auto_title if current_title == DEFAULT_CONVERSATION_TITLE else current_title

                    cur.execute(
                        """
                        INSERT INTO chat_messages (conversation_id, role, content, retrieved_products, grounded, created_at)
                        VALUES (%s, 'user', %s, '[]'::jsonb, NULL, %s)
                        RETURNING id;
                        """,
                        (conversation_id, user_content, now_user),
                    )
                    user_msg_id = int(cur.fetchone()[0])

                    cur.execute(
                        """
                        INSERT INTO chat_messages (conversation_id, role, content, retrieved_products, grounded, created_at)
                        VALUES (%s, 'assistant', %s, %s::jsonb, %s, %s)
                        RETURNING id;
                        """,
                        (conversation_id, assistant_content, products_json, grounded, now_assistant),
                    )
                    assistant_msg_id = int(cur.fetchone()[0])

                    cur.execute(
                        """
                        UPDATE chat_conversations
                        SET title = %s, updated_at = %s
                        WHERE id = %s AND user_id = %s;
                        """,
                        (new_title, now_assistant, conversation_id, user_id),
                    )
                return {
                    "conversation_id": conversation_id,
                    "title": new_title,
                    "user_message_id": user_msg_id,
                    "assistant_message_id": assistant_msg_id,
                }

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT title FROM chat_conversations WHERE id = ? AND user_id = ?;",
                (conversation_id, user_id),
            ).fetchone()
            if not row:
                raise ConversationNotFoundError(f"Conversation '{conversation_id}' not found.")
            current_title = str(row[0] or "")
            new_title = auto_title if current_title == DEFAULT_CONVERSATION_TITLE else current_title

            cur_u = conn.execute(
                """
                INSERT INTO chat_messages (conversation_id, role, content, retrieved_products, grounded, created_at)
                VALUES (?, 'user', ?, '[]', NULL, ?);
                """,
                (conversation_id, user_content, now_user),
            )
            user_msg_id = int(cur_u.lastrowid)

            grounded_int = None if grounded is None else (1 if grounded else 0)
            cur_a = conn.execute(
                """
                INSERT INTO chat_messages (conversation_id, role, content, retrieved_products, grounded, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?);
                """,
                (conversation_id, assistant_content, products_json, grounded_int, now_assistant),
            )
            assistant_msg_id = int(cur_a.lastrowid)

            conn.execute(
                """
                UPDATE chat_conversations
                SET title = ?, updated_at = ?
                WHERE id = ? AND user_id = ?;
                """,
                (new_title, now_assistant, conversation_id, user_id),
            )
            return {
                "conversation_id": conversation_id,
                "title": new_title,
                "user_message_id": user_msg_id,
                "assistant_message_id": assistant_msg_id,
            }

    # -----------------------------------------------------------------------
    # Search History (strictly scoped by user_id)
    # -----------------------------------------------------------------------
    @staticmethod
    def _row_to_search_item(row: tuple[Any, ...] | sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row[0]),
            "query": str(row[1]),
            "intent": row[2],
            "route": row[3],
            "method": row[4],
            "category": row[5],
            "max_price": None if row[6] is None else float(row[6]),
            "result_count": int(row[7] or 0),
            "conversation_id": row[8],
            "created_at": _to_iso(row[9]),
        }

    def record_search(
        self,
        user_id: str,
        query: str,
        *,
        intent: str | None = None,
        route: str | None = None,
        method: str | None = None,
        category: str | None = None,
        max_price: float | None = None,
        result_count: int = 0,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        clean_query = str(query or "").strip()
        now_iso = _utc_now_iso()

        db_url = self._resolve_pg_url()
        if db_url:
            sql = """
                INSERT INTO search_history (
                    user_id, query, intent, route, method, category, max_price, result_count, conversation_id, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id, query, intent, route, method, category, max_price, result_count, conversation_id, created_at;
            """

            def _op(conn: Any) -> dict[str, Any]:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (
                            user_id,
                            clean_query,
                            intent,
                            route,
                            method,
                            category,
                            max_price,
                            int(result_count),
                            conversation_id,
                            now_iso,
                        ),
                    )
                    row = cur.fetchone()
                return self._row_to_search_item(row)

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO search_history (
                    user_id, query, intent, route, method, category, max_price, result_count, conversation_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    user_id,
                    clean_query,
                    intent,
                    route,
                    method,
                    category,
                    max_price,
                    int(result_count),
                    conversation_id,
                    now_iso,
                ),
            )
            entry_id = int(cur.lastrowid)
            row = conn.execute(
                """
                SELECT id, query, intent, route, method, category, max_price, result_count, conversation_id, created_at
                FROM search_history
                WHERE id = ?;
                """,
                (entry_id,),
            ).fetchone()
            return self._row_to_search_item(row)

    def list_search_history(
        self,
        user_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        db_url = self._resolve_pg_url()
        if db_url:
            count_sql = "SELECT COUNT(*) FROM search_history WHERE user_id = %s;"
            list_sql = """
                SELECT id, query, intent, route, method, category, max_price, result_count, conversation_id, created_at
                FROM search_history
                WHERE user_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s OFFSET %s;
            """

            def _op(conn: Any) -> tuple[int, list[dict[str, Any]]]:
                with conn.cursor() as cur:
                    cur.execute(count_sql, (user_id,))
                    total = int(cur.fetchone()[0])
                    cur.execute(list_sql, (user_id, int(limit), int(offset)))
                    rows = cur.fetchall()
                return total, [self._row_to_search_item(r) for r in rows]

            return self._run_pg(db_url, _op)

        with self._sqlite_conn() as conn:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM search_history WHERE user_id = ?;",
                    (user_id,),
                ).fetchone()[0]
            )
            rows = conn.execute(
                """
                SELECT id, query, intent, route, method, category, max_price, result_count, conversation_id, created_at
                FROM search_history
                WHERE user_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?;
                """,
                (user_id, int(limit), int(offset)),
            ).fetchall()
            return total, [self._row_to_search_item(r) for r in rows]

    def get_latest_search(self, user_id: str) -> dict[str, Any] | None:
        _, items = self.list_search_history(user_id, limit=1, offset=0)
        return items[0] if items else None

    def delete_search_entry(self, user_id: str, search_id: int) -> bool:
        db_url = self._resolve_pg_url()
        if db_url:
            def _op(conn: Any) -> bool:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM search_history WHERE id = %s AND user_id = %s;",
                        (int(search_id), user_id),
                    )
                    return cur.rowcount > 0

            return bool(self._run_pg(db_url, _op))

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM search_history WHERE id = ? AND user_id = ?;",
                (int(search_id), user_id),
            )
            return cur.rowcount > 0

    def clear_search_history(self, user_id: str) -> int:
        db_url = self._resolve_pg_url()
        if db_url:
            def _op(conn: Any) -> int:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM search_history WHERE user_id = %s;",
                        (user_id,),
                    )
                    return int(cur.rowcount)

            return int(self._run_pg(db_url, _op))

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM search_history WHERE user_id = ?;",
                (user_id,),
            )
            return int(cur.rowcount)


_STORE_LOCK = threading.Lock()
_DEFAULT_USER_STORE: UserStore | None = None


def get_user_store() -> UserStore:
    """Return process-wide singleton UserStore."""
    global _DEFAULT_USER_STORE
    if _DEFAULT_USER_STORE is None:
        with _STORE_LOCK:
            if _DEFAULT_USER_STORE is None:
                _DEFAULT_USER_STORE = UserStore()
    return _DEFAULT_USER_STORE


def set_user_store(store: UserStore | None) -> None:
    """Override or reset the process-wide UserStore (useful in tests)."""
    global _DEFAULT_USER_STORE
    with _STORE_LOCK:
        _DEFAULT_USER_STORE = store
