"""Query logging and active-learning feedback persistence.

Persists routed query logs (`query_logs`) and feedback labels (`feedback_labels`)
to PostgreSQL whenever `DATABASE_URL` is configured, with automatic schema setup,
connection pooling + stale-connection recovery (for Neon serverless Postgres),
and thread/process-safe local JSONL/CSV fallback when running without a database.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Iterator

import pandas as pd

from catalogsearch import config
from catalogsearch.data_collection.label_queries import (
    VALID_LABELS,
    add_labeled_query,
    load_intent_dataset,
)
from catalogsearch.data_collection.load_products import apply_schema

logger = logging.getLogger(__name__)

QUERY_LOG_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "session_id",
    "query",
    "intent",
    "confidence",
    "route",
    "latency_ms",
    "low_confidence",
)

# Process-wide locks and lazy PostgreSQL connection pools (keyed by DSN)
_POOL_LOCK = threading.Lock()
_POOLS: dict[str, Any] = {}
_SCHEMA_INITIALIZED_URLS: set[str] = set()

_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _get_thread_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[resolved] = lock
        return lock


@contextmanager
def _locked_file_access(target_path: Path) -> Iterator[None]:
    """Serialize both threads and OS processes accessing a local log/CSV file."""
    resolved_target = target_path.resolve()
    digest = hashlib.sha256(str(resolved_target).encode("utf-8")).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"catalogsearch_{digest}.lock"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    thread_lock = _get_thread_lock(resolved_target)

    with thread_lock:
        with lock_path.open("a+b") as lock_fh:
            if os.name == "nt":
                import msvcrt

                lock_fh.seek(0, os.SEEK_END)
                if lock_fh.tell() == 0:
                    lock_fh.write(b"\0")
                    lock_fh.flush()
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _should_use_postgres(
    database_url: str | None,
    file_path: Path,
    default_path: Path,
) -> str | None:
    """Resolve whether PostgreSQL should be used for a given call.

    - Explicit non-empty `database_url` -> use Postgres.
    - Explicit empty string `database_url=""` -> force local file fallback.
    - `database_url is None`: if caller explicitly passed a custom non-default
      `file_path` (e.g., `tmp_path` in unit tests), honor the file path;
      otherwise use `config.DATABASE_URL` if configured.
    """
    if database_url is not None:
        cleaned = database_url.strip()
        return cleaned or None

    if Path(file_path).resolve() != Path(default_path).resolve():
        return None

    env_url = (config.DATABASE_URL or "").strip()
    return env_url or None


def _get_pool(db_url: str) -> Any:
    with _POOL_LOCK:
        pool = _POOLS.get(db_url)
        if pool is None:
            from psycopg2.pool import ThreadedConnectionPool

            pool = ThreadedConnectionPool(
                minconn=1,
                maxconn=5,
                dsn=db_url,
                connect_timeout=5,
            )
            _POOLS[db_url] = pool
        return pool


def close_db_pools() -> None:
    """Close all open PostgreSQL connection pools (e.g., on FastAPI shutdown)."""
    with _POOL_LOCK:
        for pool in _POOLS.values():
            try:
                pool.closeall()
            except Exception:
                logger.debug("Ignoring error while closing PostgreSQL pool.", exc_info=True)
        _POOLS.clear()
        _SCHEMA_INITIALIZED_URLS.clear()


def _run_with_pg_connection(db_url: str, operation: Callable[[Any], Any]) -> Any:
    """Borrow a pooled psycopg2 connection and run `operation(conn)` with one stale-conn retry."""
    import psycopg2

    pool = _get_pool(db_url)
    last_exc: Exception | None = None

    for attempt in range(2):
        conn = pool.getconn()
        broken = False
        try:
            if getattr(conn, "closed", 0):
                broken = True
                raise psycopg2.InterfaceError("Pooled PostgreSQL connection is closed.")
            result = operation(conn)
            conn.commit()
            return result
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            broken = True
            last_exc = exc
            if attempt == 0:
                logger.debug("Retrying PostgreSQL operation after stale/dropped connection: %s", exc)
                continue
            raise
        except Exception:
            if not getattr(conn, "closed", 0):
                try:
                    conn.rollback()
                except Exception:
                    broken = True
            raise
        finally:
            try:
                pool.putconn(conn, close=broken)
            except Exception:
                logger.debug("Failed returning PostgreSQL connection to pool.", exc_info=True)

    assert last_exc is not None
    raise last_exc


def ensure_monitoring_tables(
    database_url: str | None = None,
    schema_path: Path = config.DB_SCHEMA_PATH,
) -> bool:
    """Ensure PostgreSQL tables (`products`, `query_logs`, `feedback_labels`) exist once per DSN."""
    db_url = (database_url if database_url is not None else config.DATABASE_URL).strip()
    if not db_url:
        return False

    if db_url in _SCHEMA_INITIALIZED_URLS:
        return True

    with _POOL_LOCK:
        if db_url in _SCHEMA_INITIALIZED_URLS:
            return True

    def _apply(conn: Any) -> None:
        apply_schema(conn, schema_path=schema_path)

    _run_with_pg_connection(db_url, _apply)
    with _POOL_LOCK:
        _SCHEMA_INITIALIZED_URLS.add(db_url)
    return True


def _write_query_event_jsonl(event: dict[str, Any], log_path: Path) -> None:
    with _locked_file_access(log_path):
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def _insert_query_event_postgres(event: dict[str, Any], db_url: str) -> None:
    ensure_monitoring_tables(database_url=db_url)
    insert_sql = """
        INSERT INTO query_logs (
            session_id, query, intent, confidence, route, latency_ms, low_confidence, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
    """

    def _op(conn: Any) -> None:
        with conn.cursor() as cur:
            cur.execute(
                insert_sql,
                (
                    event["session_id"],
                    event["query"],
                    event["intent"],
                    event["confidence"],
                    event["route"],
                    event["latency_ms"],
                    event["low_confidence"],
                    event["timestamp"],
                ),
            )

    _run_with_pg_connection(db_url, _op)


def log_query_event(
    query: str,
    intent: str,
    confidence: float,
    latency_ms: float,
    session_id: str = "default",
    route: str | None = None,
    log_path: Path = config.QUERY_LOG_PATH,
    timestamp: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Persist a single routed query record to PostgreSQL (if configured) or JSONL locally."""
    event = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "session_id": str(session_id),
        "query": str(query),
        "intent": str(intent),
        "confidence": round(float(confidence), 4),
        "route": route or ("retrieval" if intent == "search" else "rag"),
        "latency_ms": round(float(latency_ms), 2),
        "low_confidence": bool(float(confidence) < config.LOW_CONFIDENCE_THRESHOLD),
    }

    db_url = _should_use_postgres(database_url, log_path, config.QUERY_LOG_PATH)
    if db_url:
        try:
            _insert_query_event_postgres(event, db_url)
            return event
        except Exception as exc:
            logger.warning(
                "PostgreSQL query_logs write failed (%s); falling back to local JSONL %s.",
                exc,
                log_path,
            )

    _write_query_event_jsonl(event, log_path)
    return event


def _coerce_query_logs_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(QUERY_LOG_COLUMNS))

    df = pd.DataFrame(rows)
    for col in QUERY_LOG_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[list(QUERY_LOG_COLUMNS)]
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")
    df["low_confidence"] = df["low_confidence"].astype(bool)
    return df


def _load_query_logs_postgres(
    db_url: str,
    limit: int | None = None,
    since: datetime | None = None,
) -> pd.DataFrame:
    ensure_monitoring_tables(database_url=db_url)

    params: list[Any] = []
    where_clause = ""
    if since is not None:
        since_utc = since if since.tzinfo is not None else since.replace(tzinfo=timezone.utc)
        where_clause = "WHERE created_at >= %s"
        params.append(since_utc)

    if limit is not None and limit > 0:
        sql = f"""
            SELECT created_at, session_id, query, intent, confidence, route, latency_ms, low_confidence
            FROM (
                SELECT id, created_at, session_id, query, intent, confidence, route, latency_ms, low_confidence
                FROM query_logs
                {where_clause}
                ORDER BY created_at DESC, id DESC
                LIMIT %s
            ) recent
            ORDER BY created_at ASC, id ASC;
        """
        params.append(int(limit))
    else:
        sql = f"""
            SELECT created_at, session_id, query, intent, confidence, route, latency_ms, low_confidence
            FROM query_logs
            {where_clause}
            ORDER BY created_at ASC, id ASC;
        """

    def _op(conn: Any) -> list[dict[str, Any]]:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            records = cur.fetchall()
        return [
            {
                "timestamp": row[0],
                "session_id": row[1],
                "query": row[2],
                "intent": row[3],
                "confidence": row[4],
                "route": row[5],
                "latency_ms": row[6],
                "low_confidence": row[7],
            }
            for row in records
        ]

    rows = _run_with_pg_connection(db_url, _op)
    return _coerce_query_logs_df(rows)


def _load_query_logs_jsonl(
    log_path: Path,
    limit: int | None = None,
    since: datetime | None = None,
) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=list(QUERY_LOG_COLUMNS))

    rows: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue

    df = _coerce_query_logs_df(rows)
    if df.empty:
        return df

    if since is not None:
        since_ts = pd.Timestamp(since)
        if since_ts.tzinfo is None:
            since_ts = since_ts.tz_localize("UTC")
        else:
            since_ts = since_ts.tz_convert("UTC")
        df = df[df["timestamp"] >= since_ts]

    if limit is not None and limit > 0 and len(df) > limit:
        df = df.tail(int(limit))

    return df.reset_index(drop=True)


def load_query_logs(
    log_path: Path = config.QUERY_LOG_PATH,
    database_url: str | None = None,
    limit: int | None = None,
    since: datetime | None = None,
) -> pd.DataFrame:
    """Read query logs from PostgreSQL (if configured) or JSONL into a typed DataFrame."""
    db_url = _should_use_postgres(database_url, log_path, config.QUERY_LOG_PATH)
    if db_url:
        try:
            return _load_query_logs_postgres(db_url, limit=limit, since=since)
        except Exception as exc:
            logger.warning(
                "PostgreSQL query_logs read failed (%s); falling back to local JSONL %s.",
                exc,
                log_path,
            )

    return _load_query_logs_jsonl(log_path, limit=limit, since=since)


def _upsert_feedback_postgres(query: str, label: str, source: str, db_url: str) -> int:
    ensure_monitoring_tables(database_url=db_url)
    upsert_sql = """
        INSERT INTO feedback_labels (query, label, source)
        VALUES (%s, %s, %s)
        ON CONFLICT (query) DO UPDATE SET
            label = EXCLUDED.label,
            source = EXCLUDED.source,
            updated_at = now();
    """
    count_sql = "SELECT COUNT(*) FROM feedback_labels;"

    def _op(conn: Any) -> int:
        with conn.cursor() as cur:
            cur.execute(upsert_sql, (query, label, source))
            cur.execute(count_sql)
            row = cur.fetchone()
            return int(row[0]) if row else 0

    return int(_run_with_pg_connection(db_url, _op))


def save_feedback_label(
    query: str,
    label: str,
    *,
    source: str = "api_feedback",
    database_url: str | None = None,
    csv_path: Path = config.INTENT_QUERIES_PATH,
    csv_writer: Callable[[str, str], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Persist an active-learning feedback label to PostgreSQL or file-locked CSV fallback."""
    clean_query = str(query or "").strip()
    clean_label = str(label or "").strip().lower()
    if not clean_query:
        raise ValueError("Query cannot be empty.")
    if clean_label not in VALID_LABELS:
        raise ValueError(f"Label must be one of {sorted(VALID_LABELS)}, got '{label}'.")

    db_url = _should_use_postgres(database_url, csv_path, config.INTENT_QUERIES_PATH)
    if db_url:
        try:
            count = _upsert_feedback_postgres(clean_query, clean_label, source, db_url)
            return {
                "saved": True,
                "query": clean_query,
                "label": clean_label,
                "dataset_size": count,
                "storage": "postgres",
            }
        except Exception as exc:
            logger.warning(
                "PostgreSQL feedback_labels write failed (%s); falling back to local CSV %s.",
                exc,
                csv_path,
            )

    with _locked_file_access(csv_path):
        if csv_writer is not None:
            df = csv_writer(clean_query, clean_label)
        else:
            df = add_labeled_query(clean_query, clean_label, path=csv_path)

    return {
        "saved": True,
        "query": clean_query,
        "label": clean_label,
        "dataset_size": int(len(df)),
        "storage": "csv",
    }


def load_feedback_labels(
    database_url: str | None = None,
    csv_path: Path = config.INTENT_QUERIES_PATH,
) -> pd.DataFrame:
    """Load saved feedback labels from PostgreSQL (if configured) or local CSV."""
    db_url = _should_use_postgres(database_url, csv_path, config.INTENT_QUERIES_PATH)
    if db_url:
        try:
            ensure_monitoring_tables(database_url=db_url)
            sql = """
                SELECT query, label, source, created_at, updated_at
                FROM feedback_labels
                ORDER BY updated_at ASC, id ASC;
            """

            def _op(conn: Any) -> list[dict[str, Any]]:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    records = cur.fetchall()
                return [
                    {
                        "query": row[0],
                        "label": row[1],
                        "source": row[2],
                        "created_at": row[3],
                        "updated_at": row[4],
                    }
                    for row in records
                ]

            rows = _run_with_pg_connection(db_url, _op)
            if not rows:
                return pd.DataFrame(columns=["query", "label", "source", "created_at", "updated_at"])
            df = pd.DataFrame(rows)
            df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True, errors="coerce")
            return df
        except Exception as exc:
            logger.warning(
                "PostgreSQL feedback_labels read failed (%s); falling back to local CSV %s.",
                exc,
                csv_path,
            )

    return load_intent_dataset(csv_path)


def _finite_round(value: Any, digits: int) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def summarize_query_logs(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level operational summary metrics over query logs."""
    if df.empty:
        return {
            "total_queries": 0,
            "intent_counts": {"search": 0, "info": 0},
            "search_ratio": None,
            "mean_confidence": None,
            "low_confidence_count": 0,
            "low_confidence_rate": 0.0,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
        }

    counts = df["intent"].value_counts().to_dict()
    total = int(len(df))
    search_count = int(counts.get("search", 0))
    low_mask = df["confidence"] < config.LOW_CONFIDENCE_THRESHOLD
    low_count = int(low_mask.sum())

    return {
        "total_queries": total,
        "intent_counts": {
            "search": search_count,
            "info": int(counts.get("info", 0)),
        },
        "search_ratio": round(search_count / total, 4),
        "mean_confidence": _finite_round(df["confidence"].mean(), 4),
        "low_confidence_count": low_count,
        "low_confidence_rate": round(low_count / total, 4),
        "p50_latency_ms": _finite_round(df["latency_ms"].median(), 2),
        "p95_latency_ms": _finite_round(df["latency_ms"].quantile(0.95), 2),
    }
