"""Unit tests for query logging, PostgreSQL persistence, file locking, and drift monitoring."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from catalogsearch import config
from catalogsearch.monitoring import drift as drift_mod
from catalogsearch.monitoring.drift import (
    DRIFT_DETECTED_EXIT_CODE,
    compute_psi,
    detect_drift,
    filter_demo_sessions,
    flag_low_confidence_queries,
    intent_distribution_over_time,
    load_baseline_from_model_metadata,
    run_confidence_drift_tests,
    run_intent_proportion_tests,
    select_drift_window,
)
from catalogsearch.monitoring import query_logger as ql_mod
from catalogsearch.monitoring.query_logger import (
    close_db_pools,
    load_feedback_labels,
    load_query_logs,
    log_query_event,
    save_feedback_label,
    summarize_query_logs,
)


# ---------------------------------------------------------------------------
# Fake PostgreSQL pool for deterministic unit testing of Postgres persistence
# ---------------------------------------------------------------------------
class _FakeCursor:
    def __init__(self, conn: "_FakeConnection") -> None:
        self.conn = conn
        self._results: list[tuple[Any, ...]] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        self.conn.executed_sql.append((sql.strip(), params))
        if self.conn.fail_remaining > 0:
            self.conn.fail_remaining -= 1
            import psycopg2

            raise psycopg2.OperationalError("simulated transient Neon disconnect")

        sql_low = " ".join(sql.lower().split())
        if "create table" in sql_low:
            self.conn.state["schema_applied"] += 1
        elif sql_low.startswith("insert into query_logs"):
            assert params is not None
            row_id = len(self.conn.state["query_logs"]) + 1
            # (session_id, query, intent, confidence, route, latency_ms, low_confidence, created_at)
            self.conn.state["query_logs"].append(
                (
                    row_id,
                    params[7],  # created_at
                    params[0],  # session_id
                    params[1],  # query
                    params[2],  # intent
                    params[3],  # confidence
                    params[4],  # route
                    params[5],  # latency_ms
                    params[6],  # low_confidence
                )
            )
        elif "from query_logs" in sql_low:
            rows = list(self.conn.state["query_logs"])
            if "where created_at >= %s" in sql_low and params:
                since_dt = pd.Timestamp(params[0])
                if since_dt.tzinfo is None:
                    since_dt = since_dt.tz_localize("UTC")
                rows = [r for r in rows if pd.Timestamp(r[1]).tz_convert("UTC") >= since_dt]
            rows.sort(key=lambda r: (pd.Timestamp(r[1]).tz_convert("UTC"), r[0]))
            if "limit %s" in sql_low and params:
                limit = int(params[-1])
                rows = rows[-limit:]
            self._results = [r[1:] for r in rows]
        elif sql_low.startswith("insert into feedback_labels"):
            assert params is not None
            q, lbl, src = params[0], params[1], params[2]
            now_iso = datetime.now(timezone.utc).isoformat()
            existing = self.conn.state["feedback_labels"].get(q)
            created_at = existing["created_at"] if existing else now_iso
            self.conn.state["feedback_labels"][q] = {
                "query": q,
                "label": lbl,
                "source": src,
                "created_at": created_at,
                "updated_at": now_iso,
            }
        elif "select count(*) from feedback_labels" in sql_low:
            self._results = [(len(self.conn.state["feedback_labels"]),)]
        elif "from feedback_labels" in sql_low:
            self._results = [
                (v["query"], v["label"], v["source"], v["created_at"], v["updated_at"])
                for v in self.conn.state["feedback_labels"].values()
            ]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._results)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._results[0] if self._results else None


class _FakeConnection:
    def __init__(self, state: dict[str, Any], fail_remaining: int = 0) -> None:
        self.state = state
        self.fail_remaining = fail_remaining
        self.closed = 0
        self.commits = 0
        self.rollbacks = 0
        self.executed_sql: list[tuple[str, tuple[Any, ...] | None]] = []

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class _FakePool:
    def __init__(self, state: dict[str, Any], fail_first_n: int = 0) -> None:
        self.state = state
        self.fail_first_n = fail_first_n
        self.returned: list[tuple[_FakeConnection, bool]] = []
        self.closed_all = False

    def getconn(self) -> _FakeConnection:
        fail = 1 if self.fail_first_n > 0 else 0
        if self.fail_first_n > 0:
            self.fail_first_n -= 1
        return _FakeConnection(self.state, fail_remaining=fail)

    def putconn(self, conn: _FakeConnection, close: bool = False) -> None:
        if close:
            conn.closed = 1
        self.returned.append((conn, close))

    def closeall(self) -> None:
        self.closed_all = True


# ---------------------------------------------------------------------------
# Existing baseline tests (preserved intact)
# ---------------------------------------------------------------------------
def test_query_logger_roundtrip_and_summary(tmp_path: Path):
    log_path = tmp_path / "query_logs.jsonl"
    log_query_event("iphone 15 pro", "search", 0.94, 12.5, session_id="u1", log_path=log_path)
    log_query_event("best charger?", "info", 0.61, 45.2, session_id="u2", log_path=log_path)

    df = load_query_logs(log_path)
    assert len(df) == 2
    summary = summarize_query_logs(df)
    assert summary["total_queries"] == 2
    assert summary["intent_counts"] == {"search": 1, "info": 1}
    assert summary["low_confidence_count"] == 1


def test_drift_detection_healthy_vs_drifted(tmp_path: Path):
    healthy_log = tmp_path / "healthy.jsonl"
    for i in range(10):
        log_query_event(
            f"product {i}",
            "search",
            0.90,
            10.0,
            log_path=healthy_log,
            timestamp=f"2026-11-01T10:{i:02d}:00+00:00",
        )
        log_query_event(
            f"question {i}?",
            "info",
            0.88,
            30.0,
            log_path=healthy_log,
            timestamp=f"2026-11-02T10:{i:02d}:00+00:00",
        )

    df_healthy = load_query_logs(healthy_log)
    res_healthy = detect_drift(df_healthy)
    assert res_healthy["drift_detected"] is False
    assert res_healthy["status"] == "healthy"

    over_time = intent_distribution_over_time(df_healthy, freq="D")
    assert len(over_time) == 2

    # Simulate severe intent skew + confidence drop
    drifted_log = tmp_path / "drifted.jsonl"
    for i in range(20):
        log_query_event(
            f"ambiguous query {i}",
            "info" if i < 18 else "search",
            0.58,
            25.0,
            log_path=drifted_log,
        )
    df_drifted = load_query_logs(drifted_log)
    res_drifted = detect_drift(df_drifted)
    assert res_drifted["drift_detected"] is True
    assert res_drifted["retrain_recommended"] is True
    flagged = flag_low_confidence_queries(df_drifted)
    assert len(flagged) == 20


# ---------------------------------------------------------------------------
# PostgreSQL persistence, Neon retry, and graceful local fallback tests
# ---------------------------------------------------------------------------
def test_postgres_query_logs_and_feedback_persistence(monkeypatch, tmp_path: Path):
    close_db_pools()
    state: dict[str, Any] = {"schema_applied": 0, "query_logs": [], "feedback_labels": {}}
    # Fail first connection attempt once to verify automatic stale-connection retry
    fake_pool = _FakePool(state, fail_first_n=1)
    monkeypatch.setattr(ql_mod, "_get_pool", lambda _dsn: fake_pool)

    dsn = "postgresql://user:pass@ep-demo.neon.tech/catalogsearch"
    fallback_jsonl = tmp_path / "fallback.jsonl"
    fallback_csv = tmp_path / "fallback.csv"

    log_query_event(
        "iphone 15 pro",
        "search",
        0.95,
        14.2,
        session_id="web-1",
        log_path=fallback_jsonl,
        timestamp="2026-12-10T10:00:00+00:00",
        database_url=dsn,
    )
    log_query_event(
        "which laptop for ml?",
        "info",
        0.82,
        42.0,
        session_id="web-2",
        log_path=fallback_jsonl,
        timestamp="2026-12-12T10:00:00+00:00",
        database_url=dsn,
    )

    # Should have written to Postgres (not JSONL) and applied schema once
    assert not fallback_jsonl.exists()
    assert state["schema_applied"] == 1
    assert len(state["query_logs"]) == 2

    # Verify readback + since/limit filters
    all_df = load_query_logs(log_path=fallback_jsonl, database_url=dsn)
    assert len(all_df) == 2
    assert list(all_df["query"]) == ["iphone 15 pro", "which laptop for ml?"]

    recent_df = load_query_logs(
        log_path=fallback_jsonl,
        database_url=dsn,
        since=datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc),
    )
    assert len(recent_df) == 1
    assert recent_df.iloc[0]["query"] == "which laptop for ml?"

    limited_df = load_query_logs(log_path=fallback_jsonl, database_url=dsn, limit=1)
    assert len(limited_df) == 1
    assert limited_df.iloc[0]["query"] == "which laptop for ml?"

    # Feedback upsert persistence (insert -> update same query -> insert second)
    fb1 = save_feedback_label("usb-c hub", "search", database_url=dsn, csv_path=fallback_csv)
    assert fb1["storage"] == "postgres"
    assert fb1["dataset_size"] == 1
    assert not fallback_csv.exists()

    fb1_upd = save_feedback_label("usb-c hub", "info", database_url=dsn, csv_path=fallback_csv)
    assert fb1_upd["dataset_size"] == 1
    assert state["feedback_labels"]["usb-c hub"]["label"] == "info"

    fb2 = save_feedback_label("macbook air m3", "search", database_url=dsn, csv_path=fallback_csv)
    assert fb2["dataset_size"] == 2

    fb_df = load_feedback_labels(database_url=dsn, csv_path=fallback_csv)
    assert len(fb_df) == 2
    assert set(fb_df["query"]) == {"usb-c hub", "macbook air m3"}
    close_db_pools()


def test_postgres_failure_falls_back_to_local_files(monkeypatch, tmp_path: Path):
    close_db_pools()
    state: dict[str, Any] = {"schema_applied": 0, "query_logs": [], "feedback_labels": {}}
    # Always fail (more failures than retries)
    failing_pool = _FakePool(state, fail_first_n=100)
    monkeypatch.setattr(ql_mod, "_get_pool", lambda _dsn: failing_pool)

    dsn = "postgresql://broken-host/db"
    local_jsonl = tmp_path / "query_logs.jsonl"
    local_csv = tmp_path / "intent_queries.csv"

    log_query_event("pixel 9", "search", 0.91, 11.0, log_path=local_jsonl, database_url=dsn)
    assert local_jsonl.exists()
    df = load_query_logs(log_path=local_jsonl, database_url=dsn)
    assert len(df) == 1
    assert df.iloc[0]["query"] == "pixel 9"

    fb = save_feedback_label("gan charger worth it", "info", database_url=dsn, csv_path=local_csv)
    assert fb["storage"] == "csv"
    assert fb["dataset_size"] == 1
    assert local_csv.exists()
    close_db_pools()


def test_feedback_csv_file_locking_concurrent_writes(tmp_path: Path):
    csv_path = tmp_path / "intent_queries.csv"
    csv_path.write_text("query,label\n", encoding="utf-8")

    def _worker(idx: int) -> dict[str, Any]:
        return save_feedback_label(
            f"concurrent electronics query {idx}",
            "search" if idx % 2 == 0 else "info",
            database_url="",
            csv_path=csv_path,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(12)))

    assert all(r["saved"] and r["storage"] == "csv" for r in results)
    loaded = load_feedback_labels(database_url="", csv_path=csv_path)
    assert len(loaded) == 12
    # Lock files should live in system temp dir, never polluting repo/data directories
    assert not list(tmp_path.glob("*.lock"))


# ---------------------------------------------------------------------------
# Sliding window, demo filtering, dynamic baseline, statistical tests & CLI
# ---------------------------------------------------------------------------
def test_drift_sliding_window_and_demo_session_filtering():
    now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    rows: list[dict[str, Any]] = []

    # 50 healthy demo rows inside the last 7 days (must be excluded so they cannot dilute drift)
    for i in range(50):
        rows.append(
            {
                "timestamp": now - timedelta(days=1, minutes=i),
                "session_id": f"demo-session-{i % 5}",
                "query": f"demo query {i}",
                "intent": "search" if i % 2 == 0 else "info",
                "confidence": 0.95,
                "route": "retrieval" if i % 2 == 0 else "rag",
                "latency_ms": 15.0,
                "low_confidence": False,
            }
        )

    # 30 healthy real rows from 20 days ago (outside 7d window -> becomes prior_window reference)
    for i in range(30):
        rows.append(
            {
                "timestamp": now - timedelta(days=20) + timedelta(hours=i),
                "session_id": f"prod-old-{i}",
                "query": f"old healthy query {i}",
                "intent": "search" if i % 2 == 0 else "info",
                "confidence": 0.90 + (i % 4) * 0.02,
                "route": "retrieval" if i % 2 == 0 else "rag",
                "latency_ms": 20.0,
                "low_confidence": False,
            }
        )

    # 20 drifted real rows in the last 2 days
    for i in range(20):
        rows.append(
            {
                "timestamp": now - timedelta(days=2) + timedelta(hours=i),
                "session_id": f"prod-recent-{i}",
                "query": f"recent hard query {i}",
                "intent": "info" if i < 18 else "search",
                "confidence": 0.57 + (i % 4) * 0.02,
                "route": "rag" if i < 18 else "retrieval",
                "latency_ms": 30.0,
                "low_confidence": True,
            }
        )

    df = pd.DataFrame(rows)
    non_demo, excluded = filter_demo_sessions(df)
    assert excluded == 50
    assert len(non_demo) == 50

    window_df, prior_df, wmeta = select_drift_window(df, window_days=7, max_queries=200, reference_time=now)
    assert wmeta["excluded_demo_rows"] == 50
    assert len(window_df) == 20
    assert len(prior_df) == 30

    # Verify max_queries cap
    capped_df, _, _ = select_drift_window(df, window_days=30, max_queries=15, reference_time=now)
    assert len(capped_df) == 15

    report = detect_drift(df, window_days=7, max_queries=200, reference_time=now)
    assert report["drift_detected"] is True
    assert report["retrain_recommended"] is True
    assert report["sample_count"] == 20
    assert report["window"]["excluded_demo_rows"] == 50
    assert report["statistical_tests"]["confidence_ks"]["reference_source"] == "prior_window"
    assert report["statistical_tests"]["confidence_ks"]["significant"] is True
    assert report["statistical_tests"]["confidence_psi"]["significant"] is True
    assert report["statistical_tests"]["intent_binomial"]["significant"] is True


def test_dynamic_baseline_from_latest_json(tmp_path: Path):
    # Real models/latest.json derives search_ratio from the held-out confusion matrix
    # (computed here so the test survives retraining instead of hardcoding one model's split)
    held_out = json.loads(config.LATEST_MODEL_POINTER.read_text(encoding="utf-8"))["metrics"]["held_out_test"]
    cm = held_out["confusion_matrix"]
    expected_sr = sum(cm[held_out["labels"].index("search")]) / sum(sum(row) for row in cm)
    real_baseline = load_baseline_from_model_metadata(config.LATEST_MODEL_POINTER)
    assert real_baseline["source"] == "latest.json"
    assert real_baseline["model_file"] is not None
    assert real_baseline["search_ratio"] == pytest.approx(expected_sr, abs=1e-4)

    # Custom latest.json with explicit baseline mean_confidence and empirical confidence_samples
    custom_meta = tmp_path / "latest.json"
    custom_meta.write_text(
        json.dumps(
            {
                "model_file": "intent_classifier_v2.joblib",
                "model_name": "calibrated_logreg",
                "baseline": {
                    "search_ratio": 0.60,
                    "mean_confidence": 0.91,
                    "confidence_samples": [0.89, 0.90, 0.92, 0.93, 0.91] * 10,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_baseline_from_model_metadata(custom_meta)
    assert loaded["search_ratio"] == 0.60
    assert loaded["mean_confidence"] == 0.91
    assert len(loaded["confidence_samples"]) == 50

    now = datetime.now(timezone.utc)
    conf_cycle = [0.89, 0.90, 0.92, 0.93, 0.91]
    df = pd.DataFrame(
        [
            {
                "timestamp": now - timedelta(minutes=i),
                "session_id": "prod-1",
                "query": f"q {i}",
                "intent": "search" if i < 12 else "info",
                "confidence": conf_cycle[i % len(conf_cycle)],
                "route": "retrieval" if i < 12 else "rag",
                "latency_ms": 18.0,
                "low_confidence": False,
            }
            for i in range(20)
        ]
    )
    report = detect_drift(df, model_meta_path=custom_meta)
    assert report["baseline"]["model_file"] == "intent_classifier_v2.joblib"
    assert report["metrics"]["baseline_search_ratio"] == 0.60
    assert report["metrics"]["baseline_mean_confidence"] == 0.91
    assert report["statistical_tests"]["confidence_ks"]["reference_source"] == "model_metadata"
    assert report["drift_detected"] is False


def test_statistical_drift_tests_ks_psi_binomial_chi2():
    ref = np.linspace(0.82, 0.98, 60)
    same = np.linspace(0.83, 0.97, 60)
    shifted = np.linspace(0.52, 0.68, 60)

    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) >= 0.20

    conf_ok = run_confidence_drift_tests(
        same,
        baseline_mean_confidence=0.90,
        reference_confidences=ref,
        reference_source="explicit_reference",
    )
    assert conf_ok["ks"]["significant"] is False
    assert conf_ok["psi"]["significant"] is False

    conf_bad = run_confidence_drift_tests(
        shifted,
        baseline_mean_confidence=0.90,
        reference_confidences=ref,
        reference_source="explicit_reference",
    )
    assert conf_bad["ks"]["significant"] is True
    assert conf_bad["ks"]["p_value"] < 0.05
    assert conf_bad["psi"]["significant"] is True

    intent_ok = run_intent_proportion_tests(search_count=50, total=100, baseline_search_ratio=0.50)
    assert intent_ok["binomial"]["significant"] is False
    assert intent_ok["chi_square"]["significant"] is False

    intent_bad = run_intent_proportion_tests(search_count=15, total=100, baseline_search_ratio=0.50)
    assert intent_bad["binomial"]["significant"] is True
    assert intent_bad["chi_square"]["significant"] is True
    assert intent_bad["chi_square"]["valid_expected_counts"] is True


def test_drift_retrain_gating_cli(tmp_path: Path, capsys):
    healthy_log = tmp_path / "healthy.jsonl"
    drifted_log = tmp_path / "drifted.jsonl"

    for i in range(10):
        log_query_event(f"search {i}", "search", 0.91, 12.0, session_id="prod", log_path=healthy_log)
        log_query_event(f"info {i}?", "info", 0.89, 25.0, session_id="prod", log_path=healthy_log)

    for i in range(20):
        log_query_event(
            f"hard {i}",
            "info" if i < 18 else "search",
            0.55,
            30.0,
            session_id="prod",
            log_path=drifted_log,
        )

    rc_healthy = drift_mod.main(
        ["--log-path", str(healthy_log), "--database-url", "", "--fail-on-drift", "--json"]
    )
    out_healthy = json.loads(capsys.readouterr().out)
    assert rc_healthy == 0
    assert out_healthy["retrain_recommended"] is False

    rc_drifted_gate = drift_mod.main(
        ["--log-path", str(drifted_log), "--database-url", "", "--fail-on-drift", "--json"]
    )
    out_drifted = json.loads(capsys.readouterr().out)
    assert rc_drifted_gate == DRIFT_DETECTED_EXIT_CODE
    assert out_drifted["retrain_recommended"] is True

    rc_drifted_no_gate = drift_mod.main(
        ["--log-path", str(drifted_log), "--database-url", ""]
    )
    assert rc_drifted_no_gate == 0
