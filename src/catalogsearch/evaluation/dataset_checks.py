"""Labeled-dataset validation: schemas, catalog integrity, coverage and train/benchmark leakage.

Run in CI (exit code 1 on any problem)::

    python -m catalogsearch.evaluation.dataset_checks
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from catalogsearch import config

MIN_BENCHMARK_QUERIES = 50
MIN_QRELS_QUERIES = 30
MIN_MINORITY_INTENT_SHARE = 0.30

HARD_QUERIES_PATH: Path = config.LABELED_DATA_DIR / "hard_intent_queries.csv"

_NORM = re.compile(r"[^a-z0-9$]+")


def normalize_query(text: str) -> str:
    """Case/punctuation-insensitive form used for leakage checks ("iPhone 15?" == "iphone 15")."""
    return _NORM.sub(" ", str(text).lower()).strip()


def load_benchmark(path: Path = config.BENCHMARK_QUERIES_PATH) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _training_queries(paths: tuple[Path, ...]) -> set[str]:
    queries: set[str] = set()
    for path in paths:
        if Path(path).exists():
            queries |= {normalize_query(q) for q in pd.read_csv(path)["query"].astype(str)}
    return queries


def find_leakage(
    benchmark: list[dict[str, Any]],
    training_paths: tuple[Path, ...] = (config.INTENT_QUERIES_PATH, HARD_QUERIES_PATH),
) -> list[str]:
    """Benchmark queries whose normalized text also appears in any training/dev query file."""
    train = _training_queries(training_paths)
    return sorted({item["query"] for item in benchmark if normalize_query(item["query"]) in train})


def validate_benchmark(
    benchmark: list[dict[str, Any]],
    catalog_ids: set[str] | None = None,
    min_queries: int = MIN_BENCHMARK_QUERIES,
) -> list[str]:
    """Schema, size, balance, category coverage and gold-id checks for benchmark_queries.json."""
    errors: list[str] = []
    if not isinstance(benchmark, list):
        return ["benchmark: top-level JSON must be a list"]
    for i, item in enumerate(benchmark):
        where = f"benchmark[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: must be an object")
            continue
        if not str(item.get("query") or "").strip():
            errors.append(f"{where}: empty 'query'")
        if item.get("intent") not in config.INTENT_LABELS:
            errors.append(f"{where}: intent {item.get('intent')!r} not in {config.INTENT_LABELS}")
        ids = item.get("expected_product_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            errors.append(f"{where}: 'expected_product_ids' must be a non-empty list of strings")
        elif catalog_ids is not None:
            missing = [x for x in ids if x not in catalog_ids]
            if missing:
                errors.append(f"{where}: unknown product ids {missing[:3]}")
    if errors:
        return errors

    if len(benchmark) < min_queries:
        errors.append(f"benchmark: {len(benchmark)} queries < required {min_queries}")
    dupes = [q for q, c in Counter(normalize_query(b["query"]) for b in benchmark).items() if c > 1]
    if dupes:
        errors.append(f"benchmark: duplicate queries after normalization {dupes[:5]}")
    intents = Counter(b["intent"] for b in benchmark)
    minority = min(intents.get(label, 0) for label in config.INTENT_LABELS) / len(benchmark)
    if minority < MIN_MINORITY_INTENT_SHARE:
        errors.append(f"benchmark: intent imbalance {dict(intents)}")
    cats = {b.get("category") for b in benchmark}
    missing_cats = [c for c in config.TARGET_CATEGORIES if c not in cats]
    if missing_cats:
        errors.append(f"benchmark: no queries for target categories {missing_cats}")
    return errors


def validate_relevance_judgments(
    qrels: pd.DataFrame,
    catalog: dict[str, dict[str, Any]] | None = None,
    min_queries: int = MIN_QRELS_QUERIES,
) -> list[str]:
    """Schema, grade range, uniqueness, size and category coverage for relevance_judgments.csv."""
    required = ["query_id", "query", "product_id", "relevance"]
    missing_cols = [c for c in required if c not in qrels.columns]
    if missing_cols:
        return [f"qrels: missing columns {missing_cols}"]
    errors: list[str] = []
    if qrels[required].isna().any().any():
        errors.append("qrels: null values present")
        return errors
    rel = pd.to_numeric(qrels["relevance"], errors="coerce")
    if rel.isna().any() or not rel.between(0, 3).all() or not (rel == rel.round()).all():
        errors.append("qrels: 'relevance' must be integer grades 0-3")
    if qrels.duplicated(["query", "product_id"]).any():
        errors.append("qrels: duplicate (query, product_id) judgments")
    ids_per_query = qrels.groupby("query")["query_id"].nunique()
    if (ids_per_query > 1).any() or qrels.groupby("query_id")["query"].nunique().gt(1).any():
        errors.append("qrels: query_id <-> query mapping is not one-to-one")
    n_queries = qrels["query"].nunique()
    if n_queries < min_queries:
        errors.append(f"qrels: {n_queries} judged queries < required {min_queries}")
    no_relevant = sorted(set(qrels["query"]) - set(qrels.loc[rel >= 1, "query"]))
    if no_relevant:
        errors.append(f"qrels: queries without any relevant product {no_relevant[:5]}")

    if catalog is not None:
        unknown = sorted(set(qrels["product_id"].astype(str)) - set(catalog))
        if unknown:
            errors.append(f"qrels: {len(unknown)} product ids not in catalog, e.g. {unknown[:3]}")
        covered: set[str] = set()
        for _, group in qrels[rel >= 2].groupby("query"):
            cats = Counter(
                str(catalog.get(str(pid), {}).get("category")) for pid in group["product_id"]
            )
            if cats:
                covered.add(cats.most_common(1)[0][0])
        missing_cats = [c for c in config.TARGET_CATEGORIES if c not in covered]
        if missing_cats:
            errors.append(f"qrels: no judged queries for target categories {missing_cats}")
    return errors


def validate_intent_dataset(path: Path) -> list[str]:
    """Read-only schema check of a ``query,label`` intent file (owned by the classifier lead)."""
    if not Path(path).exists():
        return [f"{Path(path).name}: file not found"]
    df = pd.read_csv(path)
    if list(df.columns[:2]) != ["query", "label"]:
        return [f"{Path(path).name}: expected columns 'query,label', got {list(df.columns)}"]
    errors: list[str] = []
    bad = sorted(set(df["label"].astype(str)) - set(config.INTENT_LABELS))
    if bad:
        errors.append(f"{Path(path).name}: invalid labels {bad}")
    if df["query"].isna().any() or (df["query"].astype(str).str.strip() == "").any():
        errors.append(f"{Path(path).name}: empty queries")
    return errors


def run_all_checks(
    benchmark_path: Path = config.BENCHMARK_QUERIES_PATH,
    qrels_path: Path = config.RELEVANCE_JUDGMENTS_PATH,
    catalog_path: Path | None = None,
) -> list[str]:
    """Run every dataset check and return a flat list of human-readable problems."""
    from catalogsearch.evaluation.judgments import CATALOG_RECORDS_PATH, load_catalog

    catalog_path = catalog_path or CATALOG_RECORDS_PATH
    catalog = (
        {str(p["product_id"]): p for p in load_catalog(catalog_path)}
        if Path(catalog_path).exists()
        else None
    )
    benchmark = load_benchmark(benchmark_path)
    errors = validate_benchmark(benchmark, set(catalog) if catalog is not None else None)
    leaks = find_leakage(benchmark)
    if leaks:
        errors.append(f"leakage: {len(leaks)} benchmark queries appear in training data {leaks[:5]}")
    errors += validate_relevance_judgments(pd.read_csv(qrels_path), catalog)
    errors += validate_intent_dataset(config.INTENT_QUERIES_PATH)
    errors += validate_intent_dataset(HARD_QUERIES_PATH)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate labeled datasets and check leakage.")
    parser.add_argument("--benchmark", type=Path, default=config.BENCHMARK_QUERIES_PATH)
    parser.add_argument("--qrels", type=Path, default=config.RELEVANCE_JUDGMENTS_PATH)
    args = parser.parse_args(argv)

    errors = run_all_checks(benchmark_path=args.benchmark, qrels_path=args.qrels)
    if errors:
        print("Dataset validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("Dataset validation passed (schemas, catalog ids, coverage, zero train/benchmark leakage).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
