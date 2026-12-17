"""Reproducible graded relevance judgments (qrels) and benchmark gold products.

Labels are produced from explicit, reviewable per-query rubrics (``judgment_specs.py``) instead of
ad-hoc clicking, so anyone can audit *why* a product received a grade and regenerate the files
after the catalog changes.

Grading rubric (0-3), applied to a product's ``title + brand`` (``must`` / ``exclude``) and to
``title + brand + description + specs`` (``prefer``):

* ``0`` - wrong category, an ``exclude`` term matched, or none of the ``must`` groups matched.
* ``1`` - right category but only one (of several) ``must`` groups matched, or fewer than half;
  or the product violates / lacks a price for the query's price constraint (capped at 1).
* ``2`` - right category and at least two and at least half of the ``must`` groups matched (or all matched but
  a ``prefer`` term is missing; or no ``must`` groups and the ``prefer`` term is missing).
* ``3`` - right category, every ``must`` group matched, a ``prefer`` term matched (if any) and
  the price constraint holds.

Pooling (TREC-style): judged candidates = top-``pool_depth`` from every retrieval method
(TF-IDF, BM25, dense, hybrid) **plus** the best full-catalog rubric matches, so relevant items
that all current retrievers miss are still judged (reduces pooling bias against future models).

CLI::

    python -m catalogsearch.evaluation.judgments            # rewrite both files
    python -m catalogsearch.evaluation.judgments --dry-run  # print summary only
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from catalogsearch import config

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm(text: str) -> str:
    return " " + _NON_ALNUM.sub(" ", str(text or "").lower()).strip() + " "


def _squash(text: str) -> str:
    return _NON_ALNUM.sub("", str(text or "").lower())


def term_in(term: str, normalized: str, squashed: str) -> bool:
    """Word-boundary match that also tolerates missing hyphens/spaces for longer codes.

    ``"wh-1000xm5"`` matches ``"WH1000XM5"`` and ``"usb c"`` matches ``"USB-C"``; short terms
    The squashed fallback only applies to model-code-like terms (containing a digit, hyphen or
    space, >= 5 chars squashed) so plain words never match inside others (``stand`` vs ``Standby``).
    """
    t_norm = _norm(term)
    if t_norm.strip() and t_norm in normalized:
        return True
    t_sq = _squash(term)
    code_like = any(ch.isdigit() for ch in term) or "-" in term or " " in term.strip()
    return code_like and len(t_sq) >= 5 and t_sq in squashed


@dataclass(frozen=True)
class JudgmentSpec:
    """Rubric describing which catalog products satisfy a query."""

    query: str
    category: str | tuple[str, ...]
    must: tuple[tuple[str, ...], ...] = ()
    prefer: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_price: float | None = None
    min_price: float | None = None
    intent: str = "search"
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def categories(self) -> tuple[str, ...]:
        return (self.category,) if isinstance(self.category, str) else tuple(self.category)

    @property
    def primary_category(self) -> str:
        return self.categories[0]


def _price(product: dict[str, Any]) -> float | None:
    value = product.get("price")
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def grade_product(spec: JudgmentSpec, product: dict[str, Any]) -> int:
    """Apply the 0-3 rubric documented in the module docstring."""
    if str(product.get("category") or "").lower() not in spec.categories:
        return 0

    head = f"{product.get('title') or ''} {product.get('brand') or ''}"
    head_n, head_s = _norm(head), _squash(head)
    if any(term_in(t, head_n, head_s) for t in spec.exclude):
        return 0

    specs_text = json.dumps(product.get("specs") or {}, ensure_ascii=False)
    body = f"{head} {product.get('description') or ''} {specs_text}"
    body_n, body_s = _norm(body), _squash(body)
    prefer_ok = not spec.prefer or any(term_in(t, body_n, body_s) for t in spec.prefer)

    if spec.must:
        hits = sum(any(term_in(t, head_n, head_s) for t in group) for group in spec.must)
        frac = hits / len(spec.must)
        if hits == 0:
            return 0
        if frac == 1.0:
            grade = 3 if prefer_ok else 2
        elif hits >= 2 and frac >= 0.5:
            grade = 2
        else:
            grade = 1
    else:
        grade = 3 if prefer_ok else 2

    if spec.max_price is not None or spec.min_price is not None:
        price = _price(product)
        violates = (
            price is None
            or (spec.max_price is not None and price > spec.max_price)
            or (spec.min_price is not None and price < spec.min_price)
        )
        if violates:
            grade = min(grade, 1)
    return grade


def _rank_key(product: dict[str, Any], grade: int) -> tuple[Any, ...]:
    rating = _price({"price": product.get("rating")})
    return (-grade, -(rating if rating is not None else -1.0), str(product.get("product_id")))


def best_catalog_matches(
    spec: JudgmentSpec,
    products: Sequence[dict[str, Any]],
    min_grade: int = 2,
    limit: int = 10,
) -> list[tuple[str, int]]:
    """Return up to ``limit`` (product_id, grade) of the best rubric matches across the catalog."""
    graded = [(p, grade_product(spec, p)) for p in products]
    graded = [(p, g) for p, g in graded if g >= min_grade]
    graded.sort(key=lambda pg: _rank_key(*pg))
    return [(str(p["product_id"]), g) for p, g in graded[:limit]]


def pool_candidates(
    query: str,
    methods: Iterable[str] = config.RETRIEVAL_METHODS,
    depth: int = 10,
) -> list[str]:
    """Union of top-``depth`` product ids from each retrieval method (order-preserving)."""
    from catalogsearch.deployment.retrieval import retrieve

    seen: dict[str, None] = {}
    for method in methods:
        for item in retrieve(query, method=method, top_k=depth):
            seen.setdefault(str(item["product_id"]), None)
    return list(seen)


def build_relevance_judgments(
    specs: Sequence[JudgmentSpec],
    products: Sequence[dict[str, Any]],
    pool_depth: int = 10,
    catalog_matches: int = 10,
) -> pd.DataFrame:
    """Pool + grade candidates for every spec into a ``query_id,query,product_id,relevance`` frame."""
    by_id = {str(p["product_id"]): p for p in products}
    rows: list[dict[str, Any]] = []
    for qid, spec in enumerate(specs, start=1):
        candidates = dict.fromkeys(pool_candidates(spec.query, depth=pool_depth))
        for pid, _ in best_catalog_matches(spec, products, limit=catalog_matches):
            candidates.setdefault(pid, None)
        for pid in candidates:
            product = by_id.get(pid)
            if product is None:
                continue
            rows.append(
                {
                    "query_id": qid,
                    "query": spec.query,
                    "product_id": pid,
                    "relevance": grade_product(spec, product),
                }
            )
    df = pd.DataFrame(rows, columns=["query_id", "query", "product_id", "relevance"])
    return df.sort_values(["query_id", "relevance", "product_id"], ascending=[True, False, True])


def build_benchmark(
    specs: Sequence[JudgmentSpec],
    products: Sequence[dict[str, Any]],
    max_expected: int = 10,
) -> list[dict[str, Any]]:
    """Benchmark items with gold ``expected_product_ids`` (grade-3 matches, else grade-2)."""
    items: list[dict[str, Any]] = []
    for spec in specs:
        matches = best_catalog_matches(spec, products, min_grade=2, limit=10_000)
        top = [pid for pid, g in matches if g == 3] or [pid for pid, g in matches if g == 2]
        items.append(
            {
                "query": spec.query,
                "intent": spec.intent,
                "category": spec.primary_category,
                "tags": list(spec.tags),
                "expected_product_ids": top[:max_expected],
            }
        )
    return items


CATALOG_RECORDS_PATH: Path = config.INDICES_DIR / "catalog_records.json"


def load_catalog(path: Path = CATALOG_RECORDS_PATH) -> list[dict[str, Any]]:
    """Load the indexed catalog records used by retrieval."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Regenerate ``relevance_judgments.csv`` and ``benchmark_queries.json`` from the rubrics."""
    from catalogsearch.evaluation.judgment_specs import BENCHMARK_SPECS, QRELS_SPECS

    parser = argparse.ArgumentParser(description="Rebuild graded qrels and benchmark gold labels.")
    parser.add_argument("--qrels", type=Path, default=config.RELEVANCE_JUDGMENTS_PATH)
    parser.add_argument("--benchmark", type=Path, default=config.BENCHMARK_QUERIES_PATH)
    parser.add_argument("--pool-depth", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    products = load_catalog()
    qrels = build_relevance_judgments(QRELS_SPECS, products, pool_depth=args.pool_depth)
    bench = build_benchmark(BENCHMARK_SPECS, products)

    grade_counts = qrels["relevance"].value_counts().sort_index().to_dict()
    print(f"qrels: {qrels['query_id'].nunique()} queries, {len(qrels)} rows, grades={grade_counts}")
    empty = [b["query"] for b in bench if not b["expected_product_ids"]]
    print(f"benchmark: {len(bench)} queries, {len(empty)} without gold products {empty}")
    if not args.dry_run:
        qrels.to_csv(args.qrels, index=False)
        text = "[\n" + ",\n".join("  " + json.dumps(b, ensure_ascii=False) for b in bench) + "\n]\n"
        args.benchmark.write_text(text, encoding="utf-8")
        print(f"wrote {args.qrels} and {args.benchmark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
