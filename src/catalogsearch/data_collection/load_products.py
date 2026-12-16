"""Load scraped product records from data/raw/products.jsonl into PostgreSQL."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import logging
import math
from pathlib import Path
from typing import Any

from catalogsearch import config

logger = logging.getLogger(__name__)


def _safe_float(value: Any) -> float | None:
    """Parse a finite float or return None for missing/NaN/Inf values."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, str):
            cleaned = value.strip().replace("$", "").replace(",", "")
            if not cleaned:
                return None
            num = float(cleaned)
        else:
            num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def load_raw_products(
    path: Path = config.RAW_PRODUCTS_PATH,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read raw product JSONL records into a list of dictionaries."""
    if not path.exists():
        raise FileNotFoundError(f"Raw products file not found: {path}")

    products: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON at line %d: %s", line_num, exc)
                continue
            products.append(record)
            if limit is not None and len(products) >= limit:
                break
    return products


def apply_schema(conn: Any, schema_path: Path = config.DB_SCHEMA_PATH) -> None:
    """Execute db/schema.sql to ensure required tables and indices exist."""
    sql = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def _to_db_row(record: dict[str, Any]) -> tuple[Any, ...]:
    """Convert a product dict into a tuple aligned with the products table."""
    specs = record.get("specs")
    if not isinstance(specs, dict):
        specs = {}
    features = record.get("features")
    if not isinstance(features, list):
        features = []
    features = [str(item) for item in features if item is not None]

    price = _safe_float(record.get("price"))
    rating = _safe_float(record.get("rating"))
    return (
        str(record["product_id"]),
        str(record.get("title") or "").strip() or "Untitled",
        str(record.get("description") or "").strip(),
        (str(record.get("brand") or "").strip() or None),
        str(record.get("category") or "other").strip(),
        price,
        json.dumps(specs, ensure_ascii=False),
        features,
        record.get("image_url") or None,
        record.get("source_url") or None,
        rating,
        str(record.get("source") or "unknown").strip(),
    )


def init_database_schema(
    database_url: str | None = None,
    schema_path: Path = config.DB_SCHEMA_PATH,
) -> None:
    """Connect to PostgreSQL and apply db/schema.sql idempotently."""
    db_url = (database_url if database_url is not None else config.DATABASE_URL).strip()
    if not db_url:
        raise ValueError(
            "DATABASE_URL is not set. Copy .env.example to .env and configure DATABASE_URL."
        )
    import psycopg2

    with closing(psycopg2.connect(db_url)) as conn:
        apply_schema(conn, schema_path=schema_path)


def upsert_products_to_postgres(
    products: list[dict[str, Any]],
    database_url: str | None = None,
    schema_path: Path = config.DB_SCHEMA_PATH,
    batch_size: int = 500,
) -> int:
    """Upsert product records into PostgreSQL using psycopg2."""
    db_url = database_url or config.DATABASE_URL
    if not db_url:
        raise ValueError(
            "DATABASE_URL is not set. Copy .env.example to .env and configure DATABASE_URL."
        )

    import psycopg2
    from psycopg2.extras import execute_values

    insert_sql = """
        INSERT INTO products (
            product_id, title, description, brand, category, price,
            specs, features, image_url, source_url, rating, source
        ) VALUES %s
        ON CONFLICT (product_id) DO UPDATE SET
            title = EXCLUDED.title,
            description = EXCLUDED.description,
            brand = EXCLUDED.brand,
            category = EXCLUDED.category,
            price = EXCLUDED.price,
            specs = EXCLUDED.specs,
            features = EXCLUDED.features,
            image_url = EXCLUDED.image_url,
            source_url = EXCLUDED.source_url,
            rating = EXCLUDED.rating,
            source = EXCLUDED.source;
    """

    rows = [_to_db_row(rec) for rec in products]
    written = 0
    with closing(psycopg2.connect(db_url)) as conn:
        apply_schema(conn, schema_path=schema_path)
        with conn.cursor() as cur:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                execute_values(cur, insert_sql, batch, page_size=batch_size)
                written += len(batch)
        conn.commit()
    return written


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for loading products.jsonl into PostgreSQL."""
    parser = argparse.ArgumentParser(description="Load products.jsonl into PostgreSQL.")
    parser.add_argument(
        "--input",
        type=Path,
        default=config.RAW_PRODUCTS_PATH,
        help="Path to raw products.jsonl file.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max records to load.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count records without connecting to PostgreSQL.",
    )
    parser.add_argument(
        "--init-schema",
        action="store_true",
        help="Apply db/schema.sql (products, query_logs, feedback_labels) and exit.",
    )
    args = parser.parse_args(argv)

    if args.init_schema:
        if not config.DATABASE_URL:
            print("DATABASE_URL is not configured in .env; cannot apply schema.")
            return 1
        init_database_schema()
        print(f"Applied database schema from {config.DB_SCHEMA_PATH}.")
        return 0

    products = load_raw_products(path=args.input, limit=args.limit)
    print(f"Loaded {len(products):,} raw product records from {args.input}")

    if args.dry_run:
        categories = len({p.get("category") for p in products})
        sources = len({p.get("source") for p in products})
        print(f"Dry run OK: {categories} raw categories across {sources} sources.")
        return 0

    if not config.DATABASE_URL:
        print(
            "DATABASE_URL is not configured in .env; skipping PostgreSQL insert. "
            "Use --dry-run to validate locally or set DATABASE_URL to load into Neon/Postgres."
        )
        return 0

    written = upsert_products_to_postgres(products)
    print(f"Upserted {written:,} products into PostgreSQL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
