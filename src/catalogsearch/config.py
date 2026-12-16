"""Central configuration for CatalogSearch.

All file paths, thresholds, taxonomy mappings, and model hyperparameters live here.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve repository root regardless of current working directory (e.g. notebooks/)
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

# ---------------------------------------------------------------------------
# Directory & file paths
# ---------------------------------------------------------------------------
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
LABELED_DATA_DIR: Path = DATA_DIR / "labeled"
INDICES_DIR: Path = PROCESSED_DATA_DIR / "indices"

RAW_PRODUCTS_PATH: Path = RAW_DATA_DIR / "products.jsonl"
RAW_PRODUCTS_CSV_PATH: Path = RAW_DATA_DIR / "products.csv"
CLEAN_PRODUCTS_PATH: Path = PROCESSED_DATA_DIR / "products_clean.jsonl"
CLEAN_PRODUCTS_CSV_PATH: Path = PROCESSED_DATA_DIR / "products_clean.csv"

INTENT_QUERIES_PATH: Path = LABELED_DATA_DIR / "intent_queries.csv"
RELEVANCE_JUDGMENTS_PATH: Path = LABELED_DATA_DIR / "relevance_judgments.csv"
BENCHMARK_QUERIES_PATH: Path = LABELED_DATA_DIR / "benchmark_queries.json"

DB_SCHEMA_PATH: Path = ROOT_DIR / "db" / "schema.sql"
MODELS_DIR: Path = ROOT_DIR / "models"
LATEST_MODEL_POINTER: Path = MODELS_DIR / "latest.json"

LOGS_DIR: Path = ROOT_DIR / "logs"
QUERY_LOG_PATH: Path = LOGS_DIR / "query_logs.jsonl"
LOCAL_AUTH_DB_PATH: Path = LOGS_DIR / "catalogsearch_auth.db"
EVALUATION_REPORT_PATH: Path = PROCESSED_DATA_DIR / "evaluation_report.json"

# ---------------------------------------------------------------------------
# Environment / external services (never hardcode secrets)
# ---------------------------------------------------------------------------
DATABASE_URL: str = os.getenv("DATABASE_URL", "")
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").lower()
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "15.0"))

# Backend API, CORS, security, JWT auth & rate-limit settings
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
ADMIN_API_KEY: str = os.getenv("ADMIN_API_KEY", "")
JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "")
ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
REFRESH_TOKEN_EXPIRE_DAYS: int = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))
AUTH_RATE_LIMIT_REQUESTS: int = int(os.getenv("AUTH_RATE_LIMIT_REQUESTS", "15"))
AUTH_RATE_LIMIT_WINDOW_SECONDS: int = int(os.getenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60"))
CHAT_HISTORY_CONTEXT_TURNS: int = int(os.getenv("CHAT_HISTORY_CONTEXT_TURNS", "10"))
RATE_LIMIT_REQUESTS: int = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW_SECONDS: int = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
_RAW_CORS_ORIGINS: str = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
)
CORS_ORIGINS: list[str] = [
    origin.strip() for origin in _RAW_CORS_ORIGINS.split(",") if origin.strip()
]

# ---------------------------------------------------------------------------
# Domain taxonomy & product cleaning
# ---------------------------------------------------------------------------
TARGET_CATEGORIES: tuple[str, ...] = (
    "phone",
    "laptop",
    "pc",
    "headphones",
    "charger",
    "power_bank",
)

# Maps all 29 raw scraped categories into clean canonical categories
CATEGORY_NORMALIZATION_MAP: dict[str, str] = {
    "smartphone": "phone",
    "phone": "phone",
    "laptop": "laptop",
    "computer": "pc",
    "desktop": "pc",
    "mini_pc": "pc",
    "gaming": "pc",
    "headphones": "headphones",
    "earbuds": "headphones",
    "earphones": "headphones",
    "audio": "headphones",
    "charger": "charger",
    "wireless-charger": "charger",
    "adapter-cable": "charger",
    "powerbank": "power_bank",
    "power_bank": "power_bank",
    "tablet": "tablet",
    "smartwatch": "smartwatch",
    "tv": "tv",
    "monitor": "monitor",
    "printer": "printer",
    "speaker": "speaker",
    "keyboard": "accessories",
    "computer-accessories": "accessories",
    "computer-components": "accessories",
    "phone-case": "accessories",
    "tablet-case": "accessories",
    "watch-straps": "accessories",
    "apple": "other",
    "handheld": "other",
    "e_reader": "other",
}

MAX_REASONABLE_PRICE_USD: float = 50_000.0
MIN_REASONABLE_PRICE_USD: float = 0.50

# ---------------------------------------------------------------------------
# Shared text preprocessing
# ---------------------------------------------------------------------------
# Standard English stopwords EXCLUDING words that strongly signal informational intent
BASE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "of",
        "by", "from", "as", "into", "about", "with", "that", "this", "these",
        "those", "it", "its", "my", "your", "our", "their", "me", "him", "her",
        "them", "us", "be", "been", "being", "am", "was", "were", "have", "has",
        "had", "will", "would", "just", "so", "than", "too", "very", "also",
        "up", "out", "over", "then", "there", "here", "some", "any", "all",
        "such", "only", "own", "same", "more", "most", "much", "other", "get",
        "got", "make", "really", "actually", "please",
    }
)

# Words explicitly preserved because they distinguish `info` from `search`
INTENT_SIGNAL_WORDS: frozenset[str] = frozenset(
    {
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "is", "are", "do", "does", "did", "can", "could", "should", "may",
        "might", "worth", "best", "better", "compare", "comparison", "difference",
        "differences", "vs", "versus", "between", "safe", "damage", "good",
        "bad", "recommend", "recommendation", "need", "help", "explain",
        "meaning", "work", "works", "last", "long", "under", "for", "not", "no",
        "buy", "choose", "pick", "compatible", "support",
    }
)

QUESTION_STARTER_WORDS: frozenset[str] = frozenset(
    {
        "what", "which", "who", "where", "when", "why", "how",
        "is", "are", "do", "does", "did", "can", "could", "should",
        "will", "would", "best", "recommend", "compare", "explain",
    }
)

# ---------------------------------------------------------------------------
# Intent classifier settings
# ---------------------------------------------------------------------------
INTENT_LABELS: tuple[str, str] = ("search", "info")
TEST_SIZE: float = 0.25
CV_FOLDS: int = 5
RANDOM_STATE: int = 42

TFIDF_WORD_MAX_FEATURES: int = 3000
TFIDF_WORD_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_CHAR_MAX_FEATURES: int = 3000
TFIDF_CHAR_NGRAM_RANGE: tuple[int, int] = (3, 5)
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
# ONNX model used by the classifier's optional fastembed feature (no PyTorch dependency)
CLASSIFIER_FASTEMBED_MODEL: str = "BAAI/bge-small-en-v1.5"

CONFIDENCE_THRESHOLD: float = 0.60
LOW_CONFIDENCE_THRESHOLD: float = 0.70

# ---------------------------------------------------------------------------
# Retrieval & RAG settings
# ---------------------------------------------------------------------------
RETRIEVAL_METHODS: tuple[str, ...] = ("tfidf", "bm25", "dense", "hybrid")
DEFAULT_RETRIEVAL_METHOD: str = "hybrid"
DEFAULT_TOP_K: int = 10
RAG_TOP_K: int = 5

INDEX_TFIDF_MAX_FEATURES: int = 20000
DENSE_SVD_COMPONENTS: int = 256
HYBRID_BM25_WEIGHT: float = 0.45
HYBRID_TFIDF_WEIGHT: float = 0.35
HYBRID_DENSE_WEIGHT: float = 0.20
HYBRID_RRF_K: int = 60

# ---------------------------------------------------------------------------
# Evaluation & monitoring thresholds
# ---------------------------------------------------------------------------
IR_EVAL_KS: tuple[int, ...] = (5, 10)
BASELINE_SEARCH_RATIO: float = 0.50
BASELINE_MEAN_CONFIDENCE: float = 0.85
DRIFT_INTENT_SHIFT_THRESHOLD: float = 0.15
DRIFT_CONFIDENCE_DROP_THRESHOLD: float = 0.10
DRIFT_LOW_CONFIDENCE_RATE_THRESHOLD: float = 0.25
MIN_LOGS_FOR_DRIFT: int = 10
DRIFT_WINDOW_DAYS: int = int(os.getenv("DRIFT_WINDOW_DAYS", "7"))
DRIFT_WINDOW_MAX_QUERIES: int = int(os.getenv("DRIFT_WINDOW_MAX_QUERIES", "200"))
DRIFT_EXCLUDED_SESSION_PREFIXES: tuple[str, ...] = ("demo-session-",)
DRIFT_STATISTICAL_ALPHA: float = float(os.getenv("DRIFT_STATISTICAL_ALPHA", "0.05"))
DRIFT_PSI_THRESHOLD: float = float(os.getenv("DRIFT_PSI_THRESHOLD", "0.20"))


def ensure_directories() -> None:
    """Create mutable runtime directories if they do not yet exist."""
    for directory in (PROCESSED_DATA_DIR, INDICES_DIR, MODELS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
