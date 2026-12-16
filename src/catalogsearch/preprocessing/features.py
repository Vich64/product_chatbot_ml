"""Feature extraction and stratified splitting for the query intent classifier."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from catalogsearch import config
from catalogsearch.preprocessing.text_pipeline import preprocess_text

MODEL_CODE_RE = re.compile(
    r"\b(?:[a-z]+\d+[a-z\d-]*|\d+[a-z]+[a-z\d-]*|\d{3,5}(?:gb|tb|mah|w|hz)?)\b",
    re.IGNORECASE,
)
COMPARISON_RE = re.compile(r"\b(vs|versus|compare|difference|better|best|worth|under|recommend)\b", re.I)
PRICE_CUE_RE = re.compile(r"(\$\s?\d+|\bunder\s+\$?\d+|\bbudget\b|\bcheap\b|\bworth\b)", re.I)

# Keeps hyphenated model codes / specs (wh-1000xm5, usb-c, 3-in-1) as single tokens and
# keeps 1-char parts so "usb-c" is not reduced to "usb". The sklearn default (\b\w\w+\b)
# splits on hyphens and drops single characters.
CLASSIFIER_TOKEN_PATTERN: str = r"(?u)[a-z0-9]+(?:-[a-z0-9]+)*"


class TextPreprocessorTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping the shared preprocess_text function."""

    def __init__(self, keep_intent_words: bool = True) -> None:
        self.keep_intent_words = keep_intent_words

    def fit(self, X: Iterable[str], y: Iterable[str] | None = None) -> "TextPreprocessorTransformer":
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        return [preprocess_text(str(text), keep_intent_words=self.keep_intent_words) for text in X]


class QueryMetaFeatureExtractor(BaseEstimator, TransformerMixin):
    """Handcrafted linguistic signals that distinguish product search from info questions."""

    FEATURE_NAMES: tuple[str, ...] = (
        "char_len",
        "word_count",
        "has_question_mark",
        "starts_with_question_word",
        "intent_word_count",
        "intent_word_ratio",
        "has_model_or_spec",
        "model_or_spec_count",
        "has_comparison_cue",
        "has_price_cue",
        "digit_ratio",
    )

    def __init__(self, features: tuple[str, ...] | None = None) -> None:
        # None keeps every feature; a tuple keeps only those names (used for ablations).
        self.features = features

    def __setstate__(self, state: dict) -> None:
        # Models pickled before `features` existed (v0.1.0) used every feature.
        state.setdefault("features", None)
        self.__dict__.update(state)

    def _selected(self) -> tuple[str, ...]:
        features = getattr(self, "features", None)
        if features is None:
            return self.FEATURE_NAMES
        unknown = set(features) - set(self.FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown meta features: {sorted(unknown)}")
        return tuple(name for name in self.FEATURE_NAMES if name in features)

    def fit(self, X: Iterable[str], y: Iterable[str] | None = None) -> "QueryMetaFeatureExtractor":
        return self

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(self._selected())

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for raw in X:
            text = str(raw or "").strip()
            low = text.lower()
            words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", low)
            n_words = max(len(words), 1)
            first_word = words[0] if words else ""
            intent_hits = sum(1 for w in words if w in config.INTENT_SIGNAL_WORDS)
            spec_hits = len(MODEL_CODE_RE.findall(low))
            digit_chars = sum(1 for ch in text if ch.isdigit())

            rows.append(
                [
                    float(len(text)),
                    float(len(words)),
                    1.0 if "?" in text else 0.0,
                    1.0 if first_word in config.QUESTION_STARTER_WORDS else 0.0,
                    float(intent_hits),
                    float(intent_hits) / float(n_words),
                    1.0 if spec_hits > 0 else 0.0,
                    float(spec_hits),
                    1.0 if COMPARISON_RE.search(low) else 0.0,
                    1.0 if PRICE_CUE_RE.search(low) else 0.0,
                    float(digit_chars) / float(max(len(text), 1)),
                ]
            )
        matrix = np.asarray(rows, dtype=np.float64).reshape(-1, len(self.FEATURE_NAMES))
        keep = [self.FEATURE_NAMES.index(name) for name in self._selected()]
        return matrix[:, keep]


# Surface-form signals the v0.1.0 model over-relied on ("?" => info, short => search).
SHORTCUT_META_FEATURES: tuple[str, ...] = ("char_len", "word_count", "has_question_mark", "digit_ratio")
META_FEATURE_SETS: dict[str, tuple[str, ...] | None] = {
    "all": None,
    "no_shortcuts": tuple(
        name for name in QueryMetaFeatureExtractor.FEATURE_NAMES if name not in SHORTCUT_META_FEATURES
    ),
    "none": (),
}


class _LazyEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Base class for embedding transformers that load their model lazily.

    The loaded model is never pickled: ``__getstate__`` drops it so ``joblib.dump``
    stores only the model *name*, and the weights are reloaded on first ``transform``.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("_model", None)

    def _load_model(self):  # pragma: no cover - implemented by subclasses
        raise NotImplementedError

    def _encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _get_model(self):
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def fit(self, X: Iterable[str], y: Iterable[str] | None = None) -> "_LazyEmbeddingTransformer":
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        return np.asarray(self._encode([str(x) for x in X]), dtype=np.float32)


class SentenceEmbeddingTransformer(_LazyEmbeddingTransformer):
    """Dense embedding extractor backed by sentence-transformers (PyTorch, dev only)."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME) -> None:
        super().__init__(model_name=model_name)

    def _load_model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self._get_model().encode(texts, normalize_embeddings=True)


class FastEmbedTransformer(_LazyEmbeddingTransformer):
    """Lightweight ONNX embedding extractor backed by ``fastembed`` (no PyTorch needed)."""

    def __init__(self, model_name: str = config.CLASSIFIER_FASTEMBED_MODEL) -> None:
        super().__init__(model_name=model_name)

    def _load_model(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self.model_name)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(list(self._get_model().embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)


EMBEDDING_BACKENDS: dict[str, type[_LazyEmbeddingTransformer]] = {
    "fastembed": FastEmbedTransformer,
    "sentence_transformers": SentenceEmbeddingTransformer,
}


def build_feature_pipeline(
    use_embeddings: bool = False,
    embedding_backend: str = "fastembed",
    meta_features: str = "all",
) -> FeatureUnion:
    """Build combined TF-IDF (word + char n-grams) + linguistic metadata feature union.

    ``embedding_backend`` is ``"fastembed"`` (ONNX, default) or ``"sentence_transformers"``.
    ``meta_features`` picks a set from ``META_FEATURE_SETS``: ``"all"``, ``"no_shortcuts"``
    (drops length / "?" / digit-ratio signals) or ``"none"``.
    """
    if meta_features not in META_FEATURE_SETS:
        raise ValueError(f"Unknown meta_features '{meta_features}'. Expected one of {sorted(META_FEATURE_SETS)}.")
    meta_selection = META_FEATURE_SETS[meta_features]
    transformers: list[tuple[str, BaseEstimator]] = [
        (
            "word_tfidf",
            Pipeline(
                [
                    ("preprocess", TextPreprocessorTransformer(keep_intent_words=True)),
                    (
                        "tfidf",
                        TfidfVectorizer(
                            max_features=config.TFIDF_WORD_MAX_FEATURES,
                            ngram_range=config.TFIDF_WORD_NGRAM_RANGE,
                            token_pattern=CLASSIFIER_TOKEN_PATTERN,
                            sublinear_tf=True,
                        ),
                    ),
                ]
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=config.TFIDF_CHAR_NGRAM_RANGE,
                max_features=config.TFIDF_CHAR_MAX_FEATURES,
                lowercase=True,
                sublinear_tf=True,
            ),
        ),
    ]
    if meta_selection != ():
        transformers.append(
            (
                "meta",
                Pipeline(
                    [
                        ("extract", QueryMetaFeatureExtractor(features=meta_selection)),
                        ("scale", StandardScaler()),
                    ]
                ),
            )
        )

    if use_embeddings:
        if embedding_backend not in EMBEDDING_BACKENDS:
            raise ValueError(
                f"Unknown embedding_backend '{embedding_backend}'. Expected one of {sorted(EMBEDDING_BACKENDS)}."
            )
        transformers.append(("embeddings", EMBEDDING_BACKENDS[embedding_backend]()))

    return FeatureUnion(transformers)


def split_intent_dataset(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Stratified train/test split for labelled query intent data."""
    X = df["query"].astype(str)
    y = df["label"].astype(str)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
