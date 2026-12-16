"""Intent classifier inference service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from catalogsearch import config
from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.training.train_classifier import (
    build_classifier_pipeline,
    load_latest_model,
    save_model_artifact,
)


class IntentClassifierService:
    """Lazy-loading wrapper around the latest versioned intent classifier."""

    def __init__(
        self,
        model: Pipeline | None = None,
        models_dir: Path = config.MODELS_DIR,
    ) -> None:
        self._model = model
        self._metadata: dict[str, Any] = {}
        self.models_dir = models_dir

    def _ensure_loaded(self) -> Pipeline:
        if self._model is not None:
            return self._model
        try:
            self._model, self._metadata = load_latest_model(self.models_dir)
        except FileNotFoundError:
            # Bootstrap baseline model from labelled queries if none has been saved yet
            df = load_intent_dataset()
            pipe = build_classifier_pipeline("logistic_regression")
            pipe.fit(df["query"].astype(str), df["label"].astype(str))
            save_model_artifact(pipe, model_name="logistic_regression", models_dir=self.models_dir)
            self._model, self._metadata = load_latest_model(self.models_dir)
        return self._model

    @property
    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()
        return self._metadata

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self._ensure_loaded().classes_]

    def predict_proba(self, queries: list[str]) -> np.ndarray:
        """Return an (n_queries, n_classes) probability matrix, columns ordered as ``classes``."""
        model = self._ensure_loaded()
        texts = [str(q or "").strip() for q in queries]
        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(texts), dtype=float)
        # Hard-label models: one-hot "probabilities"
        preds = model.predict(texts)
        classes = list(model.classes_)
        out = np.zeros((len(texts), len(classes)), dtype=float)
        for row, label in enumerate(preds):
            out[row, classes.index(label)] = 1.0
        return out

    def predict_batch(self, queries: list[str]) -> list[dict[str, Any]]:
        """Classify many queries at once (one vectorised model call)."""
        queries = list(queries)
        results: list[dict[str, Any]] = [self._empty_prediction()] * len(queries)
        idx = [i for i, q in enumerate(queries) if str(q or "").strip()]
        if not idx:
            return results
        probs = self.predict_proba([queries[i] for i in idx])
        classes = self.classes
        for row, i in enumerate(idx):
            best = int(np.argmax(probs[row]))
            results[i] = {
                "label": classes[best],
                "confidence": round(float(probs[row][best]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs[row])},
            }
        return results

    @staticmethod
    def _empty_prediction() -> dict[str, Any]:
        uniform = 1.0 / len(config.INTENT_LABELS)
        return {
            "label": "search",
            "confidence": round(uniform, 4),
            "probabilities": {label: round(uniform, 4) for label in config.INTENT_LABELS},
        }

    def predict(self, query: str) -> dict[str, Any]:
        """Classify a single query.

        Returns ``{'label': 'search'|'info', 'confidence': float, 'probabilities': {label: float}}``.
        ``confidence`` is the (calibrated) probability of ``label``; ``probabilities`` holds every class.
        """
        return self.predict_batch([query])[0]


_DEFAULT_SERVICE: IntentClassifierService | None = None


def get_classifier_service() -> IntentClassifierService:
    """Return process-wide singleton IntentClassifierService."""
    global _DEFAULT_SERVICE
    if _DEFAULT_SERVICE is None:
        _DEFAULT_SERVICE = IntentClassifierService()
    return _DEFAULT_SERVICE


def reset_classifier_service() -> None:
    """Reset cached singleton (useful after retraining or in unit tests)."""
    global _DEFAULT_SERVICE
    _DEFAULT_SERVICE = None


def classify_intent(query: str) -> dict[str, Any]:
    """Module contract: returns {'label', 'confidence', 'probabilities'} for one query."""
    return get_classifier_service().predict(query)
