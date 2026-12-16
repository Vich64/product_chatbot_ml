"""Unit tests for intent classifier training, versioning, and search index building."""

from __future__ import annotations

from pathlib import Path

from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.preprocessing.clean_products import clean_product_record
from catalogsearch.training.build_indices import build_indices_in_memory
from catalogsearch.training.train_classifier import (
    load_latest_model,
    save_model_artifact,
    train_and_compare_models,
    tune_classifier,
)


def test_train_and_compare_models_runs_all_three_families():
    df = load_intent_dataset()
    out = train_and_compare_models(df)
    comp = out["comparison"]

    assert set(comp["model"]) == {"logistic_regression", "svm", "random_forest"}
    assert out["best_model_name"] in {"logistic_regression", "svm", "random_forest"}
    # Classifier should easily clear 80% F1 on electronics search vs info queries
    assert float(comp["test_f1_macro"].max()) >= 0.80


def test_tune_and_save_versioned_model(tmp_path: Path):
    df = load_intent_dataset()
    out = train_and_compare_models(df, model_names=("logistic_regression",))
    split = out["split"]
    tuned, info = tune_classifier(split["X_train"], split["y_train"], model_name="logistic_regression")
    assert "best_params" in info

    saved_path = save_model_artifact(tuned, model_name="logistic_regression", metrics=info, models_dir=tmp_path)
    assert saved_path.exists()
    assert (tmp_path / "latest.json").exists()

    loaded_model, meta = load_latest_model(models_dir=tmp_path)
    assert meta["model_name"] == "logistic_regression"
    preds = loaded_model.predict(["iPhone 15 Pro Max", "which laptop is best for coding?"])
    assert list(preds) == ["search", "info"]


def test_build_indices_in_memory():
    sample_products = [
        clean_product_record(
            {
                "product_id": "p1",
                "title": "Sony WH-1000XM5 Wireless Noise Cancelling Headphones",
                "description": "Industry leading ANC over-ear Bluetooth headphones.",
                "brand": "Sony",
                "category": "headphones",
                "price": 279.0,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p2",
                "title": "Apple iPhone 15 Pro Max 256GB Titanium",
                "description": "Flagship smartphone with A17 Pro chip and titanium body.",
                "brand": "Apple",
                "category": "smartphone",
                "price": 1099.0,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p3",
                "title": "Anker 65W GaN USB-C Fast Wall Charger",
                "description": "Compact 3-port GaN charger for laptops and phones.",
                "brand": "Anker",
                "category": "charger",
                "price": 39.99,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p4",
                "title": "NOBIS 20000mAh 65W Laptop Power Bank",
                "description": "High capacity portable battery charger with USB-C PD.",
                "brand": "NOBIS",
                "category": "powerbank",
                "price": 45.0,
                "source": "test",
            }
        ),
    ]
    bundle = build_indices_in_memory(sample_products, dense_backend="svd", svd_components=3)
    assert len(bundle["products"]) == 4
    assert bundle["tfidf_matrix"].shape[0] == 4
    assert bundle["dense_embeddings"].shape[0] == 4
    assert bundle["dense_backend"] in {"svd", "tfidf_dense"}


def test_classifier_tfidf_keeps_hyphenated_model_codes():
    from catalogsearch.preprocessing.features import build_feature_pipeline

    union = build_feature_pipeline()
    union.fit(["sony wh-1000xm5 headphones", "usb-c 3-in-1 charger", "is it worth it?"])
    vocab = union.transformer_list[0][1].named_steps["tfidf"].vocabulary_
    for token in ("wh-1000xm5", "usb-c", "3-in-1"):
        assert token in vocab


def test_embedding_transformer_does_not_pickle_model_weights():
    import pickle

    from catalogsearch.preprocessing.features import FastEmbedTransformer

    transformer = FastEmbedTransformer()
    transformer._model = object()  # stand-in for loaded ONNX/PyTorch weights
    restored = pickle.loads(pickle.dumps(transformer))
    assert restored._model is None
    assert restored.model_name == transformer.model_name


def test_meta_feature_sets_for_ablation():
    from catalogsearch.preprocessing.features import (
        SHORTCUT_META_FEATURES,
        QueryMetaFeatureExtractor,
        build_feature_pipeline,
    )

    full = QueryMetaFeatureExtractor().transform(["is 16gb ram enough?"])
    assert full.shape == (1, len(QueryMetaFeatureExtractor.FEATURE_NAMES))

    no_shortcuts = build_feature_pipeline(meta_features="no_shortcuts")
    meta = dict(no_shortcuts.transformer_list)["meta"].named_steps["extract"]
    assert not set(SHORTCUT_META_FEATURES) & set(meta.get_feature_names_out())

    names = [name for name, _ in build_feature_pipeline(meta_features="none").transformer_list]
    assert "meta" not in names


def test_predict_returns_full_class_probabilities():
    from catalogsearch.deployment.predict import IntentClassifierService
    from catalogsearch.training.train_classifier import build_classifier_pipeline

    df = load_intent_dataset()
    pipe = build_classifier_pipeline("logistic_regression")
    pipe.fit(df["query"], df["label"])
    service = IntentClassifierService(model=pipe)

    pred = service.predict("which laptop is best for coding?")
    assert set(pred["probabilities"]) == {"search", "info"}
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-3
    assert pred["confidence"] == max(pred["probabilities"].values())

    batch = service.predict_batch(["airpods pro 2", "", "is 16gb ram enough"])
    assert len(batch) == 3
    assert batch[1]["probabilities"] == {"search": 0.5, "info": 0.5}
    assert service.predict_proba(["airpods pro 2"]).shape == (1, 2)


# ---------------------------------------------------------------------------
# Hard-query regression tests (v0.1.0 failed 41-46% of these)
# ---------------------------------------------------------------------------
HARD_QUERY_MAX_ERROR_RATE = 0.15


def _normalize(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9$]+", " ", str(text).lower()).strip()


def test_training_data_is_disjoint_from_benchmark_and_hard_queries():
    import json

    from catalogsearch import config
    from catalogsearch.training.train_classifier import HARD_QUERIES_PATH

    train = {_normalize(q) for q in load_intent_dataset()["query"]}
    benchmark = {
        _normalize(row["query"])
        for row in json.loads(config.BENCHMARK_QUERIES_PATH.read_text(encoding="utf-8"))
    }
    hard = {_normalize(q) for q in load_intent_dataset(HARD_QUERIES_PATH)["query"]}
    assert len(train) >= 500
    assert not train & benchmark
    assert not train & hard


def test_tfidf_classifier_passes_hard_queries():
    """Embedding-free model (the fallback / CI config) must stay under 15% hard-query error."""
    from catalogsearch.training.train_classifier import build_classifier_pipeline, evaluate_hard_queries

    df = load_intent_dataset()
    pipe = build_classifier_pipeline("logistic_regression", meta_features="all", calibrate=True)
    pipe.fit(df["query"], df["label"])
    hard = evaluate_hard_queries(pipe)

    assert hard["n"] >= 40
    assert hard["error_rate"] < HARD_QUERY_MAX_ERROR_RATE, hard["errors"]
    assert hard["high_confidence_errors"] == 0, hard["errors"]


def test_boundary_queries_are_routed_correctly():
    """Specific shortcut traps: '?' on a search query, no '?' on a short info query."""
    from catalogsearch.training.train_classifier import build_classifier_pipeline

    df = load_intent_dataset()
    pipe = build_classifier_pipeline("logistic_regression", meta_features="all", calibrate=True)
    pipe.fit(df["query"], df["label"])
    cases = {
        "do you have the pixel 9?": "search",
        "show me anker power banks": "search",
        "laptop": "search",
        "is 32gb ram overkill": "info",
        "oled vs mini led": "info",
    }
    preds = dict(zip(cases, pipe.predict(list(cases))))
    assert preds == cases


def test_saved_production_model_passes_hard_queries():
    """The versioned artifact in models/ must meet the <15% hard-query target."""
    import importlib.util

    import pytest

    from catalogsearch.training.train_classifier import evaluate_hard_queries

    model, meta = load_latest_model()
    uses_embeddings = meta.get("metrics", {}).get("features", {}).get("use_embeddings", False)
    if uses_embeddings and importlib.util.find_spec("fastembed") is None:
        pytest.skip("fastembed not installed")

    hard = evaluate_hard_queries(model)
    assert hard["error_rate"] < HARD_QUERY_MAX_ERROR_RATE, hard["errors"]
    assert hard["high_confidence_errors"] == 0, hard["errors"]
