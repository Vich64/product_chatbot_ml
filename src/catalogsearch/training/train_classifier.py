"""Train, compare, tune, and version the ML query-intent classifier."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from catalogsearch import config
from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.evaluation.classifier_metrics import compute_classifier_metrics
from catalogsearch.preprocessing.features import build_feature_pipeline, split_intent_dataset

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "svm", "random_forest")
CALIBRATION_CV_FOLDS: int = 5
HIGH_CONFIDENCE_ERROR_THRESHOLD: float = 0.90
HARD_QUERIES_PATH: Path = config.LABELED_DATA_DIR / "hard_intent_queries.csv"


def _make_base_estimator(model_name: str, random_state: int = config.RANDOM_STATE):
    """Instantiate an uncalibrated classifier estimator by name."""
    name = model_name.lower()
    if name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    if name == "svm":
        return LinearSVC(C=1.0, class_weight="balanced", random_state=random_state)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_NAMES}.")


def _make_estimator(
    model_name: str,
    random_state: int = config.RANDOM_STATE,
    calibrate: bool = True,
):
    """Instantiate a classifier, wrapped in CalibratedClassifierCV when ``calibrate``.

    LinearSVC has no predict_proba, so it is always calibrated.
    """
    base = _make_base_estimator(model_name, random_state=random_state)
    if calibrate or model_name.lower() == "svm":
        return CalibratedClassifierCV(estimator=base, cv=CALIBRATION_CV_FOLDS, method="sigmoid")
    return base


def build_classifier_pipeline(
    model_name: str = "logistic_regression",
    use_embeddings: bool = False,
    random_state: int = config.RANDOM_STATE,
    meta_features: str = "all",
    calibrate: bool = True,
    embedding_backend: str = "fastembed",
) -> Pipeline:
    """Build an end-to-end sklearn Pipeline (features -> (calibrated) classifier)."""
    return Pipeline(
        [
            (
                "features",
                build_feature_pipeline(
                    use_embeddings=use_embeddings,
                    embedding_backend=embedding_backend,
                    meta_features=meta_features,
                ),
            ),
            (
                "clf",
                _make_estimator(model_name=model_name, random_state=random_state, calibrate=calibrate),
            ),
        ]
    )


def _hyperparam_prefix(pipe: Pipeline) -> str:
    """Grid-search prefix for the base estimator's params (inside a calibration wrapper or not)."""
    return "clf__estimator__" if isinstance(pipe.named_steps["clf"], CalibratedClassifierCV) else "clf__"


def calibration_summary(
    y_true: list[str] | pd.Series,
    proba: np.ndarray,
    classes: list[str],
    positive_label: str = "info",
    n_bins: int = 10,
) -> dict[str, float]:
    """Brier score (on ``positive_label``) and expected calibration error of the top class."""
    y = np.asarray([str(v) for v in y_true])
    proba = np.asarray(proba, dtype=float)
    pos_idx = classes.index(positive_label)
    brier = float(np.mean((proba[:, pos_idx] - (y == positive_label).astype(float)) ** 2))

    confidence = proba.max(axis=1)
    correct = (np.asarray(classes)[proba.argmax(axis=1)] == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return {"brier": round(brier, 4), "ece": round(float(ece), 4)}


def evaluate_hard_queries(
    model: Pipeline,
    path: Path = HARD_QUERIES_PATH,
    high_confidence: float = HIGH_CONFIDENCE_ERROR_THRESHOLD,
) -> dict[str, Any]:
    """Score a fitted model on the held-out hard query set (short / ambiguous / conversational)."""
    df = load_intent_dataset(path)
    if df.empty:
        return {"n": 0}
    proba = model.predict_proba(df["query"].tolist())
    classes = [str(c) for c in model.classes_]
    preds = np.asarray(classes)[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    wrong = preds != df["label"].to_numpy()
    errors = [
        {"query": q, "label": t, "pred": p, "confidence": round(float(c), 4)}
        for q, t, p, c, w in zip(df["query"], df["label"], preds, conf, wrong)
        if w
    ]
    return {
        "n": int(len(df)),
        "n_errors": int(wrong.sum()),
        "error_rate": round(float(wrong.mean()), 4),
        "high_confidence_errors": int((wrong & (conf > high_confidence)).sum()),
        **calibration_summary(df["label"], proba, classes),
        "errors": errors,
    }


ABLATION_CONFIGS: tuple[dict[str, Any], ...] = (
    {"name": "v0.1 (all meta, uncalibrated)", "meta_features": "all", "calibrate": False},
    {"name": "all meta, calibrated", "meta_features": "all", "calibrate": True},
    {"name": "no shortcut meta, calibrated", "meta_features": "no_shortcuts", "calibrate": True},
    {"name": "tfidf only, calibrated", "meta_features": "none", "calibrate": True},
    {
        "name": "no shortcut meta + fastembed, calibrated",
        "meta_features": "no_shortcuts",
        "calibrate": True,
        "use_embeddings": True,
    },
    {
        "name": "tfidf + fastembed, calibrated",
        "meta_features": "none",
        "calibrate": True,
        "use_embeddings": True,
    },
)


def run_ablation(
    df: pd.DataFrame,
    configs: tuple[dict[str, Any], ...] = ABLATION_CONFIGS,
    model_name: str = "logistic_regression",
    hard_queries_path: Path = HARD_QUERIES_PATH,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Compare feature/calibration configurations on CV F1 and the hard query set."""
    X = df["query"].astype(str)
    y = df["label"].astype(str)
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=random_state)
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        options = {k: v for k, v in cfg.items() if k != "name"}
        pipe = build_classifier_pipeline(model_name=model_name, random_state=random_state, **options)
        cv_scores = cross_validate(pipe, X, y, cv=cv, scoring=["f1_macro"], n_jobs=1)
        pipe.fit(X, y)
        hard = evaluate_hard_queries(pipe, path=hard_queries_path)
        rows.append(
            {
                "config": cfg["name"],
                "cv_f1_macro": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
                "hard_error_rate": hard["error_rate"],
                "hard_high_conf_errors": hard["high_confidence_errors"],
                "hard_brier": hard["brier"],
                "hard_ece": hard["ece"],
            }
        )
    return pd.DataFrame(rows)


def train_and_compare_models(
    df: pd.DataFrame,
    model_names: tuple[str, ...] = MODEL_NAMES,
    use_embeddings: bool = False,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
    meta_features: str = "all",
    calibrate: bool = True,
) -> dict[str, Any]:
    """Train Logistic Regression baseline + SVM + Random Forest and compare CV & test metrics."""
    X_train, X_test, y_train, y_test = split_intent_dataset(
        df, test_size=test_size, random_state=random_state
    )

    min_class_count = int(y_train.value_counts().min())
    cv_splits = max(2, min(config.CV_FOLDS, min_class_count))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name in model_names:
        pipe = build_classifier_pipeline(
            model_name=name,
            use_embeddings=use_embeddings,
            random_state=random_state,
            meta_features=meta_features,
            calibrate=calibrate,
        )
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
        classes = list(pipe.classes_)
        test_metrics = compute_classifier_metrics(y_test, y_pred, y_proba=y_proba, classes=classes)

        fitted_models[name] = pipe
        results.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
                "cv_accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
                "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
                "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 4),
                "test_accuracy": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_precision_macro": test_metrics["precision_macro"],
                "test_recall_macro": test_metrics["recall_macro"],
                "test_roc_auc": test_metrics["roc_auc"],
            }
        )

    comparison_df = pd.DataFrame(results).sort_values(
        by=["cv_f1_macro_mean", "test_f1_macro"], ascending=False
    ).reset_index(drop=True)
    best_name = str(comparison_df.iloc[0]["model"])

    return {
        "comparison": comparison_df,
        "models": fitted_models,
        "best_model_name": best_name,
        "best_model": fitted_models[best_name],
        "split": {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        },
    }


def tune_classifier(
    X_train: pd.Series,
    y_train: pd.Series,
    model_name: str = "logistic_regression",
    use_embeddings: bool = False,
    random_state: int = config.RANDOM_STATE,
    meta_features: str = "all",
    calibrate: bool = True,
) -> tuple[Pipeline, dict[str, Any]]:
    """Run stratified GridSearchCV for the selected classifier family."""
    pipe = build_classifier_pipeline(
        model_name=model_name,
        use_embeddings=use_embeddings,
        random_state=random_state,
        meta_features=meta_features,
        calibrate=calibrate,
    )
    base_grids: dict[str, dict[str, list[Any]]] = {
        "logistic_regression": {"C": [0.25, 1.0, 4.0, 10.0]},
        "svm": {"C": [0.25, 1.0, 4.0]},
        "random_forest": {"n_estimators": [100, 200], "max_depth": [None, 8, 16]},
    }
    prefix = _hyperparam_prefix(pipe)
    grid = {f"{prefix}{key}": values for key, values in base_grids.get(model_name, {}).items()}
    min_class_count = int(pd.Series(y_train).value_counts().min())
    cv_splits = max(2, min(config.CV_FOLDS, min_class_count))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    search = GridSearchCV(
        pipe,
        param_grid=grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    info = {
        "model_name": model_name,
        "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
        "best_cv_f1_macro": round(float(search.best_score_), 4),
    }
    return search.best_estimator_, info


def save_model_artifact(
    pipeline: Pipeline,
    model_name: str,
    metrics: dict[str, Any] | None = None,
    models_dir: Path = config.MODELS_DIR,
) -> Path:
    """Save a versioned classifier artifact with UTC timestamp and update latest.json."""
    models_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"intent_classifier_{model_name}_{timestamp}"
    model_path = models_dir / f"{stem}.joblib"
    meta_path = models_dir / f"{stem}.json"

    joblib.dump(pipeline, model_path)
    metadata = {
        "model_file": model_path.name,
        "model_name": model_name,
        "created_at_utc": timestamp,
        "classes": list(pipeline.classes_) if hasattr(pipeline, "classes_") else list(config.INTENT_LABELS),
        "metrics": metrics or {},
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    pointer_path = models_dir / "latest.json"
    pointer_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path


def load_latest_model(models_dir: Path = config.MODELS_DIR) -> tuple[Pipeline, dict[str, Any]]:
    """Load the most recently saved classifier model and its metadata."""
    pointer_path = models_dir / "latest.json"
    if pointer_path.exists():
        meta = json.loads(pointer_path.read_text(encoding="utf-8"))
        candidate = models_dir / meta["model_file"]
        if candidate.exists():
            return joblib.load(candidate), meta

    candidates = sorted(models_dir.glob("intent_classifier_*.joblib"))
    if not candidates:
        raise FileNotFoundError(
            f"No saved classifier model found in {models_dir}. Run `python -m catalogsearch.training.train_classifier` first."
        )
    latest_path = candidates[-1]
    meta_path = latest_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"model_file": latest_path.name}
    return joblib.load(latest_path), meta


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: train models, tune best model, refit, and save versioned artifact."""
    parser = argparse.ArgumentParser(description="Train and version the intent classifier.")
    parser.add_argument("--data", type=Path, default=config.INTENT_QUERIES_PATH)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument(
        "--model",
        type=str,
        choices=["auto", *MODEL_NAMES],
        default="auto",
        help="Model family to tune & save ('auto' picks best CV F1).",
    )
    parser.add_argument(
        "--use-embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include fastembed (ONNX) sentence embeddings in the feature union (default: on).",
    )
    parser.add_argument(
        "--meta-features",
        choices=["all", "no_shortcuts", "none"],
        default="none",
        help="Handcrafted meta-feature set (default 'none': best in the ablation study).",
    )
    parser.add_argument(
        "--calibrate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wrap the classifier in CalibratedClassifierCV (default: on).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Only run the feature/calibration ablation study and print the table.",
    )
    args = parser.parse_args(argv)

    df = load_intent_dataset(args.data)
    print(f"Loaded {len(df)} labelled queries ({df['label'].value_counts().to_dict()})")

    if args.ablation:
        print(run_ablation(df).to_string(index=False))
        return 0

    feature_options = {
        "use_embeddings": args.use_embeddings,
        "meta_features": args.meta_features,
        "calibrate": args.calibrate,
    }
    comparison_out = train_and_compare_models(df, **feature_options)
    print("\nModel Comparison (CV + Held-out Test):")
    print(comparison_out["comparison"].to_string(index=False))

    chosen_name = comparison_out["best_model_name"] if args.model == "auto" else args.model
    split = comparison_out["split"]
    tuned_model, tune_info = tune_classifier(
        split["X_train"],
        split["y_train"],
        model_name=chosen_name,
        **feature_options,
    )
    y_pred = tuned_model.predict(split["X_test"])
    y_proba = tuned_model.predict_proba(split["X_test"]) if hasattr(tuned_model, "predict_proba") else None
    test_metrics = compute_classifier_metrics(
        split["y_test"], y_pred, y_proba=y_proba, classes=list(tuned_model.classes_)
    )
    print(f"\nTuned '{chosen_name}': params={tune_info['best_params']} | test_f1={test_metrics['f1_macro']:.4f}")

    # Refit tuned hyperparameters on the full dataset before persisting for production inference
    tuned_model.fit(df["query"].astype(str), df["label"].astype(str))
    hard = evaluate_hard_queries(tuned_model)
    if hard.get("n"):
        print(
            f"Hard queries: {hard['n_errors']}/{hard['n']} wrong ({hard['error_rate']:.1%}), "
            f">90%-confident errors={hard['high_confidence_errors']}, brier={hard['brier']}, ece={hard['ece']}"
        )
    saved_path = save_model_artifact(
        tuned_model,
        model_name=chosen_name,
        metrics={
            "features": feature_options,
            "tuning": tune_info,
            "held_out_test": {
                k: v for k, v in test_metrics.items() if k != "classification_report"
            },
            "hard_queries": hard,
            "train_rows": int(len(df)),
        },
        models_dir=args.models_dir,
    )
    print(f"Saved versioned classifier -> {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
