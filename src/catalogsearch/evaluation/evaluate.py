"""End-to-end evaluation: intent classifier, IR retrieval, RAG answers and query routing.

Writes ``data/processed/evaluation_report.json`` with sections:

* ``classifier_model_comparison`` - CV / held-out comparison of LogReg, SVM, RF (optional)
* ``benchmark_classifier_metrics`` - deployed model on the disjoint benchmark: F1, ROC-AUC,
  calibration (Brier, ECE, reliability bins), per-slice errors, threshold sweep
* ``ir_metrics`` / ``ir_significance`` - TF-IDF, BM25, dense, hybrid on graded qrels with
  paired bootstrap + t-test between every pair of methods
* ``rag_metrics`` - gold-product recall@5, grounding, fallback, citation accuracy, latency
* ``routing_metrics`` - end-to-end route errors, weighted routing cost, hit rate, latency
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from catalogsearch import config
from catalogsearch.deployment.retrieval import retrieve
from catalogsearch.evaluation.classifier_metrics import (
    compute_calibration_metrics,
    compute_classifier_metrics,
    compute_slice_metrics,
    evaluate_confidence_thresholds,
    misclassified_examples,
    probabilities_matrix,
)
from catalogsearch.evaluation.ir_metrics import (
    compare_methods_significance,
    evaluate_ir_rankings,
    load_relevance_judgments,
    per_query_scores,
)
from catalogsearch.evaluation.rag_metrics import (
    extract_citations,
    summarize_rag_results,
    summarize_routing,
)

RAG_RECALL_K = 5
SIGNIFICANCE_METRIC = "nDCG@10"


def _load_benchmark(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_benchmark_intent(
    benchmark_path: Path = config.BENCHMARK_QUERIES_PATH,
) -> dict[str, Any]:
    """Evaluate the deployed classifier on benchmark_queries.json (disjoint from training)."""
    from catalogsearch.deployment.predict import get_classifier_service

    items = _load_benchmark(benchmark_path)
    queries = [item["query"] for item in items]
    y_true = [item["intent"] for item in items]
    service = get_classifier_service()
    preds = service.predict_batch(queries)
    y_pred = [p["label"] for p in preds]
    confs = [float(p["confidence"]) for p in preds]
    classes = list(config.INTENT_LABELS)
    y_proba = probabilities_matrix([p.get("probabilities") or {} for p in preds], classes)

    metrics = compute_classifier_metrics(y_true, y_pred, y_proba=y_proba, classes=classes)
    metrics["n_queries"] = len(items)
    metrics["error_rate"] = round(1.0 - metrics["accuracy"], 4)
    metrics["mean_confidence"] = round(sum(confs) / max(len(confs), 1), 4)
    metrics["low_confidence_rate"] = round(
        sum(c < config.CONFIDENCE_THRESHOLD for c in confs) / max(len(confs), 1), 4
    )
    metrics["calibration"] = compute_calibration_metrics(y_true, y_pred, y_proba, classes)
    metrics["slices"] = compute_slice_metrics(
        queries, y_true, y_pred, tags=[item.get("tags", []) for item in items]
    )
    metrics["misclassified"] = misclassified_examples(queries, y_true, y_pred, confs)
    metrics["threshold_sweep"] = evaluate_confidence_thresholds(y_true, y_pred, confs).to_dict(
        orient="records"
    )
    return metrics


def _ir_rankings(
    qrels: dict[str, dict[str, int]],
    methods: tuple[str, ...],
    top_k: int,
) -> dict[str, dict[str, list[str]]]:
    return {
        method: {
            query: [item["product_id"] for item in retrieve(query, method=method, top_k=top_k)]
            for query in qrels
        }
        for method in methods
    }


def evaluate_all_ir_methods(
    qrels_path: Path = config.RELEVANCE_JUDGMENTS_PATH,
    methods: tuple[str, ...] = config.RETRIEVAL_METHODS,
    top_k: int = 10,
) -> pd.DataFrame:
    """Benchmark TF-IDF, BM25, dense, and hybrid retrieval on relevance_judgments.csv."""
    return evaluate_ir_with_significance(qrels_path, methods, top_k)["metrics"]


def evaluate_ir_with_significance(
    qrels_path: Path = config.RELEVANCE_JUDGMENTS_PATH,
    methods: tuple[str, ...] = config.RETRIEVAL_METHODS,
    top_k: int = 10,
    metric: str = SIGNIFICANCE_METRIC,
) -> dict[str, Any]:
    """IR metrics per method, per-query ``metric`` scores, and pairwise significance tests."""
    qrels = load_relevance_judgments(qrels_path)
    rankings = _ir_rankings(qrels, methods, top_k)
    rows = [
        {"method": m, "n_queries": len(qrels), **evaluate_ir_rankings(rankings[m], qrels, ks=config.IR_EVAL_KS)}
        for m in methods
    ]
    per_query = {m: per_query_scores(rankings[m], qrels, metric=metric) for m in methods}
    return {
        "metrics": pd.DataFrame(rows),
        "per_query": per_query,
        "significance": compare_methods_significance(per_query),
    }


def _run(coro: Any) -> Any:
    """Run a coroutine from sync code, also inside Jupyter (which already has a running loop)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _fallback_in_use(result: dict[str, Any]) -> bool:
    """Prefer the RAG layer's own ``used_fallback`` flag; otherwise infer from the configured client."""
    if "used_fallback" in result:
        return bool(result["used_fallback"])
    from catalogsearch.deployment import rag

    selector = getattr(rag, "_select_llm_client", None)
    if selector is None:
        return False
    return isinstance(selector(), rag.GroundedFallbackClient)


def evaluate_rag(
    benchmark_path: Path = config.BENCHMARK_QUERIES_PATH,
    k: int = RAG_RECALL_K,
) -> dict[str, Any]:
    """Run the RAG pipeline on every gold ``info`` benchmark query (isolated from routing errors)."""
    from catalogsearch.deployment.rag import generate_answer
    from catalogsearch.deployment.retrieval import get_retriever

    items = [it for it in _load_benchmark(benchmark_path) if it["intent"] == "info"]
    known_ids = {str(p["product_id"]) for p in get_retriever()._ensure_loaded()["products"]}

    async def _run_all() -> list[dict[str, Any]]:
        records = []
        for item in items:
            t0 = time.perf_counter()
            result = await generate_answer(query=item["query"], top_k=max(k, config.RAG_TOP_K))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            retrieved = [str(p["product_id"]) for p in result.get("retrieved_products", [])]
            records.append(
                {
                    "query": item["query"],
                    "retrieved_ids": retrieved,
                    "expected_ids": item["expected_product_ids"],
                    "grounded": result.get("grounded", False),
                    "used_fallback": _fallback_in_use(result),
                    "provider": result.get("provider", config.LLM_PROVIDER),
                    "citations": extract_citations(result.get("answer", ""), retrieved, known_ids),
                    "latency_ms": latency_ms,
                }
            )
        return records

    records = _run(_run_all())
    summary = summarize_rag_results(records, k=k)
    summary["provider"] = records[0]["provider"] if records else config.LLM_PROVIDER
    summary["failures"] = [
        {"query": r["query"], "grounded": bool(r["grounded"]), "retrieved_top5": r["retrieved_ids"][:5]}
        for r in records
        if not r["grounded"] or not set(r["retrieved_ids"][:k]) & set(r["expected_ids"])
    ]
    return summary


def evaluate_routing(
    benchmark_path: Path = config.BENCHMARK_QUERIES_PATH,
    k: int = RAG_RECALL_K,
) -> dict[str, Any]:
    """Route every benchmark query through the production router (no query logging)."""
    from catalogsearch.deployment.router import route_query

    items = _load_benchmark(benchmark_path)

    async def _run_all() -> list[dict[str, Any]]:
        records = []
        for item in items:
            t0 = time.perf_counter()
            out = await route_query(query=item["query"], log_path=None)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            result = out.get("result")
            products = result if isinstance(result, list) else (result or {}).get("retrieved_products", [])
            records.append(
                {
                    "query": item["query"],
                    "true_intent": item["intent"],
                    "route": out["route"],
                    "product_ids": [str(p["product_id"]) for p in products],
                    "expected_ids": item["expected_product_ids"],
                    "latency_ms": latency_ms,
                }
            )
        return records

    records = _run(_run_all())
    summary = summarize_routing(records, k=k)
    summary["misrouted"] = [
        {"query": r["query"], "true_intent": r["true_intent"], "route": r["route"]}
        for r in records
        if r["route"] not in {"hybrid", {"search": "retrieval", "info": "rag"}[r["true_intent"]]}
    ]
    return summary


def dataset_summary(
    benchmark_path: Path = config.BENCHMARK_QUERIES_PATH,
    qrels_path: Path = config.RELEVANCE_JUDGMENTS_PATH,
) -> dict[str, Any]:
    """Sizes of the evaluation datasets plus the leakage check result."""
    from catalogsearch.evaluation.dataset_checks import find_leakage

    bench = _load_benchmark(benchmark_path)
    qrels = pd.read_csv(qrels_path)
    return {
        "benchmark_queries": len(bench),
        "benchmark_intents": pd.Series([b["intent"] for b in bench]).value_counts().to_dict(),
        "qrels_queries": int(qrels["query"].nunique()),
        "qrels_rows": len(qrels),
        "qrels_grade_counts": {int(k): int(v) for k, v in qrels["relevance"].value_counts().sort_index().items()},
        "benchmark_training_overlap": len(find_leakage(bench)),
    }


def run_full_evaluation(
    report_path: Path = config.EVALUATION_REPORT_PATH,
    include_model_comparison: bool = True,
    include_rag: bool = True,
) -> dict[str, Any]:
    """Run every evaluation stage and write the JSON report."""
    config.ensure_directories()
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "llm_provider": config.LLM_PROVIDER,
        "datasets": dataset_summary(),
    }
    if include_model_comparison:
        from catalogsearch.data_collection.label_queries import load_intent_dataset
        from catalogsearch.training.train_classifier import train_and_compare_models

        comparison = train_and_compare_models(load_intent_dataset())["comparison"]
        report["classifier_model_comparison"] = comparison.to_dict(orient="records")

    report["benchmark_classifier_metrics"] = evaluate_benchmark_intent()
    ir = evaluate_ir_with_significance()
    report["ir_metrics"] = ir["metrics"].to_dict(orient="records")
    report["ir_significance"] = {"metric": SIGNIFICANCE_METRIC, "pairs": ir["significance"]}
    if include_rag:
        report["rag_metrics"] = evaluate_rag()
        report["routing_metrics"] = evaluate_routing()

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_report(report: dict[str, Any]) -> None:
    if "classifier_model_comparison" in report:
        print("=== Classifier Model Comparison ===")
        print(pd.DataFrame(report["classifier_model_comparison"]).to_string(index=False))
    bm = report["benchmark_classifier_metrics"]
    cal = bm["calibration"]
    print(f"\n=== Benchmark Classifier ({bm['n_queries']} disjoint queries) ===")
    print(
        f"Accuracy={bm['accuracy']:.4f} | F1(macro)={bm['f1_macro']:.4f} | ROC-AUC={bm['roc_auc']} | "
        f"Brier={cal['brier_score']} | ECE={cal['ece']} | Mean conf={bm['mean_confidence']:.4f}"
    )
    print("Slices: " + ", ".join(f"{k}={v['error_rate']:.2f} (n={v['support']})" for k, v in bm["slices"].items()))
    print("\n=== IR Retrieval Metrics ===")
    print(pd.DataFrame(report["ir_metrics"]).to_string(index=False))
    sig = pd.DataFrame(report["ir_significance"]["pairs"])
    if not sig.empty:
        print(f"\n=== Paired significance on {report['ir_significance']['metric']} ===")
        cols = ["method_a", "method_b", "mean_diff_b_minus_a", "bootstrap_p_value", "t_test_p_value", "significant"]
        print(sig[cols].to_string(index=False))
    if "rag_metrics" in report:
        rag = report["rag_metrics"]
        print(f"\n=== RAG ({rag['n_queries']} info queries, provider={rag['provider']}) ===")
        print(
            f"Recall@5={rag['retrieval_recall@5']} | Hit@5={rag['retrieval_hit_rate@5']} | "
            f"Grounded={rag['grounding_pass_rate']} | Fallback={rag['fallback_rate']} | "
            f"Citation acc={rag['citation_accuracy']} | p50={rag['latency']['p50_ms']}ms "
            f"p95={rag['latency']['p95_ms']}ms"
        )
        rt = report["routing_metrics"]
        print(f"\n=== End-to-end routing ({rt['n_queries']} queries) ===")
        print(
            f"Error rate={rt['routing_error_rate']} | Hybrid rate={rt['hybrid_rate']} | "
            f"Mean cost={rt['mean_routing_cost']} | Hit@5={rt['end_to_end_hit_rate@5']} | "
            f"p95={rt['latency']['p95_ms']}ms"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for full system evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate classifier, IR, RAG and routing.")
    parser.add_argument("--output", type=Path, default=config.EVALUATION_REPORT_PATH)
    parser.add_argument("--skip-model-comparison", action="store_true",
                        help="Skip re-training LogReg/SVM/RF for CV comparison (faster, used in CI).")
    parser.add_argument("--skip-rag", action="store_true", help="Skip RAG and routing evaluation.")
    parser.add_argument("--gates", action="store_true",
                        help="Exit non-zero if the report misses the quality gates.")
    args = parser.parse_args(argv)

    report = run_full_evaluation(
        report_path=args.output,
        include_model_comparison=not args.skip_model_comparison,
        include_rag=not args.skip_rag,
    )
    _print_report(report)
    print(f"\nReport written to {args.output}")
    if args.gates:
        from catalogsearch.evaluation.quality_gates import (
            check_quality_gates,
            format_gate_results,
            gates_passed,
        )

        results = check_quality_gates(report)
        print("\n" + format_gate_results(results))
        return 0 if gates_passed(results) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
