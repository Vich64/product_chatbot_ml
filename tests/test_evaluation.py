"""Unit tests for classifier and IR evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from catalogsearch.evaluation.classifier_metrics import (
    compute_classifier_metrics,
    evaluate_confidence_thresholds,
)
from catalogsearch.evaluation.ir_metrics import (
    average_precision,
    evaluate_ir_rankings,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_classifier_metrics_and_thresholds():
    y_true = ["search", "search", "info", "info"]
    y_pred = ["search", "info", "info", "info"]
    y_proba = np.array([[0.1, 0.9], [0.6, 0.4], [0.95, 0.05], [0.85, 0.15]])

    metrics = compute_classifier_metrics(y_true, y_pred, y_proba=y_proba, classes=["info", "search"])
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["roc_auc"] is not None

    confs = [0.90, 0.60, 0.95, 0.85]
    sweep = evaluate_confidence_thresholds(y_true, y_pred, confs, thresholds=(0.50, 0.70, 0.90))
    # At threshold 0.70, the single misclassified 0.60 query is filtered out -> 100% selective accuracy
    row_70 = sweep[sweep["threshold"] == 0.70].iloc[0]
    assert row_70["coverage"] == 0.75
    assert row_70["selective_accuracy"] == 1.0


def test_ir_metrics_exact_values():
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d1", "d3"}

    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(1.0)
    # AP = (1/1 + 2/3) / 2 = 5/6
    assert average_precision(retrieved, relevant) == pytest.approx(5.0 / 6.0)
    assert reciprocal_rank(["d2", "d3", "d1"], relevant) == pytest.approx(0.5)

    qrels_single = {"d1": 3, "d2": 0, "d3": 2, "d4": 1}
    # Ideal ordering is d1(3), d3(2), d4(1), d2(0) -> perfect nDCG = 1.0
    assert ndcg_at_k(["d1", "d3", "d4", "d2"], qrels_single, k=4) == pytest.approx(1.0)
    assert 0.0 < ndcg_at_k(["d2", "d1", "d3", "d4"], qrels_single, k=4) < 1.0


def test_aggregate_ir_evaluation():
    rankings = {"q1": ["a", "b", "c"], "q2": ["x", "y"]}
    qrels = {"q1": {"a": 3, "c": 2, "b": 0}, "q2": {"y": 3, "x": 0}}
    scores = evaluate_ir_rankings(rankings, qrels, ks=(2, 3))
    assert scores["MRR"] == pytest.approx(0.75)
    assert scores["MAP"] == pytest.approx(
        mean_average_precision(rankings, {"q1": {"a", "c"}, "q2": {"y"}}), abs=1e-4
    )
    assert scores["MRR"] == pytest.approx(
        mean_reciprocal_rank(rankings, {"q1": {"a", "c"}, "q2": {"y"}}), abs=1e-4
    )
    assert "nDCG@3" in scores


# ---------------------------------------------------------------------------
# Calibration & slice metrics
# ---------------------------------------------------------------------------
def test_brier_and_ece_exact_values():
    from catalogsearch.evaluation.classifier_metrics import (
        brier_score,
        expected_calibration_error,
        overconfident_error_rate,
        reliability_table,
    )

    y_true = ["info", "search", "info", "search"]
    y_pred = ["info", "search", "search", "search"]
    classes = ["info", "search"]
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.0, 1.0]])
    # P(info) = [0.9, 0.2, 0.3, 0.0] vs y=[1,0,1,0] -> (0.01 + 0.04 + 0.49 + 0) / 4 = 0.135
    assert brier_score(y_true, proba, classes) == pytest.approx(0.135)

    confs = proba.max(axis=1)  # [0.9, 0.8, 0.7, 1.0]; only the 0.7 prediction is wrong
    bins = reliability_table(y_true, y_pred, confs, n_bins=10)
    # Right-inclusive bins: 0.9 -> (0.8, 0.9], 1.0 -> (0.9, 1.0]
    assert bins[8]["count"] == 1 and bins[9]["count"] == 1
    # gaps: 0.7 (acc 0) -> .7, 0.8 (acc 1) -> .2, 0.9 (acc 1) -> .1, 1.0 (acc 1) -> 0
    assert expected_calibration_error(y_true, y_pred, confs) == pytest.approx(0.25, abs=1e-4)
    assert overconfident_error_rate(y_true, y_pred, confs, threshold=0.65) == pytest.approx(0.25)
    assert overconfident_error_rate(y_true, y_pred, confs, threshold=0.9) == 0.0


def test_perfectly_calibrated_predictions_have_zero_ece():
    from catalogsearch.evaluation.classifier_metrics import expected_calibration_error

    y = ["info"] * 4
    assert expected_calibration_error(y, y, [1.0] * 4) == 0.0


def test_slice_metrics_cover_short_noqmark_and_price_queries():
    from catalogsearch.evaluation.classifier_metrics import compute_slice_metrics, query_slices

    assert "short" in query_slices("iphone or pixel", "info")
    assert "info_no_qmark" in query_slices("is 128gb enough for a phone", "info")
    assert "price" in query_slices("laptops below 400 dollars", "search")
    assert "price" in query_slices("power bank under $25", "search")
    assert "typo" in query_slices("lapotp rtx", "search", tags=["typo"])

    slices = compute_slice_metrics(
        ["laptop for coding", "pixel 7", "phones under $200"],
        ["info", "search", "search"],
        ["search", "search", "search"],
    )
    assert slices["info_no_qmark"] == {"support": 1, "errors": 1, "error_rate": 1.0}
    assert slices["intent:search"]["errors"] == 0
    assert slices["price"]["support"] == 1


def test_probabilities_matrix_orders_columns_by_class():
    from catalogsearch.evaluation.classifier_metrics import probabilities_matrix

    mat = probabilities_matrix([{"search": 0.7, "info": 0.3}], ["info", "search"])
    assert mat.tolist() == [[0.3, 0.7]]


# ---------------------------------------------------------------------------
# IR per-query scores & significance testing
# ---------------------------------------------------------------------------
def test_per_query_scores_and_paired_significance():
    from catalogsearch.evaluation.ir_metrics import (
        compare_methods_significance,
        paired_bootstrap_test,
        paired_t_test,
        per_query_scores,
    )

    qrels = {"q1": {"a": 3, "b": 0}, "q2": {"y": 2}, "q3": {"z": 0}}
    scores = per_query_scores({"q1": ["a", "b"], "q2": ["x", "y"]}, qrels, metric="RR")
    assert scores == {"q1": 1.0, "q2": 0.5}  # q3 has no relevant docs -> excluded

    a = [0.1, 0.2, 0.15, 0.3, 0.25, 0.2, 0.1, 0.3]
    b = [x + 0.3 + 0.01 * (i % 3) for i, x in enumerate(a)]
    boot = paired_bootstrap_test(a, b, n_resamples=2000)
    assert boot["mean_diff"] == pytest.approx(0.31, abs=0.01)
    assert boot["p_value"] < 0.01
    assert paired_t_test(a, a) == {"t_stat": 0.0, "p_value": 1.0}

    same = paired_bootstrap_test(a, a, n_resamples=500)
    assert same["p_value"] == 1.0

    rows = compare_methods_significance(
        {"weak": dict(enumerate(a)), "strong": dict(enumerate(b))}, n_resamples=2000
    )
    assert rows[0]["method_a"] == "weak" and rows[0]["significant"] is True


def test_paired_bootstrap_rejects_unpaired_inputs():
    from catalogsearch.evaluation.ir_metrics import paired_bootstrap_test

    with pytest.raises(ValueError):
        paired_bootstrap_test([0.1, 0.2], [0.3])


# ---------------------------------------------------------------------------
# RAG & routing metrics
# ---------------------------------------------------------------------------
def test_recall_at_k_is_normalized_by_min_expected_and_k():
    from catalogsearch.evaluation.rag_metrics import hit_at_k, recall_at_k_expected

    expected = [f"p{i}" for i in range(10)]
    assert recall_at_k_expected(["p0", "p1", "p2", "p3", "p4"], expected, k=5) == 1.0
    assert recall_at_k_expected(["x", "p1"], ["p1", "p2"], k=5) == 0.5
    assert recall_at_k_expected(["x"], [], k=5) == 0.0
    assert hit_at_k(["x", "y", "p9"], expected, k=3) == 1.0
    assert hit_at_k(["x", "y", "z", "p9"], expected, k=3) == 0.0


def test_extract_citations_flags_ungrounded_ids_without_prefix_collisions():
    from catalogsearch.evaluation.rag_metrics import extract_citations

    retrieved = ["ptc_computer:2954", "amazon:B07SXTTW96"]
    known = ["ptc_computer:29", "ptc_computer:2954", "amazon:B07SXTTW96", "amazon:B000000000"]
    answer = (
        "[1] Laptop | ID: ptc_computer:2954 | Rating: 4.5\n"
        "Also consider amazon:B000000000 and see [2], [7]."
    )
    cites = extract_citations(answer, retrieved, known)
    assert set(cites["valid"]) == {"ptc_computer:2954", "amazon:B07SXTTW96"}
    assert "ptc_computer:29" not in cites["invalid"]  # no substring false positive
    assert set(cites["invalid"]) == {"amazon:B000000000", "[7]"}


def test_summarize_rag_results_and_routing():
    from catalogsearch.evaluation.rag_metrics import routing_cost, summarize_rag_results, summarize_routing

    records = [
        {"retrieved_ids": ["a", "b"], "expected_ids": ["a"], "grounded": True, "used_fallback": True,
         "citations": {"valid": ["a"], "invalid": []}, "latency_ms": 10.0},
        {"retrieved_ids": ["c"], "expected_ids": ["z"], "grounded": False, "used_fallback": False,
         "citations": {"valid": [], "invalid": ["x"]}, "latency_ms": 30.0},
    ]
    rag = summarize_rag_results(records, k=5)
    assert rag["retrieval_recall@5"] == 0.5
    assert rag["grounding_pass_rate"] == 0.5
    assert rag["fallback_rate"] == 0.5
    assert rag["citation_accuracy"] == 0.5
    assert rag["gold_citation_rate"] == 0.5
    assert rag["latency"]["p50_ms"] == 20.0

    assert routing_cost("info", "retrieval") == 1.0
    assert routing_cost("search", "rag") == 0.5
    routes = summarize_routing(
        [
            {"true_intent": "info", "route": "retrieval", "latency_ms": 5, "product_ids": ["a"], "expected_ids": ["a"]},
            {"true_intent": "search", "route": "hybrid", "latency_ms": 5, "product_ids": [], "expected_ids": ["a"]},
            {"true_intent": "search", "route": "retrieval", "latency_ms": 5, "product_ids": [], "expected_ids": ["a"]},
            {"true_intent": "info", "route": "rag", "latency_ms": 5, "product_ids": [], "expected_ids": ["a"]},
        ]
    )
    assert routes["routing_error_rate"] == 0.25  # hybrid is not counted as an error
    assert routes["hybrid_rate"] == 0.25
    assert routes["mean_routing_cost"] == pytest.approx((1.0 + 0.2) / 4)
    assert routes["end_to_end_hit_rate@5"] == 0.25


# ---------------------------------------------------------------------------
# Quality gates
# ---------------------------------------------------------------------------
def _passing_report() -> dict:
    return {
        "datasets": {"benchmark_queries": 80, "qrels_queries": 40, "benchmark_training_overlap": 0},
        "benchmark_classifier_metrics": {
            "accuracy": 0.95, "f1_macro": 0.95, "roc_auc": 0.99, "error_rate": 0.05,
            "calibration": {"ece": 0.03, "overconfident_error_rate": 0.0},
        },
        "ir_metrics": [
            {"method": "hybrid", "nDCG@10": 0.8, "MRR": 0.9},
            {"method": "bm25", "nDCG@10": 0.7, "MRR": 0.8},
            {"method": "dense", "nDCG@10": 0.6, "MRR": 0.7},
        ],
    }


def test_quality_gates_pass_fail_and_optional_sections():
    from catalogsearch.evaluation.quality_gates import check_quality_gates, gates_passed

    report = _passing_report()
    results = check_quality_gates(report)
    assert gates_passed(results)
    skipped = [r for r in results if r["note"].startswith("skipped")]
    assert skipped and all(r["passed"] for r in skipped)  # rag/routing absent (--skip-rag)

    report["datasets"]["benchmark_training_overlap"] = 2
    assert not gates_passed(check_quality_gates(report))

    report = _passing_report()
    report["benchmark_classifier_metrics"]["roc_auc"] = None  # the v0.1.0 bug must fail CI
    failed = [r for r in check_quality_gates(report) if not r["passed"]]
    assert [r["name"] for r in failed] == ["classifier ROC-AUC"]


def test_quality_gate_targets_only_block_when_strict():
    from catalogsearch.evaluation.quality_gates import check_quality_gates, gates_passed

    report = _passing_report()
    report["ir_metrics"][0]["nDCG@10"] = 0.70  # above floor, below v0.2.0 target
    assert gates_passed(check_quality_gates(report))
    assert not gates_passed(check_quality_gates(report, strict_targets=True))


# ---------------------------------------------------------------------------
# Judgment rubric
# ---------------------------------------------------------------------------
def test_judgment_rubric_grades():
    from catalogsearch.evaluation.judgments import JudgmentSpec, grade_product, term_in

    spec = JudgmentSpec("sony wh-1000xm5", "headphones", must=(("sony",), ("wh-1000xm5",)),
                        exclude=("case",))
    exact = {"category": "headphones", "title": "Sony WH1000XM5 Wireless ANC", "brand": "Sony"}
    other_sony = {"category": "headphones", "title": "Sony MDR-E9LP", "brand": "Sony"}
    case = {"category": "headphones", "title": "Sony WH-1000XM5 Case", "brand": "Sony"}
    speaker = {"category": "speaker", "title": "Sony WH-1000XM5", "brand": "Sony"}
    assert grade_product(spec, exact) == 3  # hyphen-insensitive model code match
    assert grade_product(spec, other_sony) == 1
    assert grade_product(spec, case) == 0
    assert grade_product(spec, speaker) == 0

    priced = JudgmentSpec("laptop under $500", "laptop", max_price=500)
    assert grade_product(priced, {"category": "laptop", "title": "HP 14", "price": 450}) == 3
    assert grade_product(priced, {"category": "laptop", "title": "HP 14", "price": 900}) == 1
    assert grade_product(priced, {"category": "laptop", "title": "HP 14", "price": None}) == 1

    # Plain words never match inside other words via the squashed fallback.
    assert not term_in("stand", " dual standby phone ", "dualstandbyphone")
    assert term_in("type-c", " typec charger ", "typeccharger")
    assert term_in("usb-c", " usb c charger ", "usbccharger")  # short codes: boundary match only


# ---------------------------------------------------------------------------
# Labeled dataset integrity (also enforced by CI via dataset_checks)
# ---------------------------------------------------------------------------
def test_benchmark_has_zero_normalized_overlap_with_training_data():
    from catalogsearch.evaluation.dataset_checks import find_leakage, load_benchmark, normalize_query

    assert normalize_query("  iPhone 15 Pro Max?? ") == normalize_query("iphone 15 pro max")
    assert find_leakage(load_benchmark()) == []


def test_find_leakage_detects_normalized_duplicates(tmp_path):
    from catalogsearch.evaluation.dataset_checks import find_leakage

    train = tmp_path / "train.csv"
    train.write_text("query,label\nSony WH-1000XM5,search\n", encoding="utf-8")
    bench = [{"query": "sony wh 1000xm5", "intent": "search"}, {"query": "laptop", "intent": "search"}]
    assert find_leakage(bench, training_paths=(train,)) == ["sony wh 1000xm5"]


def test_labeled_datasets_pass_all_validation_checks():
    from catalogsearch.evaluation.dataset_checks import run_all_checks

    assert run_all_checks() == []


def test_validation_rejects_bad_benchmark_and_qrels():
    import pandas as pd

    from catalogsearch.evaluation.dataset_checks import validate_benchmark, validate_relevance_judgments

    errors = validate_benchmark([{"query": "", "intent": "other", "expected_product_ids": []}])
    assert len(errors) == 3
    too_small = [{"query": f"q{i}", "intent": "search", "expected_product_ids": ["p"]} for i in range(3)]
    assert any("< required" in e for e in validate_benchmark(too_small))

    qrels = pd.DataFrame(
        {"query_id": [1, 1], "query": ["q", "q"], "product_id": ["a", "a"], "relevance": [5, 1]}
    )
    errors = validate_relevance_judgments(qrels, min_queries=1)
    assert any("0-3" in e for e in errors) and any("duplicate" in e for e in errors)


def test_qrels_match_the_documented_rubric():
    """Every committed judgment must equal its rubric grade (no silent hand edits)."""
    import pandas as pd

    from catalogsearch import config
    from catalogsearch.evaluation.judgment_specs import QRELS_SPECS
    from catalogsearch.evaluation.judgments import grade_product, load_catalog

    catalog = {str(p["product_id"]): p for p in load_catalog()}
    specs = {s.query: s for s in QRELS_SPECS}
    qrels = pd.read_csv(config.RELEVANCE_JUDGMENTS_PATH)
    assert set(qrels["query"]) == set(specs)
    mismatches = [
        (row.query, row.product_id)
        for row in qrels.itertuples()
        if grade_product(specs[row.query], catalog[row.product_id]) != row.relevance
    ]
    assert mismatches == []


def test_benchmark_evaluation_reports_roc_auc_and_calibration():
    from catalogsearch.evaluation.evaluate import evaluate_benchmark_intent

    metrics = evaluate_benchmark_intent()
    assert metrics["n_queries"] >= 50
    assert metrics["roc_auc"] is not None
    assert {"brier_score", "ece", "reliability"} <= set(metrics["calibration"])
    assert "info_no_qmark" in metrics["slices"]
