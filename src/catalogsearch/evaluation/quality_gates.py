"""Minimum quality gates evaluated against ``evaluation_report.json`` (used by CI).

Two kinds of checks:

* **Gates** (blocking): regression floors set a safe margin below the current measured baseline.
  A PR that drops below one of these fails CI.
* **Targets** (non-blocking): the v0.2.0 roadmap goals from ``docs/TEAM_TASKS.md``. They are
  reported so progress is visible, but do not fail CI until the owning member ships the upgrade
  (promote a target into ``GATES`` once it is met).

CLI::

    python -m catalogsearch.evaluation.quality_gates [--report path] [--strict-targets]
"""

from __future__ import annotations

import argparse
import json
import operator
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from catalogsearch import config


@dataclass(frozen=True)
class Gate:
    name: str
    path: tuple[str | int | tuple[str, str], ...]
    op: str
    threshold: float
    optional: bool = False  # skip (pass) when the report section is absent, e.g. --skip-rag

    def describe(self) -> str:
        return f"{self.name} {self.op} {self.threshold}"


_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
}

# (method, metric) tuples select a row of the ir_metrics list by its "method".
GATES: tuple[Gate, ...] = (
    Gate("benchmark size", ("datasets", "benchmark_queries"), ">=", 50),
    Gate("qrels judged queries", ("datasets", "qrels_queries"), ">=", 30),
    Gate("train/benchmark leakage", ("datasets", "benchmark_training_overlap"), "==", 0),
    Gate("classifier accuracy", ("benchmark_classifier_metrics", "accuracy"), ">=", 0.85),
    Gate("classifier macro F1", ("benchmark_classifier_metrics", "f1_macro"), ">=", 0.85),
    Gate("classifier ROC-AUC", ("benchmark_classifier_metrics", "roc_auc"), ">=", 0.90),
    Gate("classifier ECE", ("benchmark_classifier_metrics", "calibration", "ece"), "<=", 0.10),
    Gate("confident (>=0.9) error rate",
         ("benchmark_classifier_metrics", "calibration", "overconfident_error_rate"), "<=", 0.05),
    Gate("hybrid nDCG@10", ("ir_metrics", ("hybrid", "nDCG@10")), ">=", 0.60),
    Gate("bm25 nDCG@10", ("ir_metrics", ("bm25", "nDCG@10")), ">=", 0.55),
    Gate("hybrid MRR", ("ir_metrics", ("hybrid", "MRR")), ">=", 0.70),
    Gate("RAG grounding pass rate", ("rag_metrics", "grounding_pass_rate"), ">=", 0.90, True),
    Gate("RAG citation accuracy", ("rag_metrics", "citation_accuracy"), ">=", 0.90, True),
    Gate("RAG retrieval recall@5", ("rag_metrics", "retrieval_recall@5"), ">=", 0.10, True),
    Gate("RAG p95 latency ms", ("rag_metrics", "latency", "p95_ms"), "<=", 10_000, True),
    Gate("routing error rate", ("routing_metrics", "routing_error_rate"), "<=", 0.15, True),
    Gate("mean routing cost", ("routing_metrics", "mean_routing_cost"), "<=", 0.15, True),
)

TARGETS: tuple[Gate, ...] = (
    Gate("hybrid nDCG@10 (v0.2.0 target)", ("ir_metrics", ("hybrid", "nDCG@10")), ">=", 0.75),
    Gate("dense nDCG@10 (v0.2.0 target)", ("ir_metrics", ("dense", "nDCG@10")), ">=", 0.55),
    Gate("benchmark error rate (v0.2.0 target)", ("benchmark_classifier_metrics", "error_rate"),
         "<=", 0.15),
    Gate("RAG hit rate@5", ("rag_metrics", "retrieval_hit_rate@5"), ">=", 0.50, True),
)


def _lookup(report: dict[str, Any], path: tuple[Any, ...]) -> Any:
    node: Any = report
    for key in path:
        if isinstance(key, tuple):
            method, metric = key
            rows = [r for r in node or [] if r.get("method") == method]
            if not rows:
                return None
            node = rows[0].get(metric)
        elif isinstance(node, dict):
            if key not in node:
                return None
            node = node[key]
        else:
            return None
    return node


def _evaluate(gates: tuple[Gate, ...], report: dict[str, Any], blocking: bool) -> list[dict[str, Any]]:
    results = []
    for gate in gates:
        section_present = _lookup(report, gate.path[:1]) is not None
        value = _lookup(report, gate.path)
        if value is None and gate.optional and not section_present:
            passed, note = True, "skipped (section not in report)"
        elif value is None:
            passed, note = False, "missing / null in report"
        else:
            passed, note = _OPS[gate.op](float(value), gate.threshold), ""
        results.append(
            {
                "name": gate.name,
                "check": f"{gate.op} {gate.threshold}",
                "value": value,
                "passed": passed,
                "blocking": blocking,
                "note": note,
            }
        )
    return results


def check_quality_gates(report: dict[str, Any], strict_targets: bool = False) -> list[dict[str, Any]]:
    """Evaluate blocking gates plus roadmap targets (blocking only when ``strict_targets``)."""
    return _evaluate(GATES, report, blocking=True) + _evaluate(TARGETS, report, blocking=strict_targets)


def gates_passed(results: list[dict[str, Any]]) -> bool:
    return all(r["passed"] for r in results if r["blocking"])


def format_gate_results(results: list[dict[str, Any]]) -> str:
    lines = ["=== Quality Gates ==="]
    for r in results:
        status = "PASS" if r["passed"] else ("FAIL" if r["blocking"] else "MISS")
        kind = "" if r["blocking"] else " (target)"
        note = f"  [{r['note']}]" if r["note"] else ""
        lines.append(f"[{status}] {r['name']}{kind}: {r['value']} (need {r['check']}){note}")
    lines.append("Result: " + ("PASSED" if gates_passed(results) else "FAILED"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check evaluation_report.json against quality gates.")
    parser.add_argument("--report", type=Path, default=config.EVALUATION_REPORT_PATH)
    parser.add_argument("--strict-targets", action="store_true",
                        help="Also fail on v0.2.0 roadmap targets.")
    args = parser.parse_args(argv)

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    results = check_quality_gates(report, strict_targets=args.strict_targets)
    print(format_gate_results(results))
    return 0 if gates_passed(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
