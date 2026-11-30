"""docs/results.md must match what the code actually produces."""

from pathlib import Path

from src.dataset.builder import build_dataset
from src.dataset.reworded import build_reworded_test
from src.eval.compare import compare, format_comparison
from src.eval.harness import baseline_predictor

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results.md"


def _baseline_table(records):
    return format_comparison(compare(records, {"rule-baseline": baseline_predictor}))


def test_results_doc_matches_a_fresh_baseline_run():
    table = _baseline_table(build_dataset(n=600, seed=42)["test"])
    assert table in RESULTS.read_text(encoding="utf-8")


def test_results_doc_matches_a_fresh_reworded_run():
    table = _baseline_table(build_reworded_test(n=600, seed=42))
    assert table in RESULTS.read_text(encoding="utf-8")
