"""Comparison report: several predictors scored on the same held-out split.

Systems are named `prompt -> text` predictors (rule baseline, base model, tuned
SLM). Model outputs generated elsewhere (for example on a Colab GPU) are read
from a predictions JSONL with one `{"id": ..., "output": "<raw text>"}` per line,
so the report itself needs no model, GPU or network. A record with no prediction
counts as invalid output and the CLI warns about it. The CLI refuses a file that
matches no record at all (for example one made from another split), so a mix-up is
not reported as a 0% score. It also refuses a system name used twice (including
the built-in `rule-baseline`), which would silently replace a row of the report,
and a predictions file that gives one id twice (for example two runs appended
together), since only the last output would be scored. Every line needs an "id"
and an "output" holding the raw model text as a string: an output saved as a
nested JSON object is refused rather than silently scored as invalid. Stored
outputs are replayed by prompt, so two records with the same prompt but different
predictions are refused too.

CLI:
    python -m src.eval.compare --data data/test.jsonl \
        --pred base-model=preds_base.jsonl --pred slm-lora=preds_slm.jsonl \
        --out comparison.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from .harness import EvalReport, baseline_predictor, evaluate, load_jsonl

Predictor = Callable[[str], str]


def predictions_predictor(records: Iterable[dict], preds: Dict[str, str]) -> Predictor:
    """Predictor replaying stored outputs, looked up by record id via its prompt.

    A predictor only sees the prompt, so records that share one must have the
    same output. Raises ValueError otherwise (including when only one of them
    has a prediction) instead of scoring one record with another's output.
    """
    by_prompt: Dict[str, str] = {}
    first_id: Dict[str, str] = {}
    for r in records:
        prompt, output = r["prompt"], preds.get(r["id"], "")
        if by_prompt.setdefault(prompt, output) != output:
            raise ValueError(
                f"records {first_id[prompt]!r} and {r['id']!r} have the same prompt "
                "but different predictions"
            )
        first_id.setdefault(prompt, r["id"])
    return lambda prompt: by_prompt.get(prompt, "")


def load_predictions(path) -> Dict[str, str]:
    """Read predictions JSONL as {id: output}.

    Raises ValueError on a repeated id, or on a line that is not an object with
    an "id" and a string "output".
    """
    preds: Dict[str, str] = {}
    for n, r in enumerate(load_jsonl(path), 1):
        if not (isinstance(r, dict) and "id" in r and isinstance(r.get("output"), str)):
            # str() on a parsed object would score a right answer as invalid JSON
            raise ValueError(f'prediction {n} needs an "id" and a string "output" (the raw model text)')
        rec_id = str(r["id"])
        if rec_id in preds:  # a dict would silently keep only the last output
            raise ValueError(f"prediction id {rec_id!r} appears more than once")
        preds[rec_id] = r["output"]
    return preds


def write_predictions(records: Iterable[dict], predict: Predictor, path) -> None:
    """Run `predict` on every record and save the raw outputs as predictions JSONL.

    Missing parent folders are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps({"id": r["id"], "output": predict(r["prompt"])}) + "\n")


def compare(records: List[dict], systems: Dict[str, Predictor]) -> Dict[str, EvalReport]:
    """Score every system on the same records, preserving insertion order."""
    return {name: evaluate(records, pred) for name, pred in systems.items()}


def format_comparison(reports: Dict[str, EvalReport]) -> str:
    """Markdown report: overall table plus per-fault exact-match by system."""
    names = list(reports)
    lines = [
        "| system | n | valid JSON | action acc | exact match |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in reports.items():
        lines.append(
            f"| {name} | {r.n} | {r.valid_json_rate:.1%} | {r.action_accuracy:.1%} | {r.exact_match:.1%} |"
        )
    faults = sorted({f for r in reports.values() for f in r.per_fault})
    lines += ["", "Exact match by fault type:", "", "| fault type | " + " | ".join(names) + " |",
              "|---|" + "---:|" * len(names)]
    for fault in faults:
        cells = []
        for r in reports.values():
            s = r.per_fault.get(fault)
            cells.append(f"{s['exact']}/{s['n']}" if s else "-")
        lines.append(f"| {fault} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Compare baseline and model predictions")
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--pred", action="append", default=[], metavar="NAME=FILE",
                    help="predictions JSONL ({id, output}) for a named system")
    ap.add_argument("--out", help="write the markdown report here")
    args = ap.parse_args(argv)
    records = load_jsonl(args.data)
    systems: Dict[str, Predictor] = {"rule-baseline": baseline_predictor}
    for spec in args.pred:
        name, _, path = spec.partition("=")
        if not name or not path:
            ap.error(f"--pred expects NAME=FILE, got {spec!r}")
        if name in systems:  # a repeat would silently replace the earlier row
            ap.error(f"--pred name {name!r} is already in the report; give each system its own name")
        try:
            preds = load_predictions(path)
        except ValueError as e:  # also a line that is not JSON
            ap.error(f"{name} ({path}): {e}")
        missing = sum(r["id"] not in preds for r in records)
        if records and missing == len(records):
            ap.error(
                f"{name} ({path}): no prediction id matches any record; "
                "were the predictions made from another split?"
            )
        if missing:
            print(
                f"warning: {name} ({path}): {missing} of {len(records)} records have no "
                "prediction and count as invalid",
                file=sys.stderr,
            )
        try:
            systems[name] = predictions_predictor(records, preds)
        except ValueError as e:
            ap.error(f"{name} ({path}): {e}")
    text = format_comparison(compare(records, systems))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
