"""Reworded held-out split: the test faults, told in different words.

The regular splits use one fixed message template per fault, the same templates
the rule baseline was written against. This module rewrites the message lines of
the test samples with other hand-written phrasings, keeping the run header, the
labels and every value the action needs. Each fault type has two phrasings,
used in turn. Record ids end in `-R`, so predictions saved for `test.jsonl`
cannot be scored against these prompts by mistake.

CLI:
    python -m src.dataset.reworded --out data --n 600 --seed 42
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.faults import FaultSample, generate_faults
from src.faults import generator as faults

from .builder import check_size, split_samples, to_record, write_jsonl

ID_SUFFIX = "-R"
HEADER_LINES = 2  # "starting run ... target=<table>" and "reading batch rows=..."

# fault type -> phrasings; each is the message lines, filled from the action params.
TEMPLATES: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    faults.SCHEMA_DRIFT: (
        (
            "ERROR [{pipeline}] contract mismatch on {table}: incoming field '{source}' is unknown to the sink",
            "ERROR [{pipeline}] the sink still requires '{target}', which this batch no longer sends",
        ),
        (
            "WARN  [{pipeline}] producer renamed '{target}' to '{source}' without notice",
            "ERROR [{pipeline}] load into {table} rejected, header does not match the registered schema",
        ),
    ),
    faults.NULL_SPIKE: (
        (
            "ERROR [{pipeline}] completeness check failed: too many rows in {table} have no value for '{column}'",
            "WARN  [{pipeline}] share of empty values is far above the allowed limit",
        ),
        (
            "WARN  [{pipeline}] field '{column}' came through blank for most of this batch",
            "ERROR [{pipeline}] publish to {table} halted by the required-field rule",
        ),
    ),
    faults.DUPLICATE_EVENTS: (
        (
            "ERROR [{pipeline}] uniqueness check on {table} failed: '{key}' repeats across rows",
            "WARN  [{pipeline}] the source resent messages after a lost acknowledgement",
        ),
        (
            "WARN  [{pipeline}] consumer rewound its offsets and wrote the same records twice",
            "ERROR [{pipeline}] several rows in {table} now share one '{key}'",
        ),
    ),
    faults.LATE_DATA: (
        (
            "WARN  [{pipeline}] source delivered events well after the cut-off had passed",
            "ERROR [{pipeline}] {table} skipped everything stamped from {start} until {end}",
        ),
        (
            "ERROR [{pipeline}] gap detected in {table}: nothing loaded between {start} and {end}",
            "INFO  [{pipeline}] the delayed records are now available upstream",
        ),
    ),
    faults.BAD_TIMESTAMP: (
        (
            "ERROR [{pipeline}] date conversion failed on field '{column}' of {table}",
            "WARN  [{pipeline}] values use several different date layouts",
        ),
        (
            "WARN  [{pipeline}] '{column}' mixes epoch numbers, local times and free-text dates",
            "ERROR [{pipeline}] load into {table} stopped on a value that is not a valid datetime",
        ),
    ),
    faults.PARTITION_SKEW: (
        (
            "WARN  [{pipeline}] one task is handling most of the rows because '{key}' is heavily unbalanced",
            "ERROR [{pipeline}] stage on {table} timed out; spread the data over {partitions} partitions",
        ),
        (
            "ERROR [{pipeline}] executor ran out of time on a single oversized shard of {table}",
            "INFO  [{pipeline}] hot grouping key '{key}', suggested partition count: {partitions}",
        ),
    ),
}


def reword(sample: FaultSample, variant: int) -> FaultSample:
    """The same fault and label with phrasing number `variant` (wraps around)."""
    phrasings = TEMPLATES[sample.fault_type]
    values = {**sample.action["params"], "pipeline": sample.pipeline}
    body = [line.format(**values) for line in phrasings[variant % len(phrasings)]]
    header = sample.log.split("\n")[:HEADER_LINES]
    return replace(sample, sample_id=sample.sample_id + ID_SUFFIX, log="\n".join(header + body))


def build_reworded_test(n: int = 600, seed: int = 42) -> List[Dict[str, object]]:
    """Records for the test split of `build_dataset(n, seed)`, reworded."""
    check_size(n)
    used: Counter = Counter()
    records = []
    for sample in split_samples(generate_faults(n, seed=seed))["test"]:
        records.append(to_record(reword(sample, used[sample.fault_type])))
        used[sample.fault_type] += 1
    return records


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    path = Path(args.out) / "test_reworded.jsonl"
    write_jsonl(build_reworded_test(args.n, args.seed), path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
