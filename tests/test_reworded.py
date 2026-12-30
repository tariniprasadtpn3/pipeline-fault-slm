import json
from collections import Counter

import pytest

from src.agent import validate_action
from src.baseline import diagnose
from src.dataset.builder import build_dataset, build_prompt, split_samples
from src.dataset.reworded import HEADER_LINES, TEMPLATES, build_reworded_test, main, reword
from src.eval.compare import predictions_predictor
from src.eval.harness import evaluate
from src.faults import ACTIONS, FAULT_TYPES, generate_faults

# Params with one allowed or default value, which a log does not need to spell out.
CONSTANT_PARAMS = {"condition", "keep", "timezone"}
SAMPLES = generate_faults(120, seed=7)
ALL_VARIANTS = [(s, v) for s in SAMPLES for v in range(len(TEMPLATES[s.fault_type]))]


def test_every_fault_type_has_distinct_phrasings():
    assert set(TEMPLATES) == set(FAULT_TYPES)
    for phrasings in TEMPLATES.values():
        assert len(phrasings) >= 2 and len(set(phrasings)) == len(phrasings)


def test_reworded_log_keeps_header_label_and_needed_values():
    for sample, variant in ALL_VARIANTS:
        out = reword(sample, variant)
        lines, original = out.log.split("\n"), sample.log.split("\n")
        assert lines[:HEADER_LINES] == original[:HEADER_LINES]
        assert not set(lines[HEADER_LINES:]) & set(original[HEADER_LINES:])
        assert out.action == sample.action and validate_action(out.action).ok
        body = "\n".join(lines[HEADER_LINES:])
        assert "{" not in body
        for name, value in out.action["params"].items():
            if name not in CONSTANT_PARAMS | {"table"}:
                assert str(value) in body, (sample.fault_type, variant, name)
        assert f"target={out.action['params']['table']}" in lines[0]


def test_no_rule_matches_any_phrasing():
    for sample, variant in ALL_VARIANTS:
        assert diagnose(sample.log) is not None
        assert diagnose(reword(sample, variant).log) is None


def test_matches_test_split_labels_with_new_ids_and_prompts():
    plain = build_dataset(600, seed=42)
    reworded = build_reworded_test(600, seed=42)
    assert [r["id"] for r in reworded] == [r["id"] + "-R" for r in plain["test"]]
    assert [r["completion"] for r in reworded] == [r["completion"] for r in plain["test"]]
    prompts = {r["prompt"] for r in reworded}
    assert len(prompts) == len(reworded) == 60
    assert not prompts & {r["prompt"] for split in plain.values() for r in split}
    assert reworded == build_reworded_test(600, seed=42)


def test_both_phrasings_are_used_equally_for_every_fault():
    test_split = split_samples(generate_faults(600, seed=42))["test"]
    logs = {r["id"]: r["prompt"] for r in build_reworded_test(600, seed=42)}
    for fault in FAULT_TYPES:
        used = Counter(
            v
            for s in test_split
            if s.fault_type == fault
            for v in range(len(TEMPLATES[fault]))
            if build_prompt(reword(s, v).log) == logs[s.sample_id + "-R"]
        )
        assert used == {0: 5, 1: 5}, fault


def test_predictions_saved_for_plain_test_split_do_not_score():
    plain = build_dataset(600, seed=42)["test"]
    preds = {r["id"]: r["completion"] for r in plain}  # perfect on test.jsonl
    records = build_reworded_test(600, seed=42)
    assert evaluate(records, predictions_predictor(records, preds)).valid == 0
    own = {r["id"]: r["completion"] for r in records}
    assert evaluate(records, predictions_predictor(records, own)).exact_match == pytest.approx(1.0)


def test_cli_writes_jsonl(tmp_path, capsys):
    main(["--out", str(tmp_path), "--n", "60", "--seed", "4"])
    path = tmp_path / "test_reworded.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == build_reworded_test(60, seed=4)
    assert str(path) in capsys.readouterr().out


def test_cli_refuses_too_small_size(tmp_path):
    with pytest.raises(ValueError, match="at least 18"):
        main(["--out", str(tmp_path), "--n", "17"])
    assert not list(tmp_path.iterdir())


def test_variant_wraps_around_and_reword_leaves_the_sample_untouched():
    for sample in SAMPLES[:30]:
        n = len(TEMPLATES[sample.fault_type])
        before = (sample.sample_id, sample.log, dict(sample.action))
        assert reword(sample, n).log == reword(sample, 0).log
        assert reword(sample, n + 1).log == reword(sample, 1).log
        assert reword(sample, 0).sample_id == sample.sample_id + "-R"
        assert (sample.sample_id, sample.log, dict(sample.action)) == before


def test_build_is_deterministic_and_seed_sensitive():
    first = build_reworded_test(60, seed=3)
    assert build_reworded_test(60, seed=3) == first
    assert build_reworded_test(60, seed=4) != first


def test_cli_creates_a_missing_output_folder(tmp_path):
    out = tmp_path / "nested" / "data"
    main(["--out", str(out), "--n", "30", "--seed", "1"])
    lines = (out / "test_reworded.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(build_reworded_test(30, seed=1))
    assert all(json.loads(line)["id"].endswith("-R") for line in lines)


def test_reworded_logs_never_leak_the_action_name_or_fault_label():
    # A rephrased log that names its own answer would let a model score well by copying it.
    for sample, variant in ALL_VARIANTS:
        text = reword(sample, variant).log.lower()
        for action in ACTIONS:
            assert action not in text, (sample.sample_id, variant, action)
        for fault in FAULT_TYPES:
            assert fault not in text, (sample.sample_id, variant, fault)
