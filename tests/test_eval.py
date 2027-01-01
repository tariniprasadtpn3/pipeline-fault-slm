import json

from src.dataset import build_dataset
from src.eval import baseline_predictor, evaluate, format_report, load_jsonl
from src.eval.harness import INVALID, main

TEST = build_dataset(n=120, seed=5)["test"]


def _oracle(prompt):
    by_prompt = {r["prompt"]: r["completion"] for r in TEST}
    return by_prompt[prompt]


def test_oracle_scores_perfectly():
    rep = evaluate(TEST, _oracle)
    assert rep.n == len(TEST) > 0
    assert rep.valid_json_rate == rep.action_accuracy == rep.exact_match == 1.0
    for fault, row in rep.confusion.items():
        assert len(row) == 1


def test_baseline_is_perfect_on_synthetic_test_split():
    rep = evaluate(TEST, baseline_predictor)
    assert rep.exact_match == 1.0


def test_garbage_output_counts_as_invalid():
    rep = evaluate(TEST, lambda p: "I think you should restart it")
    assert rep.valid_json_rate == 0.0 and rep.action_accuracy == 0.0
    assert all(set(c) == {INVALID} for c in rep.confusion.values())


def test_right_action_wrong_params_is_not_exact():
    def pred(prompt):
        d = json.loads(_oracle(prompt))
        if d["action"] == "deduplicate":
            d["params"]["keep"] = "earliest"
        return json.dumps(d)

    rep = evaluate(TEST, pred)
    dedupe = rep.per_fault["duplicate_events"]
    assert dedupe["action"] == dedupe["n"] and dedupe["exact"] == 0
    assert rep.action_accuracy == 1.0 and rep.exact_match < 1.0


def test_confusion_records_wrong_action_names():
    fixed = json.dumps({"action": "repartition", "params": {"key": "sku", "table": "orders", "partitions": 8}})
    rep = evaluate(TEST, lambda p: fixed)
    assert rep.confusion["null_spike"]["repartition"] == rep.per_fault["null_spike"]["n"]
    assert rep.per_fault["partition_skew"]["action"] == rep.per_fault["partition_skew"]["n"]
    assert 0 < rep.action_accuracy < 1


def test_empty_input_does_not_divide_by_zero():
    rep = evaluate([], _oracle)
    assert rep.n == 0 and rep.action_accuracy == 0.0


def test_format_report_lists_every_fault_type():
    text = format_report(evaluate(TEST, baseline_predictor), "baseline")
    assert "baseline: n=" in text and "partition_skew" in text


def test_cli_reads_jsonl(tmp_path, capsys):
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in TEST) + "\n")
    assert len(load_jsonl(path)) == len(TEST)
    main(["--data", str(path)])
    assert "rule-baseline" in capsys.readouterr().out


def test_baseline_predictor_says_no_action_for_an_unmatched_log():
    prompt = "Failure log:\nnothing recognisable happened here\n\nReturn the remediation as JSON."
    assert baseline_predictor(prompt) == "no action"
    rec = {"prompt": prompt, "completion": _oracle(TEST[0]["prompt"]), "fault_type": "null_spike"}
    rep = evaluate([rec], baseline_predictor)
    assert rep.valid == 0 and rep.confusion["null_spike"][INVALID] == 1


def test_fenced_json_output_is_scored_as_valid():
    rep = evaluate(TEST, lambda p: "```json\n" + _oracle(p) + "\n```")
    assert rep.valid_json_rate == rep.exact_match == 1.0


def test_per_fault_counts_add_up_to_totals():
    rep = evaluate(TEST, baseline_predictor)
    assert sum(s["n"] for s in rep.per_fault.values()) == rep.n
    assert sum(s["exact"] for s in rep.per_fault.values()) == rep.exact
    assert all(sum(c.values()) == rep.per_fault[f]["n"] for f, c in rep.confusion.items())


def test_load_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "gaps.jsonl"
    path.write_text(json.dumps(TEST[0]) + "\n\n   \n" + json.dumps(TEST[1]) + "\n\n")
    assert [r["id"] for r in load_jsonl(path)] == [TEST[0]["id"], TEST[1]["id"]]


def test_format_report_on_an_empty_run_shows_zero_rates():
    text = format_report(evaluate([], _oracle), "empty")
    assert "empty: n=0" in text and "valid_json=0.0%" in text and "exact_match=0.0%" in text


def test_exact_matches_never_exceed_action_matches_or_valid_outputs():
    rep = evaluate(TEST, baseline_predictor)
    assert rep.exact <= rep.action_correct <= rep.valid <= rep.n
    for s in rep.per_fault.values():
        assert s["exact"] <= s["action"] <= s["valid"] <= s["n"]


def test_wrong_but_valid_action_is_valid_not_correct_and_named_in_confusion():
    # Always answer with one fixed valid action: valid everywhere, correct only
    # for faults whose label is that action, and never marked <invalid>.
    fixed = json.dumps({"action": "deduplicate", "params": {"key": "order_id", "table": "orders", "keep": "latest"}})
    rep = evaluate(TEST, lambda p: fixed)
    assert rep.valid == rep.n
    assert rep.action_correct < rep.n
    for row in rep.confusion.values():
        assert set(row) == {"deduplicate"}
    assert INVALID not in {k for row in rep.confusion.values() for k in row}


def test_per_fault_stats_are_independent_when_only_one_fault_is_answered():
    target_fault = TEST[0]["fault_type"]
    by_prompt = {r["prompt"]: r for r in TEST}

    def only_one_fault(prompt):
        rec = by_prompt[prompt]
        return rec["completion"] if rec["fault_type"] == target_fault else "nope"

    rep = evaluate(TEST, only_one_fault)
    for fault, s in rep.per_fault.items():
        if fault == target_fault:
            assert s["exact"] == s["n"] > 0
        else:
            assert s["valid"] == s["action"] == s["exact"] == 0


def test_baseline_predictor_handles_a_prompt_without_the_log_markers():
    # no "Failure log:" header and no trailing instruction: the whole text is the log
    assert baseline_predictor("") == "no action"
    assert baseline_predictor("all good, nothing to see") == "no action"


def test_a_raising_predictor_propagates_instead_of_being_scored_as_invalid():
    def boom(prompt):
        raise RuntimeError("model crashed")

    import pytest

    with pytest.raises(RuntimeError):
        evaluate(TEST[:1], boom)


def test_format_report_counts_every_invalid_output_in_the_confusion_column():
    rec = TEST[0]
    outputs = iter(["x", "{}", "nope"])
    rep = evaluate([rec, rec, rec], lambda prompt: next(outputs))
    text = format_report(rep, "m")
    assert f"{INVALID}=3" in text
    assert text.splitlines()[0].startswith("m: n=3")


def test_non_string_predictor_output_is_rejected_cleanly():
    rep = evaluate(TEST[:2], lambda prompt: None)
    assert rep.n == 2 and rep.valid == 0
    assert sum(rep.confusion[TEST[0]["fault_type"]].values()) >= 1


def test_param_key_order_and_whitespace_do_not_affect_exact_match():
    by_prompt = {r["prompt"]: json.loads(r["completion"]) for r in TEST}

    def reordered(prompt):
        action = by_prompt[prompt]
        params = {k: action[k] for k in reversed(list(action)) if k != "action"}
        return "  " + json.dumps({**params, "action": action["action"]}, indent=2) + "\n\n"

    rep = evaluate(TEST, reordered)
    assert rep.valid_json_rate == rep.action_accuracy == rep.exact_match == 1.0


def test_confusion_counts_per_fault_sum_to_that_faults_n():
    rep = evaluate(TEST, baseline_predictor)
    for fault, stats in rep.per_fault.items():
        assert sum(rep.confusion[fault].values()) == stats["n"]
    assert sum(s["n"] for s in rep.per_fault.values()) == rep.n
