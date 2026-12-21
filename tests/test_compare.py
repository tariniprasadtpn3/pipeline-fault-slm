import json

import pytest

from src.dataset import build_dataset
from src.dataset.reworded import build_reworded_test
from src.eval import baseline_predictor, compare, format_comparison, predictions_predictor
from src.eval.compare import load_predictions, main, write_predictions

TEST = build_dataset(n=120, seed=5)["test"]


def test_compare_ranks_systems_on_same_records():
    reps = compare(TEST, {"baseline": baseline_predictor, "chatty": lambda p: "restart it"})
    assert list(reps) == ["baseline", "chatty"]
    assert reps["baseline"].exact_match == 1.0
    assert reps["chatty"].valid_json_rate == 0.0
    assert reps["baseline"].n == reps["chatty"].n == len(TEST)


def test_predictions_replay_and_missing_ids_are_invalid():
    preds = {r["id"]: r["completion"] for r in TEST[1:]}
    rep = compare(TEST, {"m": predictions_predictor(TEST, preds)})["m"]
    assert rep.valid == len(TEST) - 1 and rep.n == len(TEST)


def test_format_comparison_markdown():
    reps = compare(TEST, {"a": baseline_predictor, "b": lambda p: ""})
    text = format_comparison(reps)
    assert "| a | " in text and "| b | " in text
    assert "100.0%" in text and "0.0%" in text
    assert "| fault type | a | b |" in text
    assert all(r["fault_type"] in text for r in TEST)


def test_cli_writes_report(tmp_path, capsys):
    data = tmp_path / "test.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in TEST), encoding="utf-8")
    pred = tmp_path / "p.jsonl"
    pred.write_text("\n".join(json.dumps({"id": r["id"], "output": r["completion"]}) for r in TEST))
    out = tmp_path / "results.md"
    main(["--data", str(data), "--pred", f"slm={pred}", "--out", str(out)])
    body = out.read_text()
    assert "| slm | " in body and "rule-baseline" in body
    assert "rule-baseline" in capsys.readouterr().out


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _oracle_rows(records):
    return [{"id": r["id"], "output": r["completion"]} for r in records]


@pytest.mark.parametrize("rows", [_oracle_rows(TEST), []], ids=["other-split", "empty"])
def test_cli_refuses_unmatched_predictions_and_writes_no_report(tmp_path, capsys, rows):
    reworded = build_reworded_test(n=120, seed=5)  # same faults as TEST, ids end in -R
    data = _write_jsonl(tmp_path / "reworded.jsonl", reworded)
    pred = _write_jsonl(tmp_path / "preds_slm.jsonl", rows)
    out = tmp_path / "comparison.md"
    with pytest.raises(SystemExit) as exc:
        main(["--data", str(data), "--pred", f"slm={pred}", "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()
    err = capsys.readouterr().err
    assert "slm" in err and str(pred) in err and "another split" in err


@pytest.mark.parametrize("dropped", [0, 2])
def test_cli_warns_only_when_predictions_are_missing(tmp_path, capsys, dropped):
    data = _write_jsonl(tmp_path / "test.jsonl", TEST)
    pred = _write_jsonl(tmp_path / "p.jsonl", _oracle_rows(TEST[dropped:]))
    main(["--data", str(data), "--pred", f"slm={pred}"])
    captured = capsys.readouterr()
    assert "| slm | " in captured.out and "warning" not in captured.out
    if dropped:
        assert f"{dropped} of {len(TEST)} records have no prediction" in captured.err
    else:
        assert captured.err == ""


@pytest.mark.parametrize("names", [["slm", "slm"], ["rule-baseline"]], ids=["repeated", "built-in"])
def test_cli_refuses_a_system_name_already_in_the_report(tmp_path, capsys, names):
    data = _write_jsonl(tmp_path / "test.jsonl", TEST)
    pred = _write_jsonl(tmp_path / "p.jsonl", _oracle_rows(TEST))
    out = tmp_path / "comparison.md"
    args = ["--data", str(data), "--out", str(out)]
    for name in names:
        args += ["--pred", f"{name}={pred}"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2 and not out.exists()
    assert f"'{names[-1]}' is already in the report" in capsys.readouterr().err


def test_cli_refuses_predictions_with_a_repeated_id(tmp_path, capsys):
    data = _write_jsonl(tmp_path / "test.jsonl", TEST)
    # two runs appended to one file: the later, wrong output would silently win
    rows = _oracle_rows(TEST) + [{"id": TEST[0]["id"], "output": "restart it"}]
    pred = _write_jsonl(tmp_path / "p.jsonl", rows)
    out = tmp_path / "comparison.md"
    with pytest.raises(SystemExit) as exc:
        main(["--data", str(data), "--pred", f"slm={pred}", "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()
    err = capsys.readouterr().err
    assert str(pred) in err and f"'{TEST[0]['id']}' appears more than once" in err


@pytest.mark.parametrize(
    "bad",
    [
        {"id": TEST[1]["id"], "output": json.loads(TEST[1]["completion"])},  # parsed, not raw text
        {"id": TEST[1]["id"], "output": None},
        {"id": TEST[1]["id"]},
        {"output": TEST[1]["completion"]},
        ["not", "an", "object"],
    ],
    ids=["object-output", "null-output", "no-output", "no-id", "not-an-object"],
)
def test_cli_refuses_a_malformed_prediction_line(tmp_path, capsys, bad):
    data = _write_jsonl(tmp_path / "test.jsonl", TEST)
    pred = _write_jsonl(tmp_path / "p.jsonl", [_oracle_rows(TEST)[0], bad])
    out = tmp_path / "comparison.md"
    with pytest.raises(SystemExit) as exc:
        main(["--data", str(data), "--pred", f"slm={pred}", "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()
    err = capsys.readouterr().err
    assert str(pred) in err and 'prediction 2 needs an "id" and a string "output"' in err


def test_write_then_load_predictions_round_trips_raw_text(tmp_path):
    path = tmp_path / "preds.jsonl"
    write_predictions(TEST, lambda p: "naïve ✓ \"quoted\"\nline2", path)
    preds = load_predictions(path)
    assert set(preds) == {r["id"] for r in TEST}
    assert set(preds.values()) == {"naïve ✓ \"quoted\"\nline2"}


def test_load_predictions_stringifies_numeric_ids_and_keeps_empty_output(tmp_path):
    path = tmp_path / "preds.jsonl"
    path.write_text('{"id": 7, "output": ""}\n{"id": "8", "output": "x"}\n', encoding="utf-8")
    assert load_predictions(path) == {"7": "", "8": "x"}


def test_replayed_write_predictions_scores_like_the_original(tmp_path):
    path = tmp_path / "preds.jsonl"
    write_predictions(TEST, baseline_predictor, path)
    replay = predictions_predictor(TEST, load_predictions(path))
    reps = compare(TEST, {"orig": baseline_predictor, "replay": replay})
    assert reps["orig"].exact_match == reps["replay"].exact_match == 1.0


def _twins():
    """Two records that differ only by id, as a hand-made split might hold."""
    return [dict(TEST[0], id="A"), dict(TEST[0], id="B")]


@pytest.mark.parametrize("second", [{"B": "junk"}, {}], ids=["differs", "missing"])
def test_predictions_refuse_conflicting_outputs_for_a_shared_prompt(second):
    records = _twins()
    with pytest.raises(ValueError, match="'A' and 'B' have the same prompt"):
        predictions_predictor(records, {"A": records[0]["completion"], **second})


def test_predictions_allow_a_shared_prompt_with_the_same_output():
    records = _twins()
    preds = {r["id"]: r["completion"] for r in records}
    rep = compare(records, {"m": predictions_predictor(records, preds)})["m"]
    assert rep.n == rep.exact == 2


def test_cli_refuses_conflicting_outputs_for_a_shared_prompt(tmp_path, capsys):
    records = _twins()
    data = _write_jsonl(tmp_path / "test.jsonl", records)
    pred = _write_jsonl(tmp_path / "p.jsonl", [_oracle_rows(records)[0], {"id": "B", "output": "junk"}])
    out = tmp_path / "comparison.md"
    with pytest.raises(SystemExit) as exc:
        main(["--data", str(data), "--pred", f"slm={pred}", "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()
    err = capsys.readouterr().err
    assert str(pred) in err and "have the same prompt" in err


def test_cli_and_write_predictions_create_missing_folders(tmp_path):
    data = tmp_path / "test.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in TEST), encoding="utf-8")
    pred = tmp_path / "preds" / "run1" / "slm.jsonl"
    write_predictions(TEST, baseline_predictor, pred)
    assert len(load_predictions(pred)) == len(TEST)
    out = tmp_path / "reports" / "run1" / "comparison.md"
    main(["--data", str(data), "--pred", f"slm={pred}", "--out", str(out)])
    assert "| slm | " in out.read_text(encoding="utf-8")
