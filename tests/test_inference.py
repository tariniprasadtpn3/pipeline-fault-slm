import json
import re

from src.baseline import diagnose
from src.dataset import build_dataset
from src.eval import evaluate
from src.inference import ActionModel, MockModel, action_json_schema, extract_json_object
from src.inference.wrapper import PREFILL

TEST = build_dataset(n=60, seed=3)["test"]
GOOD = {"action": "deduplicate", "params": {"key": "event_id", "table": "orders", "keep": "latest"}}


def _log(rec):
    return rec["prompt"].split("Failure log:\n", 1)[-1].rsplit("\n\nReturn the remediation", 1)[0]


def test_extract_json_object_ignores_prose_and_braces_in_strings():
    assert extract_json_object('sure: {"a": "}"} done') == '{"a": "}"}'
    assert extract_json_object("no json") is None
    assert extract_json_object('{"a": {"b": 1}} {"c": 2}') == '{"a": {"b": 1}}'


def test_valid_reply_with_prefill_continuation():
    full = json.dumps(GOOD)
    m = MockModel([full[len('{"action": "'):]])  # model continues after the prefill
    res = ActionModel(m).predict("whatever")
    assert res.ok and res.action == GOOD and res.attempts == 1
    assert m.calls[0][1] == '{"action": "'


def test_full_object_reply_and_fence_and_prose():
    res = ActionModel(MockModel(["Here you go:\n```json\n" + json.dumps(GOOD) + "\n```"])).predict("x")
    assert res.ok and res.action == GOOD


def test_retry_feeds_back_errors_then_succeeds():
    bad = json.dumps({"action": "drop_table", "params": {}})
    m = MockModel([bad, json.dumps(GOOD)])
    res = ActionModel(m, max_retries=2).predict("x")
    assert res.ok and res.attempts == 2
    retry_msgs = m.calls[1][0]
    assert retry_msgs[-1]["role"] == "user" and "unknown action" in retry_msgs[-1]["content"]


def test_exhausted_retries_never_ok():
    m = MockModel(["I would restart it"])
    res = ActionModel(m, max_retries=1).predict("x")
    assert not res.ok and res.action is None and res.attempts == 2 and res.errors


def test_zero_retries_single_call():
    m = MockModel(["nonsense"])
    ActionModel(m, max_retries=0).predict("x")
    assert len(m.calls) == 1


def test_harness_integration_with_oracle_mock():
    by_log = {_log(r): r["completion"] for r in TEST}

    def gen(messages, prefill):
        log = messages[1]["content"].split("Failure log:\n", 1)[-1].rsplit("\n\nReturn the remediation", 1)[0]
        return by_log[log]

    rep = evaluate(TEST, ActionModel(gen).as_predictor())
    assert rep.exact_match == 1.0


def test_schema_covers_every_action_with_required_params():
    from src.agent import ACTION_PARAMS

    schema = action_json_schema()
    names = {b["properties"]["action"]["const"] for b in schema["oneOf"]}
    assert names == set(ACTION_PARAMS)
    for b in schema["oneOf"]:
        spec = ACTION_PARAMS[b["properties"]["action"]["const"]]
        assert set(b["properties"]["params"]["required"]) == set(spec)
        assert b["properties"]["params"]["additionalProperties"] is False


def _allows(rule, value):
    """Just the JSON Schema keywords that the exported value rules use."""
    if "const" in rule:
        return value == rule["const"]
    if "enum" in rule:
        return value in rule["enum"]
    if rule["type"] == "integer":
        return type(value) is int and rule["minimum"] <= value <= rule["maximum"]
    return isinstance(value, str) and re.search(rule["pattern"], value) is not None


def test_schema_value_rules_agree_with_the_validator():
    from src.agent import ACTION_PARAMS

    values = [
        "orders", "_id2", "2bad", "a b", "a;drop", "", "is_null", "is_not_null", "latest", "newest",
        "UTC", "IST", "2026-01-01T10:00", "2026-01-01 10:00", "2026-01-01T10:00:00",
        0, 1, 4096, 4097, True, "8", None,
    ]
    for branch in action_json_schema()["oneOf"]:
        name = branch["properties"]["action"]["const"]
        rules = branch["properties"]["params"]["properties"]
        assert set(rules) == set(ACTION_PARAMS[name])
        for param, rule in rules.items():
            for value in values:
                assert _allows(rule, value) == ACTION_PARAMS[name][param](value), (name, param, value)


def test_schema_accepts_every_generated_label():
    rules = {b["properties"]["action"]["const"]: b["properties"]["params"]["properties"]
             for b in action_json_schema()["oneOf"]}
    for rec in TEST:
        label = json.loads(rec["completion"])
        for param, value in label["params"].items():
            assert _allows(rules[label["action"]][param], value), (label["action"], param, value)


def test_editing_an_exported_schema_does_not_change_the_next_one():
    first = action_json_schema()
    first["oneOf"][0]["properties"]["params"]["properties"]["table"]["pattern"] = ".*"
    assert action_json_schema() != first


def test_baseline_actions_pass_through_model():
    rec = TEST[0]
    res = ActionModel(MockModel([json.dumps(diagnose(_log(rec)))])).predict(_log(rec))
    assert res.ok


def test_reply_with_a_repeated_key_is_retried():
    ambiguous = json.dumps(GOOD).replace('"keep": "latest"', '"keep": "earliest", "keep": "latest"')
    m = MockModel([ambiguous, json.dumps(GOOD)])
    res = ActionModel(m, max_retries=1).predict("x")
    assert res.ok and res.action == GOOD and res.attempts == 2
    assert "duplicate key 'keep'" in m.calls[1][0][-1]["content"]


def test_extract_json_object_edge_cases():
    # an unbalanced opening brace is skipped in favour of a later balanced object
    assert extract_json_object('oops { then {"a": 1}') == '{"a": 1}'
    # an escaped quote does not end the string, so the brace after it is still text
    assert extract_json_object(r'{"a": "x\"}"}') == r'{"a": "x\"}"}'
    # a truncated object (generation cut off) gives no result
    assert extract_json_object('{"action": "deduplicate", "params": {') is None
    assert extract_json_object("") is None


def test_retry_history_grows_by_one_exchange_per_failed_attempt():
    model = MockModel(["nonsense", "still nonsense", '{"action": "quarantine_records"}'])
    res = ActionModel(model, max_retries=2).predict("log line")
    assert res.attempts == 3 and not res.ok
    sizes = [len(messages) for messages, _ in model.calls]
    assert sizes == [2, 4, 6]
    # every call uses the same prefill and the earlier reply is shown back to the model
    assert {prefill for _, prefill in model.calls} == {'{"action": "'}
    assert model.calls[1][0][2] == {"role": "assistant", "content": res.raw_outputs[0]}


def test_as_predictor_passes_the_log_without_prompt_framing():
    model = MockModel(['{"action": "x"}'])
    predictor = ActionModel(model, max_retries=0).as_predictor()
    predictor(TEST[0]["prompt"])
    user_turn = model.calls[0][0][1]["content"]
    assert user_turn == TEST[0]["prompt"]


def test_constructor_rejects_negative_retries_and_empty_script():
    import pytest

    with pytest.raises(ValueError):
        ActionModel(MockModel(["x"]), max_retries=-1)
    with pytest.raises(ValueError):
        MockModel([])


def test_mock_model_repeats_its_last_reply_once_the_script_runs_out():
    model = MockModel(["first", "last"])
    outs = [model([], "p") for _ in range(4)]
    assert outs == ["first", "last", "last", "last"]
    assert len(model.calls) == 4


def test_as_predictor_returns_last_raw_output_when_every_attempt_is_invalid():
    model = MockModel(['bad one', 'bad two'])
    predictor = ActionModel(model, max_retries=1).as_predictor()
    out = predictor(TEST[0]["prompt"])
    assert len(model.calls) == 2
    assert out == PREFILL + "bad two"


def test_as_predictor_returns_json_for_a_valid_action():
    model = MockModel([json.dumps(GOOD)])
    out = ActionModel(model).as_predictor()(TEST[0]["prompt"])
    assert json.loads(out) == GOOD


def test_empty_and_whitespace_replies_are_invalid_and_never_ok():
    for reply in ("", "   \n"):
        model = MockModel([reply])
        res = ActionModel(model, max_retries=1).predict("log")
        assert not res.ok and res.action is None
        assert res.attempts == 2 and res.errors
        assert res.raw_outputs[-1] == PREFILL + reply


def test_a_reply_with_leading_whitespace_before_a_full_object_is_not_prefixed_twice():
    model = MockModel(["\n  " + json.dumps(GOOD)])
    res = ActionModel(model).predict("log")
    assert res.ok and res.action == GOOD and res.attempts == 1
    assert res.raw_outputs == ["\n  " + json.dumps(GOOD)]


def test_a_successful_retry_clears_the_errors_of_earlier_attempts():
    model = MockModel(["nonsense", json.dumps(GOOD)])
    res = ActionModel(model, max_retries=2).predict("log")
    assert res.ok and res.errors == [] and res.attempts == 2
    assert len(res.raw_outputs) == 2
