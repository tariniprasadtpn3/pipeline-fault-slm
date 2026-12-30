import json
from datetime import datetime, timezone

import pytest

from src.agent import AgentLoop, ToyTable
from src.inference import ActionModel, MockModel

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
DEDUPE = {"action": "deduplicate", "params": {"key": "event_id", "table": "orders", "keep": "latest"}}
QUAR = {"action": "quarantine_records", "params": {"column": "amount", "condition": "is_null", "table": "orders"}}


def _table():
    rows = ({"event_id": 1, "amount": 5}, {"event_id": 1, "amount": 5}, {"event_id": 2, "amount": None})
    return ToyTable("orders", rows=rows)


def _loop(replies, **kw):
    model = ActionModel(MockModel([json.dumps(r) if isinstance(r, dict) else r for r in replies]), max_retries=0)
    return AgentLoop(model, clock=lambda: NOW, **kw)


def test_single_step_applies_and_audits(tmp_path):
    path = tmp_path / "audit.jsonl"
    res = _loop([DEDUPE], audit_path=str(path)).run(_table(), "dups")
    assert res.stopped == "done" and len(res.table.rows) == 2
    assert res.audit[0]["status"] == "applied" and res.audit[0]["report"]["changed"] == 1
    assert json.loads(path.read_text().splitlines()[0]) == res.audit[0]
    assert res.audit[0]["ts"] == "2026-01-01T00:00:00Z"


def test_dry_run_leaves_table_untouched():
    t = _table()
    res = _loop([DEDUPE], dry_run=True).run(t, "dups")
    assert res.table is t and res.audit[0]["status"] == "dry_run"
    assert res.audit[0]["report"]["changed"] == 1


@pytest.mark.parametrize("dry_run", [False, True])
def test_audit_counts_rows_quarantined_by_normalize(dry_run, tmp_path):
    rows = ({"created_at": "13/45/2026"}, {"created_at": "0000-00-00"}, {"created_at": "2026-01-01T00:00:00Z"})
    t = ToyTable("orders", rows=rows)
    action = {"action": "normalize_timestamps",
              "params": {"column": "created_at", "table": "orders", "timezone": "UTC"}}
    path = tmp_path / "audit.jsonl"
    res = _loop([action], dry_run=dry_run, audit_path=str(path)).run(t, "bad timestamps")
    report = json.loads(path.read_text())["report"]
    assert report["changed"] == 0 and report["quarantined"] == 2
    assert len(res.table.quarantine) == (0 if dry_run else 2)


def test_allow_list_blocks_action():
    res = _loop([DEDUPE], allowed_actions=["quarantine_records"]).run(_table(), "dups")
    assert res.stopped == "blocked" and len(res.table.rows) == 3
    assert res.audit[0]["status"] == "blocked"


def test_invalid_output_stops_without_touching_table():
    res = _loop(['{"action": "drop_table", "params": {}}']).run(_table(), "x")
    assert res.stopped == "invalid_output" and len(res.table.rows) == 3
    assert res.audit[0]["errors"]


def test_tool_error_is_logged_not_raised():
    wrong = {"action": "deduplicate", "params": {"key": "event_id", "table": "other", "keep": "latest"}}
    res = _loop([wrong]).run(_table(), "x")
    assert res.stopped == "tool_error" and "targets" in res.audit[0]["error"]


def test_made_up_column_is_logged_and_quarantines_nothing():
    typo = {"action": "quarantine_records", "params": {**QUAR["params"], "column": "amout"}}
    t = _table()
    res = _loop([typo]).run(t, "nulls")
    assert res.stopped == "tool_error" and "column not found" in res.audit[0]["error"]
    assert res.table is t


def test_multi_step_until_healthy_then_done():
    logs = iter(["nulls", None])
    res = _loop([DEDUPE, QUAR]).run(_table(), "dups", next_log=lambda t: next(logs))
    assert res.stopped == "done" and res.steps == 2
    assert [r["event_id"] for r in res.table.rows] == [1] and len(res.table.quarantine) == 1


def test_max_steps_caps_model_calls():
    res = _loop([DEDUPE, QUAR, DEDUPE], max_steps=2).run(_table(), "a", next_log=lambda t: "again")
    assert res.stopped == "max_steps" and res.steps == 2


def test_repeat_guard_stops_identical_consecutive_action():
    res = _loop([DEDUPE, DEDUPE], max_steps=5).run(_table(), "a", next_log=lambda t: "still broken")
    assert res.stopped == "repeat" and res.audit[-1]["status"] == "repeat"
    assert sum(e["status"] == "applied" for e in res.audit) == 1


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        _loop([], allowed_actions=["drop_table"])
    with pytest.raises(ValueError):
        _loop([], max_steps=0)


class FailingModel:
    """Answers from a script, then raises like a model backend that dies."""

    def __init__(self, *replies, error=RuntimeError("backend unavailable")):
        self.inner = ActionModel(MockModel(list(replies)), max_retries=0) if replies else None
        self.left, self.error = len(replies), error

    def predict(self, log):
        if not self.left:
            raise self.error
        self.left -= 1
        return self.inner.predict(log)


def test_model_exception_is_logged_and_stops_the_run(tmp_path):
    path = tmp_path / "audit.jsonl"
    table = ToyTable("orders", rows=({"order_id": 1},))
    result = AgentLoop(FailingModel(), audit_path=str(path)).run(table, "log")
    assert result.stopped == "model_error"
    assert result.table is table
    entry = result.audit[0]
    assert entry["status"] == "model_error"
    assert entry["error"] == "RuntimeError: backend unavailable"
    assert json.loads(path.read_text()) == entry


def test_model_exception_keeps_earlier_applied_steps():
    dedup = '{"action": "deduplicate", "params": {"table": "orders", "key": "order_id", "keep": "latest"}}'
    table = ToyTable("orders", rows=({"order_id": 1}, {"order_id": 1}))
    result = AgentLoop(FailingModel(dedup)).run(table, "log", next_log=lambda t: "next log")
    assert result.stopped == "model_error"
    assert [e["status"] for e in result.audit] == ["applied", "model_error"]
    assert result.table.rows == ({"order_id": 1},)


def test_keyboard_interrupt_is_not_swallowed():
    loop = AgentLoop(FailingModel(error=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        loop.run(ToyTable("orders"), "log")


def test_repeat_guard_allows_same_action_when_not_consecutive():
    logs = iter(["b", "c", None])
    res = _loop([DEDUPE, QUAR, DEDUPE], max_steps=5).run(_table(), "a", next_log=lambda t: next(logs))
    assert res.stopped == "done" and [e["status"] for e in res.audit] == ["applied"] * 3


def test_dry_run_with_next_log_stops_after_one_step():
    calls = []
    res = _loop([DEDUPE, QUAR], dry_run=True).run(_table(), "a", next_log=lambda t: calls.append(t) or "more")
    assert res.stopped == "done" and res.steps == 1 and calls == []


def test_audit_file_appends_across_runs_and_steps_restart(tmp_path):
    path = tmp_path / "audit.jsonl"
    for _ in range(2):
        _loop([DEDUPE], audit_path=str(path)).run(_table(), "dups")
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(entries) == 2 and [e["step"] for e in entries] == [1, 1]


def test_empty_allow_list_blocks_every_action_and_audits_it(tmp_path):
    path = tmp_path / "audit.jsonl"
    t = _table()
    res = _loop([DEDUPE], allowed_actions=[], audit_path=str(path)).run(t, "dups")
    assert res.stopped == "blocked" and res.table is t and len(t.rows) == 3
    entry = json.loads(path.read_text().splitlines()[0])
    assert entry["status"] == "blocked" and entry["action"] == DEDUPE
    assert "deduplicate" in entry["reason"]


def test_allow_list_accepts_any_iterable_and_ignores_duplicates():
    res = _loop([DEDUPE], allowed_actions=iter(["deduplicate", "deduplicate"])).run(_table(), "dups")
    assert res.stopped == "done" and len(res.table.rows) == 2


def test_blocked_and_invalid_steps_reach_the_audit_file_with_dry_run_flag(tmp_path):
    path = tmp_path / "audit.jsonl"
    _loop(['not json'], dry_run=True, audit_path=str(path)).run(_table(), "x")
    _loop([DEDUPE], dry_run=True, allowed_actions=["replay_window"], audit_path=str(path)).run(_table(), "x")
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["status"] for e in entries] == ["invalid_output", "blocked"]
    assert all(e["dry_run"] is True and e["ts"] == "2026-01-01T00:00:00Z" for e in entries)


def test_next_log_sees_the_table_after_each_applied_step():
    seen = []

    def next_log(t):
        seen.append(len(t.rows))
        return "nulls" if len(seen) == 1 else None

    res = _loop([DEDUPE, QUAR]).run(_table(), "dups", next_log=next_log)
    assert seen == [2, 1] and res.stopped == "done"


def test_audit_steps_are_numbered_in_order_and_use_known_statuses():
    from src.agent.loop import STATUSES

    res = _loop([DEDUPE, QUAR, DEDUPE], max_steps=3).run(_table(), "a", next_log=lambda t: "again")
    assert [e["step"] for e in res.audit] == [1, 2, 3]
    assert all(e["status"] in STATUSES for e in res.audit)


def test_model_error_stop_does_not_call_next_log():
    class Boom:
        def predict(self, log):
            raise RuntimeError("out of memory")

    calls = []
    res = AgentLoop(Boom(), clock=lambda: NOW).run(_table(), "a", next_log=lambda t: calls.append(1) or "x")
    assert res.stopped == "model_error" and calls == []
