import zlib

import pytest

from src.agent import ToolError, ToyTable, apply_action
from src.agent import tools as T


def act(name, **params):
    return {"action": name, "params": params}


def test_add_column_mapping_renames_and_does_not_mutate():
    t = ToyTable("orders", rows=({"id": 1, "cust": "a"},))
    out, rep = apply_action(t, act("add_column_mapping", source="cust", target="customer_id", table="orders"))
    assert out.rows == ({"id": 1, "customer_id": "a"},)
    assert rep.changed == 1 and t.rows == ({"id": 1, "cust": "a"},)


def test_add_column_mapping_refuses_clobber_and_missing_source():
    t = ToyTable("orders", rows=({"cust": 1, "customer_id": 2},))
    with pytest.raises(ToolError):
        T.add_column_mapping(t, "cust", "customer_id")
    with pytest.raises(ToolError):
        T.add_column_mapping(t, "nope", "x")


def test_quarantine_moves_null_rows():
    t = ToyTable("orders", rows=({"id": 1, "amount": None}, {"id": 2, "amount": 5}))
    out, rep = apply_action(t, act("quarantine_records", column="amount", condition="is_null", table="orders"))
    assert [r["id"] for r in out.rows] == [2] and [r["id"] for r in out.quarantine] == [1]
    assert rep.changed == 1


def test_deduplicate_latest_and_earliest():
    rows = ({"k": 1, "v": "old"}, {"k": 2, "v": "x"}, {"k": 1, "v": "new"})
    t = ToyTable("events", rows=rows)
    latest, rep = T.deduplicate(t, "k", "latest")
    assert [r["v"] for r in latest.rows] == ["x", "new"] and rep.changed == 1
    earliest, _ = T.deduplicate(t, "k", "earliest")
    assert [r["v"] for r in earliest.rows] == ["old", "x"]


def test_replay_window_is_idempotent_and_bounded():
    src = tuple({"id": i, "event_ts": f"2026-03-01T10:{i:02d}:00"} for i in range(10))
    t = ToyTable("events", rows=(src[0],), source=src)
    out, rep = T.replay_window(t, "2026-03-01T10:00", "2026-03-01T10:05")
    assert [r["id"] for r in out.rows] == [0, 1, 2, 3, 4] and rep.changed == 4
    again, rep2 = T.replay_window(out, "2026-03-01T10:00", "2026-03-01T10:05")
    assert rep2.changed == 0 and again.rows == out.rows


def test_normalize_timestamps_mixed_formats_and_quarantine():
    rows = (
        {"id": 1, "ts": "2026-03-01T10:00:00+02:00"},
        {"id": 2, "ts": 1772359200},
        {"id": 3, "ts": "03/01/2026 10:00"},
        {"id": 4, "ts": "garbage"},
        {"id": 5, "ts": "2026-03-01T08:00:00Z"},
    )
    out, rep = T.normalize_timestamps(ToyTable("orders", rows=rows), "ts", "UTC")
    got = {r["id"]: r["ts"] for r in out.rows}
    assert got[1] == "2026-03-01T08:00:00Z" and got[3] == "2026-03-01T10:00:00Z"
    assert got[5] == "2026-03-01T08:00:00Z" and 4 not in got
    assert [r["id"] for r in out.quarantine] == [4] and rep.extra["quarantined"] == 1


def test_repartition_is_deterministic_and_spreads():
    rows = tuple({"user": f"u{i}"} for i in range(200))
    t = ToyTable("events", rows=rows)
    a, rep = T.repartition(t, "user", 4)
    b, _ = T.repartition(t, "user", 4)
    assert a.rows == b.rows and a.partitions == 4
    assert sum(rep.extra["sizes"]) == 200 and min(rep.extra["sizes"]) > 20
    assert "_partition" not in a.columns


def test_apply_action_rejects_invalid_and_wrong_table():
    t = ToyTable("orders", rows=({"a": 1},))
    with pytest.raises(ToolError, match="invalid action"):
        apply_action(t, {"action": "drop_table", "params": {}})
    with pytest.raises(ToolError, match="targets"):
        apply_action(t, act("repartition", key="a", table="payments", partitions=2))


@pytest.mark.parametrize(
    "a, b",
    [
        (1, 1.0),
        (1, True),
        (0, -0.0),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ([{"a": 1.0, "b": [2]}], [{"b": [2.0], "a": 1}]),
    ],
    ids=["int-float", "int-bool", "negative-zero", "field-order", "nested"],
)
def test_repartition_keeps_equal_keys_in_one_partition(a, b):
    t = ToyTable("events", rows=({"user": a}, {"user": b}))
    out, rep = T.repartition(t, "user", 4096)
    assert out.rows[0]["_partition"] == out.rows[1]["_partition"]
    assert sorted(rep.extra["sizes"])[-1] == 2
    assert out.rows[0]["user"] is a and out.rows[1]["user"] is b  # values are not rewritten


@pytest.mark.parametrize("value", ["u1", 7, 2.5, None])
def test_repartition_hashes_the_text_of_a_plain_key(value):
    out, _ = T.repartition(ToyTable("events", rows=({"user": value},)), "user", 4096)
    assert out.rows[0]["_partition"] == zlib.crc32(str(value).encode()) % 4096


@pytest.mark.parametrize("n", [0, 10**12])
def test_repartition_refuses_out_of_range_counts_when_called_directly(n):
    with pytest.raises(ToolError, match="between 1 and"):
        T.repartition(ToyTable("events", rows=({"user": "u1"},)), "user", n)


WINDOW = ("2026-03-01T10:00", "2026-03-01T11:00")


def event(ts="2026-03-01T10:15:00", **cols):
    return {"id": 1, "event_ts": ts, **cols}


@pytest.mark.parametrize(
    "step",
    [
        lambda t: T.repartition(t, "id", 4),
        lambda t: T.normalize_timestamps(t, "event_ts", "UTC"),
        lambda t: T.quarantine_records(t, "amount", "is_null"),
    ],
    ids=["repartition", "normalize_timestamps", "quarantine_records"],
)
def test_replay_does_not_re_add_rows_after_another_tool(step):
    row = event(amount=None)
    after, _ = step(ToyTable("events", rows=(row,), source=(row,)))
    out, rep = T.replay_window(after, *WINDOW)
    assert rep.changed == 0 and out.rows == after.rows and out.quarantine == after.quarantine


def test_replay_adds_a_repeated_source_row_once():
    out, rep = T.replay_window(ToyTable("events", source=(event(), event())), *WINDOW)
    assert rep.changed == 1 and out.rows == (event(),)


def test_replay_keeps_rows_that_differ_only_in_fractional_seconds():
    first, second = event("2026-03-01T10:15:00.100000"), event("2026-03-01T10:15:00.900000")
    t = ToyTable("events", rows=(first,), source=(first, second))
    out, rep = T.replay_window(t, *WINDOW)
    assert rep.changed == 1 and out.rows == (first, second)


@pytest.mark.parametrize(
    "ts, added",
    [
        ("2026-03-01 10:00:00", 1),  # space separator at the inclusive start
        ("2026-03-01T11:00:00", 0),  # exclusive end
        ("2026-03-01T15:45:00+05:30", 1),  # 10:15 UTC
        ("2026-03-01T10:15:00+05:30", 0),  # 04:45 UTC
        ("03/01/2026 10:15", 1),
        ("garbage", 0),
        (None, 0),
    ],
)
def test_replay_window_is_compared_in_utc(ts, added):
    _, rep = T.replay_window(ToyTable("events", source=(event(ts),)), *WINDOW)
    assert rep.changed == added


def test_normalize_quarantines_a_timestamp_that_overflows_in_utc():
    t = ToyTable("events", rows=(event("0001-01-01T00:00:00+05:30"),))
    out, rep = T.normalize_timestamps(t, "event_ts", "UTC")
    assert out.rows == () and rep.extra["quarantined"] == 1


def test_normalize_zero_pads_early_years():
    t = ToyTable("events", rows=(event("0999-01-01 00:00:00"),))
    out, _ = T.normalize_timestamps(t, "event_ts", "UTC")
    assert out.rows[0]["event_ts"] == "0999-01-01T00:00:00Z"


COLUMN_ACTIONS = [
    ("quarantine_records", "column", {"condition": "is_null"}),
    ("deduplicate", "key", {"keep": "latest"}),
    ("normalize_timestamps", "column", {"timezone": "UTC"}),
    ("repartition", "key", {"partitions": 4}),
]
COLUMN_IDS = [name for name, _, _ in COLUMN_ACTIONS]


@pytest.mark.parametrize("name, param, rest", COLUMN_ACTIONS, ids=COLUMN_IDS)
def test_tools_refuse_a_column_the_table_does_not_have(name, param, rest):
    t = ToyTable("orders", rows=({"id": 1, "amount": 5}, {"id": 2, "amount": 7}))
    with pytest.raises(ToolError, match="column not found: amout"):
        apply_action(t, act(name, table="orders", **{param: "amout"}, **rest))


@pytest.mark.parametrize("name, param, rest", COLUMN_ACTIONS, ids=COLUMN_IDS)
def test_column_tools_are_a_no_op_on_an_empty_table(name, param, rest):
    out, rep = apply_action(ToyTable("orders"), act(name, table="orders", **{param: "amount"}, **rest))
    assert out.rows == () and out.quarantine == () and rep.changed == 0


def test_internal_partition_column_is_not_a_valid_key():
    t, _ = T.repartition(ToyTable("orders", rows=({"id": 1},)), "id", 4)
    with pytest.raises(ToolError, match="column not found"):
        T.deduplicate(t, "_partition", "latest")


def test_quarantine_treats_a_row_missing_the_column_as_null():
    t = ToyTable("orders", rows=({"id": 1}, {"id": 2, "amount": 5}))
    out, rep = T.quarantine_records(t, "amount", "is_null")
    assert [r["id"] for r in out.rows] == [2] and rep.changed == 1


def test_replay_window_matches_nested_values_by_content():
    def row(i, tags, meta):
        return {"id": i, "event_ts": "2026-03-01T10:00:00", "tags": tags, "meta": meta}

    held = row(1, ["a", "b"], {"x": 1, "y": [2]})
    same = row(1, ["a", "b"], {"y": [2], "x": 1})  # object key order does not matter
    reordered = row(1, ["b", "a"], {"x": 1, "y": [2]})  # list order does
    t = ToyTable("events", rows=(held,), source=(same, reordered, dict(reordered)))
    out, rep = T.replay_window(t, "2026-03-01T10:00", "2026-03-01T10:01")
    assert out.rows == (held, reordered) and rep.changed == 1
    again, rep2 = T.replay_window(out, "2026-03-01T10:00", "2026-03-01T10:01")
    assert rep2.changed == 0 and again.rows == out.rows


@pytest.mark.parametrize(
    "first, other",
    [
        (["a", 1], ["a", 2]),
        ({"a": [1]}, {"a": [2]}),
        ([], {}),
        ([["a", 1]], {"a": 1}),
    ],
)
def test_deduplicate_on_nested_key_values(first, other):
    rows = ({"k": first, "v": 1}, {"k": other, "v": 2}, {"k": first, "v": 3})
    out, rep = apply_action(ToyTable("events", rows=rows), act("deduplicate", key="k", keep="latest", table="events"))
    assert [r["v"] for r in out.rows] == [2, 3] and rep.changed == 1
    assert out.rows[0]["k"] == other  # kept rows hold the original values


@pytest.mark.parametrize("source,target", [("amount", "_partition"), ("_partition", "region")])
@pytest.mark.parametrize("repartitioned", [False, True])
def test_add_column_mapping_refuses_the_internal_partition_column(source, target, repartitioned):
    t = ToyTable("orders", rows=({"id": 1, "amount": 50},))
    if repartitioned:
        t, _ = T.repartition(t, "id", 4)
    with pytest.raises(ToolError, match="reserved"):
        apply_action(t, act("add_column_mapping", source=source, target=target, table="orders"))


def test_deduplicate_keeps_every_row_with_a_null_or_missing_key():
    rows = ({"k": None, "v": 1}, {"v": 2}, {"k": None, "v": 3}, {"k": 5, "v": 4}, {"k": 5, "v": 5})
    t = ToyTable("events", rows=rows)
    for keep, last in (("latest", 5), ("earliest", 4)):
        out, rep = T.deduplicate(t, "k", keep)
        assert [r["v"] for r in out.rows if r.get("k") is None] == [1, 2, 3]
        assert [r["v"] for r in out.rows if r.get("k") == 5] == [last]
        assert rep.changed == 1


def test_deduplicate_refuses_an_unsupported_keep_value():
    t = ToyTable("events", rows=({"k": 1},))
    with pytest.raises(ToolError):
        T.deduplicate(t, "k", "first")


@pytest.mark.parametrize("keep", ["latest", "earliest"])
def test_deduplicate_keeps_surviving_rows_in_their_original_order(keep):
    rows = tuple({"k": k, "n": n} for n, k in enumerate(["a", "b", "a", "c", "b"]))
    t = ToyTable("orders", rows=rows)
    out, rep = T.deduplicate(t, "k", keep)
    assert [r["n"] for r in out.rows] == sorted(r["n"] for r in out.rows)
    assert len(out.rows) == 3 and rep.changed == 2
    assert t.rows == rows  # input table untouched


def test_deduplicate_is_idempotent():
    t = ToyTable("orders", rows=({"k": 1}, {"k": 1}, {"k": 2}))
    once, _ = T.deduplicate(t, "k", "latest")
    twice, rep = T.deduplicate(once, "k", "latest")
    assert twice.rows == once.rows and rep.changed == 0


def test_quarantine_is_idempotent_and_keeps_earlier_quarantined_rows():
    old = {"id": 0, "v": None}
    t = ToyTable("orders", rows=({"id": 1, "v": None}, {"id": 2, "v": 5}), quarantine=(old,))
    once, rep1 = T.quarantine_records(t, "v", "is_null")
    twice, rep2 = T.quarantine_records(once, "v", "is_null")
    assert rep1.changed == 1 and rep2.changed == 0
    assert once.quarantine == (old, {"id": 1, "v": None})
    assert twice == once
    assert t.rows == ({"id": 1, "v": None}, {"id": 2, "v": 5})


def test_normalize_converts_offsets_to_utc_and_is_idempotent():
    t = ToyTable("events", rows=(
        {"id": 1, "event_ts": "2026-03-01T10:00:00+05:30"},
        {"id": 2, "event_ts": "2026-03-01T04:30:00Z"},
        {"id": 3, "event_ts": 0},
    ))
    once, rep = T.normalize_timestamps(t, "event_ts", "UTC")
    assert [r["event_ts"] for r in once.rows] == [
        "2026-03-01T04:30:00Z", "2026-03-01T04:30:00Z", "1970-01-01T00:00:00Z"]
    assert rep.changed == 2 and not once.quarantine
    twice, rep2 = T.normalize_timestamps(once, "event_ts", "UTC")
    assert twice.rows == once.rows and rep2.changed == 0


def test_normalize_keeps_rows_without_the_column_and_rejects_bool():
    t = ToyTable("events", rows=(
        {"id": 1, "event_ts": "2026-03-01T00:00:00Z"},
        {"id": 2},
        {"id": 3, "event_ts": True},
    ))
    out, rep = T.normalize_timestamps(t, "event_ts", "UTC")
    assert [r["id"] for r in out.rows] == [1, 2]
    assert [r["id"] for r in out.quarantine] == [3]
    assert rep.extra["quarantined"] == 1


def test_repartition_sizes_sum_to_rows_and_match_assigned_partitions():
    rows = tuple({"id": i, "k": f"key{i}"} for i in range(40))
    out, rep = T.repartition(ToyTable("orders", rows=rows), "k", 5)
    sizes = rep.extra["sizes"]
    assert len(sizes) == 5 and sum(sizes) == 40 and rep.changed == 40
    assert [sum(1 for r in out.rows if r["_partition"] == p) for p in range(5)] == sizes
    assert out.partitions == 5


def test_repartition_again_overwrites_the_partition_and_keeps_other_fields():
    t = ToyTable("orders", rows=tuple({"id": i, "k": i} for i in range(20)))
    once, _ = T.repartition(t, "k", 8)
    twice, _ = T.repartition(once, "k", 3)
    assert all(0 <= r["_partition"] < 3 for r in twice.rows)
    assert [(r["id"], r["k"]) for r in twice.rows] == [(r["id"], r["k"]) for r in t.rows]
    assert twice.partitions == 3 and "_partition" not in twice.columns


def test_repartition_keeps_quarantine_and_source_untouched():
    q, s = ({"id": 9, "k": None},), ({"id": 7, "k": 7},)
    t = ToyTable("orders", rows=({"id": 1, "k": 1},), source=s, quarantine=q)
    out, _ = T.repartition(t, "k", 4)
    assert out.quarantine == q and out.source == s


def test_repartition_into_one_partition_puts_every_row_in_zero():
    t = ToyTable("orders", rows=tuple({"k": i} for i in range(6)))
    out, rep = T.repartition(t, "k", 1)
    assert {r["_partition"] for r in out.rows} == {0} and rep.extra["sizes"] == [6]


def test_add_column_mapping_counts_only_rows_with_the_source_and_leaves_the_rest_alone():
    t = ToyTable(
        "orders",
        rows=({"id": 1, "cust": "a"}, {"id": 2}, {"id": 3, "cust": None}),
        source=({"id": 9, "cust": "z"},),
        quarantine=({"id": 8, "cust": "q"},),
    )
    out, rep = T.add_column_mapping(t, "cust", "customer_id")
    assert rep.changed == 2
    assert out.rows == ({"id": 1, "customer_id": "a"}, {"id": 2}, {"id": 3, "customer_id": None})
    assert out.source == t.source and out.quarantine == t.quarantine


@pytest.mark.parametrize(
    "start, end",
    [
        ("2026-03-01T11:00", "2026-03-01T10:00"),  # inverted
        ("2026-03-01T10:00", "2026-03-01T10:00"),  # empty
    ],
)
def test_replay_window_refuses_an_empty_or_inverted_window_and_leaves_the_table_alone(start, end):
    t = ToyTable("events", rows=(), source=(event(),))
    with pytest.raises(ToolError, match="before end"):
        T.replay_window(t, start, end)
    assert t.rows == () and t.quarantine == ()


def test_renaming_a_column_to_itself_is_refused_and_leaves_the_table_intact():
    from src.baseline import diagnose

    log = (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\n"
        "ERROR expected column 'a' not found; unexpected column 'a' present"
    )
    action = diagnose(log)
    assert action["params"]["source"] == action["params"]["target"] == "a"
    t = ToyTable("orders", rows=({"a": 1},))
    with pytest.raises(ToolError):
        apply_action(t, action)
    assert t.rows == ({"a": 1},)
