import json

import pytest

from src.dataset import build_dataset, build_prompt, split_samples, to_record, write_splits
from src.faults import ACTIONS, FAULT_TYPES, generate_faults


def test_splits_are_disjoint_and_cover_everything():
    ds = build_dataset(300, seed=1)
    ids = [r["id"] for name in ds for r in ds[name]]
    assert len(ids) == len(set(ids)) == 300


def test_split_sizes_follow_ratios():
    ds = build_dataset(600, seed=1)
    assert (len(ds["train"]), len(ds["val"]), len(ds["test"])) == (480, 60, 60)


def test_every_fault_type_in_every_split():
    ds = build_dataset(300, seed=3)
    for name in ds:
        assert {r["fault_type"] for r in ds[name]} == set(FAULT_TYPES)


def test_build_is_deterministic():
    assert build_dataset(120, seed=9) == build_dataset(120, seed=9)


def test_record_completion_is_valid_json_with_allowed_action():
    for r in build_dataset(60, seed=2)["train"]:
        action = json.loads(r["completion"])
        assert action["action"] in ACTIONS
        assert isinstance(action["params"], dict)


def test_record_messages_match_prompt_and_completion():
    sample = generate_faults(1, seed=5)[0]
    r = to_record(sample)
    assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
    assert r["messages"][1]["content"] == r["prompt"] == build_prompt(sample.log)
    assert r["messages"][2]["content"] == r["completion"]
    assert sample.log in r["prompt"]


def test_bad_ratios_rejected():
    samples = generate_faults(30)
    with pytest.raises(ValueError):
        split_samples(samples, (0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        split_samples(samples, (1.0, 0.0, 0.0))


def test_write_splits_roundtrip(tmp_path):
    paths = write_splits(tmp_path / "out", n=60, seed=4)
    assert set(paths) == {"train", "val", "test"}
    rows = [json.loads(line) for line in paths["val"].read_text().splitlines()]
    assert rows and all("prompt" in r and "completion" in r for r in rows)
    assert len(rows) == len(build_dataset(60, seed=4)["val"])


def test_smallest_size_puts_every_fault_in_every_split():
    ds = build_dataset(18, seed=4)
    for name in ds:
        assert {r["fault_type"] for r in ds[name]} == set(FAULT_TYPES)


@pytest.mark.parametrize("n", [0, 12, 17])
def test_too_small_size_is_refused_and_writes_nothing(tmp_path, n):
    with pytest.raises(ValueError, match="at least 18"):
        write_splits(tmp_path / "out", n=n)
    assert not (tmp_path / "out").exists()


def test_different_seeds_give_different_data_but_same_split_sizes():
    a = build_dataset(n=60, seed=1)
    b = build_dataset(n=60, seed=2)
    assert [len(a[k]) for k in a] == [len(b[k]) for k in b]
    assert [r["prompt"] for r in a["train"]] != [r["prompt"] for r in b["train"]]


def test_written_jsonl_lines_are_sorted_key_json_and_end_with_newline(tmp_path):
    paths = write_splits(tmp_path, n=30, seed=3)
    text = paths["test"].read_text(encoding="utf-8")
    assert text.endswith("\n") and not text.endswith("\n\n")
    for line in text.splitlines():
        rec = json.loads(line)
        assert line == json.dumps(rec, sort_keys=True)


@pytest.mark.parametrize("ratios", [(0.8, 0.1, 0.1, 0.0), (0.9, 0.1), (1.0, 0.0, 0.0), (0.5, 0.6, -0.1)])
def test_malformed_ratio_tuples_are_refused(ratios):
    with pytest.raises(ValueError):
        split_samples(generate_faults(30, seed=1), ratios)


def test_split_samples_with_fewer_than_three_per_fault_puts_all_in_train():
    samples = [s for s in generate_faults(60, seed=6)]
    two_each = []
    for fault in FAULT_TYPES:
        two_each += [s for s in samples if s.fault_type == fault][:2]
    out = split_samples(two_each)
    assert len(out["train"]) == len(two_each)
    assert out["val"] == [] and out["test"] == []


def test_split_samples_is_independent_of_input_order():
    samples = generate_faults(90, seed=8)
    forward = split_samples(samples)
    backward = split_samples(list(reversed(samples)))
    for name in forward:
        assert [s.sample_id for s in forward[name]] == [s.sample_id for s in backward[name]]


def test_write_jsonl_creates_missing_parents_and_empty_file_for_no_records(tmp_path):
    from src.dataset.builder import write_jsonl

    target = tmp_path / "a" / "b" / "empty.jsonl"
    write_jsonl([], target)
    assert target.exists() and target.read_text() == ""


def test_system_prompt_lists_exactly_the_action_vocabulary():
    from src.dataset.builder import SYSTEM_PROMPT

    listed = SYSTEM_PROMPT.split("Allowed actions: ", 1)[1].rstrip(".").split(", ")
    assert listed == list(ACTIONS)


def test_every_record_completion_passes_the_schema_and_system_prompt_is_shared():
    from src.agent import parse_action

    splits = build_dataset(n=60, seed=7)
    records = [r for name in splits for r in splits[name]]
    assert records
    assert len({r["messages"][0]["content"] for r in records}) == 1
    for r in records:
        assert parse_action(r["completion"]).ok, r["id"]


def test_no_prompt_is_shared_between_splits():
    # Identical logs in train and test would leak the answer into evaluation.
    ds = build_dataset(300, seed=5)
    seen = {}
    for name, records in ds.items():
        for r in records:
            assert seen.setdefault(r["prompt"], name) == name, f"prompt shared across splits: {r['id']}"


def test_custom_ratios_reach_build_dataset_and_keep_every_fault_type():
    ds = build_dataset(300, seed=2, ratios=(0.6, 0.2, 0.2))
    assert (len(ds["train"]), len(ds["val"]), len(ds["test"])) == (180, 60, 60)
    for records in ds.values():
        assert {r["fault_type"] for r in records} == set(FAULT_TYPES)


def test_written_files_hold_exactly_the_built_records(tmp_path):
    paths = write_splits(tmp_path, n=60, seed=4)
    built = build_dataset(60, seed=4)
    for name, path in paths.items():
        lines = path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == built[name]
