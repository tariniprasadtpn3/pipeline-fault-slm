import json

import pytest

from src.faults import ACTIONS, CORRECT_ACTION, FAULT_TYPES, generate_faults


def test_same_seed_is_reproducible():
    assert generate_faults(60, seed=1) == generate_faults(60, seed=1)


def test_different_seed_differs():
    assert generate_faults(60, seed=1) != generate_faults(60, seed=2)


def test_all_fault_types_are_covered_evenly():
    samples = generate_faults(60)
    counts = {f: 0 for f in FAULT_TYPES}
    for s in samples:
        counts[s.fault_type] += 1
    assert set(counts.values()) == {10}


def test_sample_ids_are_unique():
    samples = generate_faults(120)
    assert len({s.sample_id for s in samples}) == len(samples)


def test_action_matches_fault_type_and_vocabulary():
    for s in generate_faults(120):
        assert s.action["action"] in ACTIONS
        assert s.action["action"] == CORRECT_ACTION[s.fault_type]
        assert s.action["params"]["table"] == s.table


def test_action_json_round_trips_and_is_stable():
    for s in generate_faults(30):
        assert json.loads(s.action_json()) == s.action
        assert s.action_json() == json.dumps(s.action, sort_keys=True)


def test_log_mentions_pipeline_and_table_and_has_error_line():
    for s in generate_faults(60):
        assert f"[{s.pipeline}]" in s.log
        assert s.table in s.log
        assert "ERROR" in s.log or "WARN" in s.log


def test_each_fault_log_contains_its_signal():
    signals = {
        "schema_drift": "schema validation failed",
        "null_spike": "null ratio",
        "duplicate_events": "duplicate values",
        "late_data": "after watermark",
        "bad_timestamp": "cannot parse timestamp",
        "partition_skew": "partition skew",
    }
    for s in generate_faults(120):
        assert signals[s.fault_type] in s.log


def test_invalid_n_raises():
    with pytest.raises(ValueError):
        generate_faults(0)


def test_partition_skew_log_states_the_partition_count_to_use():
    skew = [s for s in generate_faults(120) if s.fault_type == "partition_skew"]
    assert skew
    for s in skew:
        n = s.action["params"]["partitions"]
        assert f"recommends {n} partitions" in s.log


def test_every_generated_action_passes_the_schema_validator():
    from src.agent import parse_action

    for seed in (0, 1, 7, 42):
        for s in generate_faults(60, seed=seed):
            result = parse_action(s.action_json())
            assert result.ok, (s.sample_id, result.errors)
            assert result.action == s.action


def test_prefix_of_a_larger_run_is_not_required_but_ids_never_collide_across_seeds_within_a_run():
    # ids only need to be unique inside one run; a different n must not repeat one inside itself
    for n in (1, 6, 7, 13):
        ids = [s.sample_id for s in generate_faults(n, seed=3)]
        assert len(ids) == n and len(set(ids)) == n


def test_baseline_recovers_the_generated_action_for_every_fault_type():
    from src.baseline import diagnose

    for s in generate_faults(120, seed=11):
        assert diagnose(s.log) == s.action, s.sample_id


def test_generated_params_are_internally_consistent_across_seeds():
    for seed in (1, 7, 42):
        for s in generate_faults(120, seed=seed):
            p = s.action["params"]
            if s.fault_type == "late_data":
                assert p["start"] < p["end"]
                assert p["start"].endswith(":00")
            if s.fault_type == "schema_drift":
                assert p["source"] != p["target"]
            if s.fault_type == "partition_skew":
                assert p["partitions"] in (64, 128, 256)


def test_negative_n_raises():
    with pytest.raises(ValueError):
        generate_faults(-5)


def test_sample_ids_are_zero_padded_and_cover_exactly_one_to_n():
    samples = generate_faults(13, seed=5)
    assert sorted(s.sample_id for s in samples) == [f"FLT{i:05d}" for i in range(1, 14)]


def test_non_multiple_n_gives_each_fault_type_floor_or_ceil_share():
    counts = {f: 0 for f in FAULT_TYPES}
    for s in generate_faults(20):
        counts[s.fault_type] += 1
    assert sum(counts.values()) == 20
    assert set(counts.values()) <= {3, 4}


def test_single_sample_is_valid():
    (s,) = generate_faults(1)
    assert s.fault_type in FAULT_TYPES and s.action["action"] in ACTIONS


def test_fault_sample_is_immutable():
    import dataclasses

    s = generate_faults(1)[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.log = "changed"


def test_action_json_has_no_whitespace_padding_and_sorted_keys():
    for s in generate_faults(12):
        text = s.action_json()
        assert text == text.strip()
        assert list(json.loads(text)) == sorted(json.loads(text))


def test_logs_never_leak_the_action_name_or_fault_label():
    # A log that names its own answer would let a model score well by copying it.
    for seed in (1, 7, 42):
        for sample in generate_faults(120, seed=seed):
            text = sample.log.lower()
            for action in ACTIONS:
                assert action not in text, (sample.sample_id, action)
            for fault in FAULT_TYPES:
                assert fault not in text, (sample.sample_id, fault)


def test_schema_drift_source_is_a_variant_of_the_target_and_late_window_is_one_to_six_hours():
    from datetime import datetime

    seen_suffix = seen_upper = False
    for s in generate_faults(300, seed=5):
        p = s.action["params"]
        if s.fault_type == "schema_drift":
            src, tgt = p["source"], p["target"]
            if src == tgt.upper():
                seen_upper = True
            else:
                assert src.startswith(f"{tgt}_v") and src[len(tgt) + 2:] in ("2", "3", "4")
                seen_suffix = True
        if s.fault_type == "late_data":
            fmt = "%Y-%m-%dT%H:%M"
            hours = (datetime.strptime(p["end"], fmt) - datetime.strptime(p["start"], fmt)).total_seconds() / 3600
            assert hours in (1, 2, 3, 4, 5, 6)
        if s.fault_type == "bad_timestamp":
            assert p["timezone"] == "UTC"
    assert seen_suffix and seen_upper
