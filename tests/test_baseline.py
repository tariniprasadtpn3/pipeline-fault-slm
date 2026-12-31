from src.baseline import diagnose, extract_table
from src.faults import generate_faults


def test_baseline_recovers_the_exact_action_on_generated_faults():
    samples = generate_faults(600, seed=7)
    wrong = [s.sample_id for s in samples if diagnose(s.log) != s.action]
    assert wrong == []


def test_baseline_is_correct_on_a_different_seed_too():
    assert all(diagnose(s.log) == s.action for s in generate_faults(300, seed=123))


def test_extract_table_reads_run_header():
    log = "2026-01-01 00:00:00 INFO  [orders_ingest] starting run-12345 target=orders\nERROR x"
    assert extract_table(log) == "orders"


def test_unknown_log_returns_none():
    log = "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\nINFO all good"
    assert diagnose(log) is None


def test_log_without_a_target_table_returns_none():
    assert diagnose("ERROR null ratio for column 'amount' is 50%") is None


def test_skew_without_partition_hint_falls_back_to_128():
    log = (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=events\n"
        "WARN  [p] partition skew: one partition holds 90% of rows for key 'region'"
    )
    assert diagnose(log)["params"]["partitions"] == 128


def _skew_log(n):
    return (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=events\n"
        f"WARN  [p] partition skew: one partition holds 90% of rows for key 'region'; recommends {n} partitions"
    )


def test_out_of_range_partition_hint_is_no_answer_not_an_invalid_action():
    assert diagnose(_skew_log(0)) is None
    assert diagnose(_skew_log(99999)) is None
    assert diagnose(_skew_log(4096))["params"]["partitions"] == 4096


def test_inverted_late_window_is_no_answer_not_an_invalid_action():
    log = (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\n"
        "WARN  [p] late events dropped for window 2026-01-02T10:00 to 2026-01-02T09:00"
    )
    assert diagnose(log) is None


def test_every_baseline_action_passes_schema_validation():
    from src.agent import validate_action

    assert all(validate_action(diagnose(s.log)).ok for s in generate_faults(200, seed=5))


def test_when_a_log_matches_several_rules_the_earlier_rule_wins():
    log = (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\n"
        "ERROR [p] expected column 'amount' not found; unexpected column 'amt' present\n"
        "ERROR [p] null ratio for column 'amount' is 50%\n"
        "ERROR [p] duplicate values for 'order_id'"
    )
    assert diagnose(log)["action"] == "add_column_mapping"
    no_schema = "\n".join(log.splitlines()[:1] + log.splitlines()[2:])
    assert diagnose(no_schema)["action"] == "quarantine_records"


def test_the_first_target_in_the_log_names_the_table():
    log = "starting run-1 target=orders\nretry target=other\nERROR duplicate values for 'k'"
    assert extract_table(log) == "orders"
    assert diagnose(log)["params"]["table"] == "orders"


_HEADER = "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\n"


def test_empty_log_returns_none():
    assert diagnose("") is None
    assert extract_table("") is None


def test_each_rule_maps_a_hand_written_log_to_its_action():
    cases = [
        (
            "ERROR expected column 'amount' not found; unexpected column 'amt' present",
            {"action": "add_column_mapping", "params": {"source": "amt", "target": "amount", "table": "orders"}},
        ),
        (
            "ERROR null ratio for column 'email' is 40%",
            {"action": "quarantine_records", "params": {"column": "email", "condition": "is_null", "table": "orders"}},
        ),
        (
            "ERROR duplicate values for 'order_id' found",
            {"action": "deduplicate", "params": {"key": "order_id", "table": "orders", "keep": "latest"}},
        ),
        (
            "WARN late events dropped for window 2026-01-01T00:00 to 2026-01-01T06:00",
            {"action": "replay_window", "params": {"table": "orders", "start": "2026-01-01T00:00", "end": "2026-01-01T06:00"}},
        ),
        (
            "ERROR cannot parse timestamp 'x' in column 'created_at'",
            {"action": "normalize_timestamps", "params": {"column": "created_at", "table": "orders", "timezone": "UTC"}},
        ),
    ]
    for line, expected in cases:
        assert diagnose(_HEADER + line) == expected, line


def test_skew_rule_uses_the_partition_hint_on_a_hand_written_log():
    line = (
        "WARN partition skew: one partition holds 80% of rows for key 'region'; "
        "recommends 64 partitions"
    )
    assert diagnose(_HEADER + line) == {
        "action": "repartition",
        "params": {"key": "region", "table": "orders", "partitions": 64},
    }


def test_a_log_with_only_a_header_returns_none():
    assert diagnose(_HEADER) is None


def test_crlf_line_endings_do_not_change_the_diagnosis():
    for s in generate_faults(60, seed=11):
        assert diagnose(s.log.replace("\n", "\r\n")) == s.action


def test_diagnose_is_deterministic_and_does_not_mutate_its_result_between_calls():
    s = generate_faults(6, seed=3)[0]
    first = diagnose(s.log)
    first["params"]["table"] = "tampered"
    assert diagnose(s.log) == s.action


def test_a_target_in_a_later_line_is_still_found_when_the_header_is_missing_a_newline():
    log = "starting run-9 target=orders ERROR duplicate values for 'order_id'"
    assert diagnose(log) == {
        "action": "deduplicate",
        "params": {"key": "order_id", "table": "orders", "keep": "latest"},
    }


def test_a_late_window_that_is_empty_or_not_a_real_date_is_no_answer():
    head = "run=1 target=orders\nERROR "
    empty = head + "late events dropped for window 2026-01-01T10:00 to 2026-01-01T10:00"
    bad_date = head + "late events dropped for window 2026-02-30T10:00 to 2026-03-01T10:00"
    assert diagnose(empty) is None
    assert diagnose(bad_date) is None


def test_a_partition_hint_above_the_cap_is_no_answer_not_an_invalid_action():
    log = "target=orders\npartition skew: 90% in one partition for key 'k'\nrecommends 4097 partitions"
    assert diagnose(log) is None
    ok = log.replace("4097", "4096")
    assert diagnose(ok)["params"]["partitions"] == 4096


def test_a_log_with_extra_whitespace_and_unrelated_noise_still_matches_its_rule():
    log = (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\n"
        "\n"
        "WARN  heartbeat ok\n"
        "ERROR null ratio for column 'amount' is 50%\n"
        "INFO  retrying\n"
    )
    assert diagnose(log) == {
        "action": "quarantine_records",
        "params": {"column": "amount", "condition": "is_null", "table": "orders"},
    }


def test_a_column_name_with_a_dash_is_no_answer_rather_than_a_partial_match():
    log = (
        "2026-01-01 00:00:00 INFO  [p] starting run-1 target=orders\n"
        "ERROR duplicate values for 'order-id' detected\n"
    )
    assert diagnose(log) is None


def test_a_late_window_with_equal_start_and_end_is_no_answer():
    log = _HEADER + "WARN late events dropped for window 2026-01-01T06:00 to 2026-01-01T06:00"
    assert diagnose(log) is None


def test_rule_matching_is_case_sensitive_so_an_uppercased_message_is_no_answer():
    assert diagnose(_HEADER + "ERROR DUPLICATE VALUES FOR 'order_id' FOUND") is None


def test_diagnose_does_not_accept_a_target_only_in_an_unrelated_word():
    # "target=" must name a table; a bare "target=" with no word characters gives no table.
    assert diagnose("run target= ERROR duplicate values for 'order_id' found") is None


def test_partition_hint_of_one_is_accepted_and_leading_zeros_are_read_as_a_number():
    assert diagnose(_skew_log(1))["params"]["partitions"] == 1
    assert diagnose(_skew_log("064"))["params"]["partitions"] == 64
    assert diagnose(_skew_log("000")) is None


def test_timestamp_rule_ignores_what_the_unparseable_value_looks_like():
    for bad in ["", "   ", "not-a-date", "2026-13-45 99:99", "été 2026", "12/31/2026 10:00 PM"]:
        log = f"target=events\nERROR cannot parse timestamp '{bad}' in column 'event_ts'"
        assert diagnose(log) == {
            "action": "normalize_timestamps",
            "params": {"column": "event_ts", "table": "events", "timezone": "UTC"},
        }


def test_timestamp_rule_without_a_quoted_column_is_no_answer():
    assert diagnose("target=events\nERROR cannot parse timestamp 'x' in column event_ts") is None
    assert diagnose("target=events\nERROR cannot parse timestamp 'x' in column ''") is None


def test_non_ascii_table_or_column_names_are_no_answer_not_an_invalid_action():
    # The rules read \w+ (which includes accented letters) but the action schema
    # only allows plain identifiers, so such logs must give None, never a bad action.
    assert diagnose("run target=ordérs\nERROR duplicate values for 'order_id' found") is None
    assert diagnose("run target=orders\nERROR duplicate values for 'idé' found") is None
    assert diagnose("run target=orders\nERROR cannot parse timestamp 'x' in column 'événement'") is None
    # the same logs with ASCII names are diagnosed normally
    assert diagnose("run target=orders\nERROR duplicate values for 'order_id' found") is not None
