"""Action schema validation.

Model output is untrusted text. Before anything is executed it must parse as
JSON and match the closed action vocabulary: a known action name, exactly the
required parameters for that action, and well-formed parameter values. Extra
or missing parameters are rejected rather than ignored, so a hallucinated
field can never reach a tool. An object that repeats a key is rejected too: a
plain JSON parser would silently keep the last value. Malformed output of any
shape is reported as a validation error, not raised.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.faults import ACTIONS

# Matched with fullmatch: a bare "$" would also accept a trailing newline.
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MINUTE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}")
# Upper bound on repartition, so a hallucinated count cannot exhaust memory.
MAX_PARTITIONS = 4096


def _ident(v: Any) -> bool:
    return isinstance(v, str) and bool(_IDENT.fullmatch(v))


def _minute(v: Any) -> bool:
    """A real calendar minute written exactly as YYYY-MM-DDTHH:MM."""
    if not (isinstance(v, str) and _MINUTE.fullmatch(v)):
        return False
    try:
        datetime.strptime(v, "%Y-%m-%dT%H:%M")
    except ValueError:
        return False
    return True


def _partition_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 < v <= MAX_PARTITIONS


# action -> {param name: validator}; every listed param is required.
ACTION_PARAMS: Dict[str, Dict[str, Callable[[Any], bool]]] = {
    "add_column_mapping": {"source": _ident, "target": _ident, "table": _ident},
    "quarantine_records": {
        "column": _ident,
        "condition": lambda v: v == "is_null",
        "table": _ident,
    },
    "deduplicate": {"key": _ident, "table": _ident, "keep": lambda v: v in ("latest", "earliest")},
    "replay_window": {"table": _ident, "start": _minute, "end": _minute},
    "normalize_timestamps": {"column": _ident, "table": _ident, "timezone": lambda v: v == "UTC"},
    "repartition": {"key": _ident, "table": _ident, "partitions": _partition_count},
}

assert set(ACTION_PARAMS) == set(ACTIONS), "schema must cover exactly the action vocabulary"

# The same value rules as JSON Schema, by param name, for grammar-guided decoders.
# A param means the same thing in every action that takes it. The validators above
# stay authoritative: a pattern cannot tell whether a date exists on the calendar.
# "pattern" is a search in JSON Schema, so each one is anchored.
_IDENT_SCHEMA = {"type": "string", "pattern": f"^{_IDENT.pattern}$"}
_MINUTE_SCHEMA = {"type": "string", "pattern": f"^{_MINUTE.pattern}$"}

PARAM_SCHEMAS: Dict[str, Dict[str, Any]] = {
    **{name: _IDENT_SCHEMA for name in ("source", "target", "table", "column", "key")},
    "condition": {"const": "is_null"},
    "keep": {"enum": ["latest", "earliest"]},
    "start": _MINUTE_SCHEMA,
    "end": _MINUTE_SCHEMA,
    "timezone": {"const": "UTC"},
    "partitions": {"type": "integer", "minimum": 1, "maximum": MAX_PARTITIONS},
}


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    action: Optional[Dict[str, Any]] = None


def validate_action(obj: Any) -> ValidationResult:
    """Check a parsed object against the action schema."""
    if not isinstance(obj, dict):
        return ValidationResult(False, ["action must be a JSON object"])
    errors: List[str] = []
    extra_top = set(obj) - {"action", "params"}
    if extra_top:
        errors.append(f"unexpected top-level keys: {sorted(extra_top)}")
    name = obj.get("action")
    if not isinstance(name, str) or name not in ACTION_PARAMS:
        errors.append(f"unknown action: {name!r}")
        return ValidationResult(False, errors)
    params = obj.get("params")
    if not isinstance(params, dict):
        errors.append("params must be an object")
        return ValidationResult(False, errors)
    spec = ACTION_PARAMS[name]
    for key in sorted(set(spec) - set(params)):
        errors.append(f"missing param: {key}")
    for key in sorted(set(params) - set(spec)):
        errors.append(f"unexpected param: {key}")
    for key, check in spec.items():
        if key in params and not check(params[key]):
            errors.append(f"invalid value for {key}: {params[key]!r}")
    if name == "replay_window" and not errors and params["start"] >= params["end"]:
        errors.append("replay window start must be before end")
    return ValidationResult(not errors, errors, obj if not errors else None)


def _unique_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """`json.loads` hook that refuses an object naming the same key twice."""
    obj: Dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def parse_action(text: str) -> ValidationResult:
    """Parse raw model output and validate it. Tolerates a ```json fence."""
    if not isinstance(text, str):
        return ValidationResult(False, ["output must be a string"])
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    try:
        obj = json.loads(s, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as e:  # also oversized ints, deep nesting
        return ValidationResult(False, [f"invalid JSON: {e}"])
    return validate_action(obj)
