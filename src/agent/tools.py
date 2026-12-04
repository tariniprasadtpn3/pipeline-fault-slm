"""Safe tools on a toy in-memory table.

Each of the six allowed actions maps to one tool. Tools never mutate the table
they are given: they return a new ``ToyTable`` plus a ``ToolReport`` describing
what changed, so a caller can dry-run, diff or audit any step. Actions are
validated with the action schema before dispatch, and an action aimed at a
different table than the one supplied is refused.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .schema import MAX_PARTITIONS, validate_action

Row = Dict[str, Any]
TS_COLUMN = "event_ts"  # replay_window filters on this column (minute-resolution ISO)


class ToolError(ValueError):
    """Raised when an action cannot be applied safely."""


@dataclass(frozen=True)
class ToyTable:
    name: str
    rows: Tuple[Row, ...] = ()
    # Upstream rows available for replay (a stand-in for a source system/log).
    source: Tuple[Row, ...] = ()
    quarantine: Tuple[Row, ...] = ()
    partitions: int = 1

    @property
    def columns(self) -> List[str]:
        seen: List[str] = []
        for r in self.rows:
            for c in r:
                if c not in seen and c != "_partition":
                    seen.append(c)
        return seen


@dataclass(frozen=True)
class ToolReport:
    action: str
    changed: int
    detail: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def _copy(rows) -> List[Row]:
    return [dict(r) for r in rows]


def _require_column(t: ToyTable, column: str) -> None:
    """Refuse a column that no row has, such as a misspelt or made-up name.

    An empty table has no columns to check against, so it passes.
    """
    if t.rows and column not in t.columns:
        raise ToolError(f"column not found: {column}")


def add_column_mapping(t: ToyTable, source: str, target: str) -> Tuple[ToyTable, ToolReport]:
    # _partition belongs to repartition, which would overwrite data renamed into it
    if "_partition" in (source, target):
        raise ToolError("_partition is reserved for repartition")
    if any(target in r for r in t.rows):
        raise ToolError(f"target column already exists: {target}")
    if not any(source in r for r in t.rows):
        raise ToolError(f"source column not found: {source}")
    rows = _copy(t.rows)
    n = 0
    for r in rows:
        if source in r:
            r[target] = r.pop(source)
            n += 1
    return replace(t, rows=tuple(rows)), ToolReport("add_column_mapping", n, f"{source} -> {target}")


def quarantine_records(t: ToyTable, column: str, condition: str) -> Tuple[ToyTable, ToolReport]:
    if condition != "is_null":
        raise ToolError(f"unsupported condition: {condition}")
    _require_column(t, column)  # otherwise every row would read as null
    keep, moved = [], []
    for r in t.rows:
        (moved if r.get(column) is None else keep).append(dict(r))
    return (
        replace(t, rows=tuple(keep), quarantine=t.quarantine + tuple(moved)),
        ToolReport("quarantine_records", len(moved), f"{column} is null"),
    )


def _freeze(v: Any) -> Any:
    """A hashable stand-in for a value, so nested lists and objects compare by content.

    The type tags keep a list apart from an object holding the same items.
    """
    if isinstance(v, dict):
        return (dict, frozenset((k, _freeze(x)) for k, x in v.items()))
    if isinstance(v, list):
        return (list, tuple(_freeze(x) for x in v))
    return v


def deduplicate(t: ToyTable, key: str, keep: str) -> Tuple[ToyTable, ToolReport]:
    if keep not in ("latest", "earliest"):
        raise ToolError(f"unsupported keep: {keep}")
    _require_column(t, key)
    order = list(t.rows) if keep == "earliest" else list(reversed(t.rows))
    seen, kept = set(), []
    for r in order:
        k = _freeze(r.get(key))
        if k is not None and k in seen:
            continue
        seen.add(k)
        kept.append(dict(r))
    if keep == "latest":
        kept.reverse()
    return replace(t, rows=tuple(kept)), ToolReport("deduplicate", len(t.rows) - len(kept), f"key={key} keep={keep}")


def _identity(r: Row) -> Tuple[Tuple[str, Any], ...]:
    """A row's content as a set key, ignoring the column that repartition adds."""
    return tuple(sorted((k, _freeze(v)) for k, v in r.items() if k != "_partition"))


def replay_window(t: ToyTable, start: str, end: str) -> Tuple[ToyTable, ToolReport]:
    """Re-ingest source rows with start <= event_ts < end that the table has not seen.

    The window is in UTC: event_ts is converted first, and a value without an
    offset is read as UTC. A source row counts as seen if the rows or the
    quarantine already hold it, either as is or with event_ts as
    normalize_timestamps would write it. A row repeated in the source is added
    once.
    """
    if start >= end:
        raise ToolError("replay window start must be before end")
    seen = {_identity(r) for r in t.rows + t.quarantine}
    added = []
    for r in t.source:
        utc = _to_utc(r.get(TS_COLUMN))
        if utc is None or not start <= utc[:16] < end:
            continue
        key = _identity(r)
        if key in seen or _identity({**r, TS_COLUMN: utc}) in seen:
            continue
        seen.add(key)
        added.append(dict(r))
    return (
        replace(t, rows=t.rows + tuple(added)),
        ToolReport("replay_window", len(added), f"{start}..{end}"),
    )


_FORMATS = ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M", "%d-%b-%Y %H:%M:%S")


def _iso_z(dt: datetime) -> str:
    # isoformat zero-pads years below 1000; strftime("%Y") does not on Linux.
    return dt.replace(tzinfo=None).isoformat(timespec="seconds") + "Z"


def _to_utc(v: Any) -> Optional[str]:
    """Best-effort parse of a timestamp to ISO-8601 UTC; None when unparseable."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        try:
            return _iso_z(datetime.fromtimestamp(v, tz=timezone.utc))
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(v, str):
        return None
    s = v.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        dt = None
        for fmt in _FORMATS:
            try:
                dt = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        if dt is None:
            return None
    if dt.tzinfo is not None:
        try:
            dt = dt.astimezone(timezone.utc)
        except OverflowError:  # the offset pushes it outside years 1..9999
            return None
    return _iso_z(dt)


def normalize_timestamps(t: ToyTable, column: str, timezone_name: str) -> Tuple[ToyTable, ToolReport]:
    if timezone_name != "UTC":
        raise ToolError(f"unsupported timezone: {timezone_name}")
    _require_column(t, column)
    rows, changed, bad = [], 0, []
    for r in _copy(t.rows):
        if column in r:
            out = _to_utc(r[column])
            if out is None:  # never guess: unparseable values go to quarantine
                bad.append(r)
                continue
            if out != r[column]:
                r[column] = out
                changed += 1
        rows.append(r)
    return (
        replace(t, rows=tuple(rows), quarantine=t.quarantine + tuple(bad)),
        ToolReport("normalize_timestamps", changed, f"{column} -> UTC", {"quarantined": len(bad)}),
    )


def _canonical(v: Any) -> Any:
    """One form for values that compare equal, so their text is the same.

    Object fields are put in a fixed order, and ``1.0`` and ``True`` become 1.
    """
    if isinstance(v, dict):
        return {k: _canonical(x) for k, x in sorted(v.items(), key=lambda kv: repr(kv[0]))}
    if isinstance(v, list):
        return [_canonical(x) for x in v]
    if isinstance(v, bool) or (isinstance(v, float) and v.is_integer()):
        return int(v)
    return v


def repartition(t: ToyTable, key: str, partitions: int) -> Tuple[ToyTable, ToolReport]:
    if not 1 <= partitions <= MAX_PARTITIONS:
        raise ToolError(f"partitions must be between 1 and {MAX_PARTITIONS}")
    _require_column(t, key)
    rows = _copy(t.rows)
    sizes = [0] * partitions
    for r in rows:
        r["_partition"] = zlib.crc32(str(_canonical(r.get(key))).encode()) % partitions
        sizes[r["_partition"]] += 1
    return (
        replace(t, rows=tuple(rows), partitions=partitions),
        ToolReport("repartition", len(rows), f"key={key} partitions={partitions}", {"sizes": sizes}),
    )


def apply_action(t: ToyTable, action: Dict[str, Any]) -> Tuple[ToyTable, ToolReport]:
    """Validate then dispatch an action. Raises ToolError on anything unsafe."""
    res = validate_action(action)
    if not res.ok:
        raise ToolError("invalid action: " + "; ".join(res.errors))
    p = action["params"]
    if p["table"] != t.name:
        raise ToolError(f"action targets {p['table']!r} but table is {t.name!r}")
    name = action["action"]
    if name == "add_column_mapping":
        return add_column_mapping(t, p["source"], p["target"])
    if name == "quarantine_records":
        return quarantine_records(t, p["column"], p["condition"])
    if name == "deduplicate":
        return deduplicate(t, p["key"], p["keep"])
    if name == "replay_window":
        return replay_window(t, p["start"], p["end"])
    if name == "normalize_timestamps":
        return normalize_timestamps(t, p["column"], p["timezone"])
    return repartition(t, p["key"], p["partitions"])
