"""Shared low-level types for RaftLab.

Kept dependency-free so that both the core (:mod:`raftlab.raft`) and the
extension modules (:mod:`raftlab.config`, :mod:`raftlab.snapshot`) can use
them without import cycles.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

# A state-machine command.  Plain commands mutate the key-value store;
# configuration commands (see raftlab.config) change cluster membership.
Command = dict[str, Any]


@dataclass(frozen=True)
class LogEntry:
    """One log entry: the term that created it and its command.

    Defined here (not in :mod:`raftlab.raft`) so the serialization codec
    below — used for snapshots and the on-disk log store — can encode
    entries without an import cycle.  ``raftlab.raft`` re-exports it.
    """

    term: int
    command: Command

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Entry(t{self.term},{self.command!r})"


# ------------------------------------------------------------ JSON codec
# Snapshots cross the network (InstallSnapshot RPC) and log records sit
# on disk, so neither may use pickle: unpickling attacker-controlled
# bytes is arbitrary code execution.  This codec is a deterministic,
# tagged JSON encoding for exactly the value shapes RaftLab stores:
# primitives, lists, tuples, dicts with arbitrary hashable keys, sets,
# bytes, and LogEntry.  Anything else is rejected loudly.

_TAG = "__tag__"
_LOG_ENTRY_HEAD = "\x00raftlab:log_entry"


def encode_value(value: Any) -> Any:
    """Encode ``value`` as plain JSON-compatible data (tagged)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, LogEntry):
        # Compact list form (entries dominate snapshot size, and
        # snapshots travel in small RPC chunks): a list whose head is
        # the reserved sentinel.  User data containing the sentinel as
        # a list head is the one collision this form admits.
        return [_LOG_ENTRY_HEAD, int(value.term), encode_value(value.command)]
    if isinstance(value, bytes):
        return {_TAG: "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple):
        return {_TAG: "tuple", "items": [encode_value(v) for v in value]}
    if isinstance(value, list):
        return [encode_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [encode_value(v) for v in value]
        items.sort(key=lambda v: json.dumps(v, sort_keys=True))
        return {_TAG: "frozenset" if isinstance(value, frozenset) else "set",
                "items": items}
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value) and _TAG not in value:
            # The common case (commands, state, session tables): a plain
            # JSON object, keys canonicalized by the outer sort_keys.
            return {k: encode_value(v) for k, v in value.items()}
        entries = [[encode_value(k), encode_value(v)] for k, v in value.items()]
        # Canonical order: equal dicts encode to identical bytes no
        # matter the insertion order they were built in.
        entries.sort(key=lambda kv: json.dumps(kv[0], sort_keys=True))
        return {_TAG: "dict", "entries": entries}
    raise TypeError(f"value of type {type(value).__name__} is not encodable")


def decode_value(data: Any) -> Any:
    """Inverse of :func:`encode_value`.  Raises ValueError on bad data."""
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    if isinstance(data, list):
        if len(data) == 3 and data[0] == _LOG_ENTRY_HEAD:
            return LogEntry(term=int(data[1]), command=decode_value(data[2]))
        return [decode_value(v) for v in data]
    if isinstance(data, dict):
        tag = data.get(_TAG)
        if tag == "bytes":
            return base64.b64decode(str(data["data"]).encode("ascii"), validate=True)
        if tag == "tuple":
            return tuple(decode_value(v) for v in data["items"])
        if tag == "set":
            return {decode_value(v) for v in data["items"]}
        if tag == "frozenset":
            return frozenset(decode_value(v) for v in data["items"])
        if tag == "dict":
            return {decode_value(k): decode_value(v) for k, v in data["entries"]}
        if tag is not None:
            raise ValueError(f"unknown codec tag {tag!r}")
        # Untagged plain object: a string-keyed dict whose values decode.
        return {str(k): decode_value(v) for k, v in data.items()}
    raise ValueError(f"cannot decode value of type {type(data).__name__}")


def dumps_value(value: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes for ``value``."""
    return json.dumps(
        encode_value(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def loads_value(data: bytes) -> Any:
    """Decode bytes produced by :func:`dumps_value`.

    Every failure — bad UTF-8, bad JSON, unknown tags, missing fields —
    surfaces as ValueError, never as an unpickling-style side effect.
    """
    try:
        return decode_value(json.loads(bytes(data).decode("utf-8")))
    except ValueError:
        raise
    except Exception as exc:  # UnicodeDecodeError, KeyError, TypeError, ...
        raise ValueError(f"malformed encoded value: {exc}") from exc


def set_command(key: str, value: Any) -> Command:
    return {"op": "set", "key": key, "value": value}


def delete_command(key: str) -> Command:
    return {"op": "delete", "key": key}


def noop_command() -> Command:
    return {"op": "noop"}


def append_command(key: str, value: Any) -> Command:
    """Append ``value`` to the list stored at ``key`` (created if absent).

    Unlike ``set``/``delete`` this operation is *not* idempotent — applying
    it twice changes the state twice — which makes it the canonical
    workload for client sessions (see :func:`session_command`).  Its
    result is the length of the list after the append.  Appending to a
    key that holds a non-list value is a no-op whose result is None.
    """
    return {"op": "append", "key": key, "value": value}


def session_command(client_id: str, seq: int, inner: Command) -> Command:
    """Wrap ``inner`` in a client-session envelope (dissertation §8).

    A client tags every request with ``(client_id, seq)`` — a unique
    sequence number per client — and retries the *same* pair until it
    learns the result.  The state machine executes each pair at most
    once and records its result, so a retry that lands as a second log
    entry (the classic case: the first attempt committed but the reply
    was lost, and a new leader accepts the retry) returns the recorded
    result instead of re-executing.  Exactly-once here means precisely
    that: each ``(client_id, seq)`` executes at most once, on every
    replica, and its recorded result never changes.
    """
    if seq < 0:
        raise ValueError("session sequence numbers start at 0")
    if inner.get("op") not in ("set", "delete", "append"):
        raise ValueError("session commands wrap set/delete/append commands")
    return {"op": "session", "client": str(client_id), "seq": int(seq), "cmd": inner}
