"""Shared low-level types for RaftLab.

Kept dependency-free so that both the core (:mod:`raftlab.raft`) and the
extension modules (:mod:`raftlab.config`, :mod:`raftlab.snapshot`) can use
them without import cycles.
"""

from __future__ import annotations

from typing import Any

# A state-machine command.  Plain commands mutate the key-value store;
# configuration commands (see raftlab.config) change cluster membership.
Command = dict[str, Any]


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
