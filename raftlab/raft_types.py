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
