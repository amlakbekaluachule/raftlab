"""Snapshots and log compaction (Raft §7).

When a server's log grows without bound, the prefix up to the last applied
index is folded into a *snapshot*: the state-machine state at that point,
the configuration in effect there, and — because this is a teaching /
verification simulator — the full list of entries the snapshot subsumes,
so the invariant checker can still reason about compacted history.

Snapshots are persistent state: they survive crash/restart, and a server
that restarts rebuilds its state machine from its snapshot plus the log
suffix that follows it.

A leader whose log has been compacted past a follower's ``next_index``
can no longer send the missing entries with AppendEntries; it sends the
snapshot instead, in chunks, via the InstallSnapshot RPC implemented in
:mod:`raftlab.raft`.  This module owns the snapshot value type, its
serialization, and the chunking / reassembly helpers.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import Config, Configuration, JointConfig
from .raft_types import Command, decode_value, encode_value

# Version tag embedded in every serialized snapshot so a format change is
# detected loudly instead of silently mis-decoding.  Format v2 is the
# tagged-JSON codec from raftlab.raft_types; v1 was pickle, which is
# unsafe on bytes that arrive over the network (InstallSnapshot chunks
# are reassembled here and passed to from_bytes), so v1 payloads are
# rejected, never unpickled.
_FORMAT_VERSION = 2


def _encode_config(config: Configuration) -> dict[str, Any]:
    if isinstance(config, JointConfig):
        return {"kind": "joint", "old": sorted(config.old),
                "new": sorted(config.new), "learners": sorted(config.learners)}
    return {"kind": "plain", "voters": sorted(config.voters),
            "learners": sorted(config.learners)}


def _decode_config(data: Any) -> Configuration:
    if not isinstance(data, dict):
        raise ValueError("snapshot config is not an object")
    learners = frozenset(int(v) for v in data.get("learners", []))
    if data.get("kind") == "joint":
        return JointConfig(frozenset(int(v) for v in data["old"]),
                           frozenset(int(v) for v in data["new"]), learners)
    if data.get("kind") == "plain":
        return Config(frozenset(int(v) for v in data["voters"]), learners)
    raise ValueError(f"unknown snapshot config kind {data.get('kind')!r}")


@dataclass
class Snapshot:
    """State-machine snapshot covering log indexes ``0..last_included_index``."""

    state: dict[str, Any]
    last_included_index: int
    last_included_term: int
    config: Configuration
    # Every entry subsumed by this snapshot, by absolute log index.  A real
    # system would discard these; RaftLab keeps them so the invariant
    # checker can verify properties over compacted history.
    history: dict[int, Any] = field(default_factory=dict)  # index -> LogEntry
    # Client-session state (dissertation §8) as of the snapshot: the
    # per-client latest ``{"seq", "result"}`` table and every recorded
    # per-(client, seq) result, so exactly-once dedup survives compaction
    # and a retry issued after the snapshot still hits the table.
    session_table: dict[str, Any] = field(default_factory=dict)
    session_results: dict[Any, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ serde
    def to_bytes(self) -> bytes:
        payload = {
            "version": _FORMAT_VERSION,
            "state": encode_value(self.state),
            "last_included_index": self.last_included_index,
            "last_included_term": self.last_included_term,
            "config": _encode_config(self.config),
            "history": [
                [int(index), encode_value(entry)]
                for index, entry in sorted(self.history.items())
            ],
            "session_table": encode_value(self.session_table),
            "session_results": encode_value(self.session_results),
        }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "Snapshot":
        try:
            payload = json.loads(bytes(data).decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"malformed snapshot payload: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("snapshot payload is not an object")
        if payload.get("version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported snapshot format {payload.get('version')!r}")
        try:
            return cls(
                state=decode_value(payload["state"]),
                last_included_index=int(payload["last_included_index"]),
                last_included_term=int(payload["last_included_term"]),
                config=_decode_config(payload["config"]),
                history={
                    int(index): decode_value(entry)
                    for index, entry in payload["history"]
                },
                session_table=decode_value(payload.get("session_table", {})),
                session_results=decode_value(payload.get("session_results", {})),
            )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"malformed snapshot payload: {exc}") from exc

    def entry_at(self, index: int) -> Optional[Any]:
        """The subsumed log entry at ``index``, or None if not covered."""
        return self.history.get(index)

    def state_copy(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)


def chunk_bytes(data: bytes, chunk_size: int) -> list[bytes]:
    """Split ``data`` into chunks of at most ``chunk_size`` bytes."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)] or [b""]


class SnapshotReceiver:
    """Reassembles one snapshot transferred in chunks (InstallSnapshot).

    The leader sends chunks with monotonically increasing offsets; the
    receiver tolerates duplicated or retransmitted chunks (idempotent
    append at the expected offset, restart on offset 0) but rejects gaps,
    which tell the leader to restart the transfer from the offset the
    receiver actually has.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._index = -1
        self._term = 0
        self.active = False

    @property
    def received(self) -> int:
        """Bytes buffered so far — the offset the leader should send next."""
        return len(self._buffer)

    @property
    def snapshot_index(self) -> int:
        return self._index

    def offer(
        self,
        *,
        snapshot_index: int,
        snapshot_term: int,
        offset: int,
        data: bytes,
        done: bool,
    ) -> tuple[bool, Optional[Snapshot]]:
        """Consume one chunk.

        Returns ``(accepted, snapshot)``: ``snapshot`` is the reassembled
        :class:`Snapshot` exactly when ``done`` was set on the final chunk;
        ``accepted`` is False when the chunk's offset does not continue the
        current transfer (the caller should reply with ``received`` so the
        leader can resynchronize).
        """
        if offset == 0 and (not self.active or snapshot_index != self._index):
            # Start (or restart) a transfer for a different snapshot.
            self._buffer = bytearray()
            self._index = snapshot_index
            self._term = snapshot_term
            self.active = True
        if not self.active or snapshot_index != self._index or snapshot_term != self._term:
            return False, None
        if offset > len(self._buffer):
            return False, None  # gap: leader must resume from `received`
        if offset < len(self._buffer):
            # Retransmission of bytes we already hold: keep the prefix the
            # leader believes we have, then append this chunk afresh.
            del self._buffer[offset:]
        self._buffer.extend(data)
        if not done:
            return True, None
        snapshot = Snapshot.from_bytes(bytes(self._buffer))
        if (
            snapshot.last_included_index != self._index
            or snapshot.last_included_term != self._term
        ):
            self.reset()
            return False, None
        self.reset()
        return True, snapshot

    def reset(self) -> None:
        self._buffer = bytearray()
        self._index = -1
        self._term = 0
        self.active = False
