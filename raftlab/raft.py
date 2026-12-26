"""Core Raft consensus logic (Ongaro & Ousterhout, 2014).

This module is deliberately transport-free: a :class:`RaftNode` consumes
messages and clock ticks and *returns* messages to send.  The deterministic
simulator in :mod:`raftlab.simulator` owns time, the network, crashes and
partitions, which makes every run perfectly reproducible from a seed.

Log indexes are 0-based; ``-1`` is the sentinel "before the log" index, so
``commit_index == -1`` means "nothing committed yet".

Persistent state (survives crash/restart): ``current_term``, ``voted_for``,
``log``.  Volatile state (reset on restart): role, ``commit_index``,
``last_applied``, the key-value state machine (rebuilt by replaying the
committed log), and leader bookkeeping.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

Command = dict[str, Any]


def set_command(key: str, value: Any) -> Command:
    return {"op": "set", "key": key, "value": value}


def delete_command(key: str) -> Command:
    return {"op": "delete", "key": key}


def noop_command() -> Command:
    return {"op": "noop"}


@dataclass(frozen=True)
class LogEntry:
    term: int
    command: Command

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Entry(t{self.term},{self.command!r})"


class Role(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass
class Message:
    """One Raft RPC (request or response)."""

    kind: str  # request_vote | request_vote_reply | append_entries | append_entries_reply
    src: int
    dst: int
    term: int
    # RequestVote
    last_log_index: int = -1
    last_log_term: int = 0
    vote_granted: bool = False
    # AppendEntries
    prev_log_index: int = -1
    prev_log_term: int = 0
    entries: tuple[LogEntry, ...] = ()
    leader_commit: int = -1
    success: bool = False
    match_index: int = -1
    conflict_index: int = -1
    conflict_term: int = -1


class RaftNode:
    def __init__(
        self,
        node_id: int,
        peers: list[int],
        rng: random.Random,
        election_timeout: tuple[int, int] = (15, 30),
        heartbeat_interval: int = 5,
    ) -> None:
        self.id = node_id
        self.peers = list(peers)
        self.rng = rng
        self.election_timeout_range = election_timeout
        self.heartbeat_interval = heartbeat_interval

        # --- persistent state ---
        self.current_term = 0
        self.voted_for: Optional[int] = None
        self.log: list[LogEntry] = []

        # --- volatile state ---
        self.role = Role.FOLLOWER
        self.commit_index = -1
        self.last_applied = -1
        self.kv: dict[str, Any] = {}
        # Full apply history (kept across restarts) for invariant checking.
        self.applied_history: dict[int, Command] = {}

        # --- leader volatile state ---
        self.next_index: dict[int, int] = {}
        self.match_index: dict[int, int] = {}
        self.votes_received: set[int] = set()

        self.alive = True
        self.known_leader: Optional[int] = None
        self._election_deadline = 0
        self._next_heartbeat = 0
        self.reset_election_timer(now=0)

    # ------------------------------------------------------------------ util
    @property
    def cluster_size(self) -> int:
        return len(self.peers) + 1

    @property
    def majority(self) -> int:
        return self.cluster_size // 2 + 1

    @property
    def last_log_index(self) -> int:
        return len(self.log) - 1

    @property
    def last_log_term(self) -> int:
        return self.log[-1].term if self.log else 0

    def reset_election_timer(self, now: int) -> None:
        lo, hi = self.election_timeout_range
        self._election_deadline = now + self.rng.randint(lo, hi)

    def _step_down(self, term: int, now: int) -> None:
        """Observe a higher term: become follower, clear vote (Raft §5.1)."""
        if term > self.current_term:
            self.current_term = term
            self.voted_for = None
        self.role = Role.FOLLOWER
        self.votes_received = set()
        self.reset_election_timer(now)

    # ------------------------------------------------------------- lifecycle
    def crash(self) -> None:
        self.alive = False

    def restart(self, now: int) -> None:
        """Restart with persistent state intact; volatile state rebuilt."""
        self.alive = True
        self.role = Role.FOLLOWER
        self.commit_index = -1
        self.last_applied = -1
        self.kv = {}
        self.votes_received = set()
        self.next_index = {}
        self.match_index = {}
        self.known_leader = None
        self.reset_election_timer(now)

    # ----------------------------------------------------------------- clock
    def tick(self, now: int) -> list[Message]:
        if not self.alive:
            return []
        if self.role is Role.LEADER:
            if now >= self._next_heartbeat:
                self._next_heartbeat = now + self.heartbeat_interval
                return self._broadcast_append_entries()
            return []
        if now >= self._election_deadline:
            return self._start_election(now)
        return []

    def _start_election(self, now: int) -> list[Message]:
        self.role = Role.CANDIDATE
        self.current_term += 1
        self.voted_for = self.id
        self.votes_received = {self.id}
        self.known_leader = None
        self.reset_election_timer(now)
        if len(self.votes_received) >= self.majority:  # single-node cluster
            return self._become_leader(now)
        return [
            Message(
                kind="request_vote",
                src=self.id,
                dst=peer,
                term=self.current_term,
                last_log_index=self.last_log_index,
                last_log_term=self.last_log_term,
            )
            for peer in self.peers
        ]

    def _become_leader(self, now: int) -> list[Message]:
        self.role = Role.LEADER
        self.known_leader = self.id
        self.next_index = {p: len(self.log) for p in self.peers}
        self.match_index = {p: -1 for p in self.peers}
        self._next_heartbeat = now + self.heartbeat_interval
        # No-op entry in the new term: lets the leader commit entries from
        # previous terms indirectly (Raft §5.4.2) and proves leadership.
        self.log.append(LogEntry(term=self.current_term, command=noop_command()))
        return self._broadcast_append_entries()

    # -------------------------------------------------------------- receiving
    def receive(self, msg: Message, now: int) -> list[Message]:
        if not self.alive:
            return []
        handler = {
            "request_vote": self._on_request_vote,
            "request_vote_reply": self._on_request_vote_reply,
            "append_entries": self._on_append_entries,
            "append_entries_reply": self._on_append_entries_reply,
        }[msg.kind]
        return handler(msg, now)

    def _log_is_up_to_date(self, last_log_term: int, last_log_index: int) -> bool:
        """Election restriction (Raft §5.4.1)."""
        if last_log_term != self.last_log_term:
            return last_log_term > self.last_log_term
        return last_log_index >= self.last_log_index

    def _on_request_vote(self, msg: Message, now: int) -> list[Message]:
        granted = False
        if msg.term >= self.current_term:
            if msg.term > self.current_term:
                self._step_down(msg.term, now)
            can_vote = self.voted_for is None or self.voted_for == msg.src
            if can_vote and self._log_is_up_to_date(msg.last_log_term, msg.last_log_index):
                granted = True
                self.voted_for = msg.src
                self.reset_election_timer(now)
        return [
            Message(
                kind="request_vote_reply",
                src=self.id,
                dst=msg.src,
                term=self.current_term,
                vote_granted=granted,
            )
        ]

    def _on_request_vote_reply(self, msg: Message, now: int) -> list[Message]:
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
            return []
        if self.role is not Role.CANDIDATE or msg.term != self.current_term:
            return []
        if msg.vote_granted:
            self.votes_received.add(msg.src)
            if len(self.votes_received) >= self.majority:
                return self._become_leader(now)
        return []

    def _on_append_entries(self, msg: Message, now: int) -> list[Message]:
        def reply(success: bool, **kw: Any) -> list[Message]:
            return [
                Message(
                    kind="append_entries_reply",
                    src=self.id,
                    dst=msg.src,
                    term=self.current_term,
                    success=success,
                    **kw,
                )
            ]

        if msg.term < self.current_term:
            return reply(False)

        # A legitimate leader for this term exists: step down and follow it.
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
        else:
            self.role = Role.FOLLOWER
            self.votes_received = set()
        self.known_leader = msg.src
        self.reset_election_timer(now)

        # Log-matching check on the entry preceding the new ones (§5.3).
        if msg.prev_log_index >= 0:
            if msg.prev_log_index > self.last_log_index:
                return reply(False, conflict_index=len(self.log), conflict_term=-1)
            actual_term = self.log[msg.prev_log_index].term
            if actual_term != msg.prev_log_term:
                conflict_index = msg.prev_log_index
                while conflict_index > 0 and self.log[conflict_index - 1].term == actual_term:
                    conflict_index -= 1
                return reply(False, conflict_index=conflict_index, conflict_term=actual_term)

        # Merge entries: overwrite any conflicting suffix, never committed.
        for offset, entry in enumerate(msg.entries):
            index = msg.prev_log_index + 1 + offset
            if index < len(self.log):
                if self.log[index].term != entry.term:
                    assert index > self.commit_index, "would overwrite committed entry"
                    del self.log[index:]
                    self.log.append(entry)
            else:
                self.log.append(entry)

        if msg.leader_commit > self.commit_index:
            self.commit_index = min(msg.leader_commit, self.last_log_index)
            self._apply_committed()

        match = msg.prev_log_index + len(msg.entries)
        return reply(True, match_index=match)

    def _on_append_entries_reply(self, msg: Message, now: int) -> list[Message]:
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
            return []
        if self.role is not Role.LEADER or msg.term != self.current_term:
            return []
        if msg.success:
            if msg.match_index > self.match_index.get(msg.src, -1):
                self.match_index[msg.src] = msg.match_index
                self.next_index[msg.src] = msg.match_index + 1
            if self._advance_commit_index():
                return self._broadcast_append_entries()
            return []
        # Fast backtracking using the follower's conflict hint (§5.3).
        next_idx = self.next_index.get(msg.src, len(self.log))
        if msg.conflict_term >= 0:
            # If leader has entries of conflict_term, jump past its last one.
            leader_indexes = [i for i, e in enumerate(self.log) if e.term == msg.conflict_term]
            next_idx = (leader_indexes[-1] + 1) if leader_indexes else msg.conflict_index
        elif msg.conflict_index >= 0:
            next_idx = msg.conflict_index
        else:
            next_idx -= 1
        self.next_index[msg.src] = max(0, min(next_idx, len(self.log)))
        return [self._append_entries_for(msg.src)]

    # ---------------------------------------------------------------- leader
    def client_command(self, command: Command, now: int) -> Optional[int]:
        """Append a client command. Returns its log index, or None if not leader."""
        if not self.alive or self.role is not Role.LEADER:
            return None
        self.log.append(LogEntry(term=self.current_term, command=copy.deepcopy(command)))
        index = self.last_log_index
        self._advance_commit_index()  # single-node / already-majority case
        return index

    def _append_entries_for(self, peer: int) -> Message:
        next_idx = self.next_index.get(peer, len(self.log))
        prev_index = next_idx - 1
        prev_term = self.log[prev_index].term if prev_index >= 0 else 0
        return Message(
            kind="append_entries",
            src=self.id,
            dst=peer,
            term=self.current_term,
            prev_log_index=prev_index,
            prev_log_term=prev_term,
            entries=tuple(self.log[next_idx:]),
            leader_commit=self.commit_index,
        )

    def _broadcast_append_entries(self) -> list[Message]:
        return [self._append_entries_for(peer) for peer in self.peers]

    def broadcast(self) -> list[Message]:
        """Force an immediate AppendEntries round (used after client writes)."""
        if self.role is Role.LEADER and self.alive:
            return self._broadcast_append_entries()
        return []

    def _advance_commit_index(self) -> bool:
        """Commit the highest current-term index replicated on a majority."""
        advanced = False
        for index in range(self.last_log_index, self.commit_index, -1):
            if self.log[index].term != self.current_term:
                continue  # only commit current-term entries directly (§5.4.2)
            replicas = 1 + sum(1 for m in self.match_index.values() if m >= index)
            if replicas >= self.majority:
                self.commit_index = index
                advanced = True
                break
        if advanced:
            self._apply_committed()
        return advanced

    # ------------------------------------------------------------ state machine
    def _apply_committed(self) -> None:
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            entry = self.log[self.last_applied]
            cmd = entry.command
            if cmd.get("op") == "set":
                self.kv[cmd["key"]] = copy.deepcopy(cmd["value"])
            elif cmd.get("op") == "delete":
                self.kv.pop(cmd["key"], None)
            # noop: no state change
            previous = self.applied_history.get(self.last_applied)
            assert previous is None or previous == cmd, (
                f"state machine safety violated at index {self.last_applied}"
            )
            self.applied_history[self.last_applied] = copy.deepcopy(cmd)
