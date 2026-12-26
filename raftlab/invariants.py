"""Raft safety invariants, checked against live nodes and run history.

Implements the four properties from the Raft paper (§5.4 / Figure 3):

* **Election Safety** — at most one leader per term.
* **Log Matching** — if two logs contain an entry with the same index and
  term, the logs are identical in all entries up to and including it.
* **State Machine Safety** — if a node has applied an entry at an index,
  no other node ever applies a different entry at that index.
* **Leader Completeness** — an entry committed in a given term is present
  in the log of every leader of any higher term.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .raft import LogEntry, RaftNode, Role


class InvariantViolation(AssertionError):
    pass


@dataclass
class History:
    """Facts observed over a run, used for cross-time invariant checks."""

    leaders_by_term: dict[int, set[int]] = field(default_factory=dict)
    committed: dict[int, tuple[LogEntry, int]] = field(default_factory=dict)  # index -> (entry, commit term)
    leader_logs: list[tuple[int, int, tuple[LogEntry, ...]]] = field(
        default_factory=list
    )  # (term, leader_id, log snapshot at election)

    def observe(self, nodes: list[RaftNode], seen_leaders: set[tuple[int, int]]) -> None:
        for node in nodes:
            if node.role is Role.LEADER:
                key = (node.current_term, node.id)
                self.leaders_by_term.setdefault(node.current_term, set()).add(node.id)
                if key not in seen_leaders:
                    seen_leaders.add(key)
                    self.leader_logs.append((node.current_term, node.id, tuple(node.log)))
            for index in range(node.commit_index + 1):
                entry = node.log[index]
                prior = self.committed.get(index)
                if prior is not None and prior[0] != entry:
                    raise InvariantViolation(
                        f"committed entry changed at index {index}: {prior[0]} vs {entry}"
                    )
                if prior is None:
                    self.committed[index] = (entry, node.current_term)


def check_election_safety(history: History) -> None:
    for term, leaders in history.leaders_by_term.items():
        if len(leaders) > 1:
            raise InvariantViolation(f"term {term} had multiple leaders: {sorted(leaders)}")


def check_log_matching(nodes: list[RaftNode]) -> None:
    for i, a in enumerate(nodes):
        for b in nodes[i + 1 :]:
            shared = min(len(a.log), len(b.log))
            for index in range(shared):
                if a.log[index].term == b.log[index].term:
                    if a.log[: index + 1] != b.log[: index + 1]:
                        raise InvariantViolation(
                            f"log matching violated: nodes {a.id}/{b.id} agree on term "
                            f"at index {index} but prefixes differ"
                        )
                    if a.log[index].command != b.log[index].command:
                        raise InvariantViolation(
                            f"same index/term, different command at {index} "
                            f"on nodes {a.id}/{b.id}"
                        )


def check_state_machine_safety(nodes: list[RaftNode]) -> None:
    applied: dict[int, object] = {}
    for node in nodes:
        for index, command in node.applied_history.items():
            if index in applied and applied[index] != command:
                raise InvariantViolation(
                    f"state machine safety violated at index {index}: "
                    f"{applied[index]!r} vs {command!r} (node {node.id})"
                )
            applied[index] = command


def check_leader_completeness(history: History) -> None:
    for term, leader_id, log_snapshot in history.leader_logs:
        for index, (entry, commit_term) in history.committed.items():
            if commit_term >= term:
                continue  # only leaders elected after the commit are constrained
            if index >= len(log_snapshot) or log_snapshot[index] != entry:
                raise InvariantViolation(
                    f"leader completeness violated: leader {leader_id} of term {term} "
                    f"is missing committed entry at index {index} ({entry})"
                )


def check_all(nodes: list[RaftNode], history: History) -> dict[str, bool]:
    """Run every invariant; raises InvariantViolation on failure."""
    check_election_safety(history)
    check_log_matching(nodes)
    check_state_machine_safety(nodes)
    check_leader_completeness(history)
    return {
        "election_safety": True,
        "log_matching": True,
        "state_machine_safety": True,
        "leader_completeness": True,
    }
