"""Raft safety invariants, checked against live nodes and run history.

Implements the properties from the Raft paper (§5.4 / Figure 3) plus the
append-only rule for leaders:

* **Election Safety** — at most one leader per term.  Because leaders are
  recorded globally (not per configuration), this also catches the
  split-brain failure joint consensus exists to prevent: two leaders in
  the same term elected by disjoint quorums of an old and a new
  configuration.
* **Leader Append-Only** — a leader never overwrites or truncates entries
  in its own log; within one term its log only grows by appends.
* **Log Matching** — if two logs contain an entry with the same index and
  term, the logs are identical in all entries up to and including it.
  Compared over *effective* logs, so snapshot-compacted prefixes count.
* **State Machine Safety** — if a node has applied an entry at an index,
  no other node ever applies a different entry at that index.
* **Leader Completeness** — an entry committed in a given term is present
  in the (effective) log of every leader of any higher term, including
  entries that leader holds only inside a snapshot.

These checks are *evidence gathered by testing*, not a proof: they can
only speak about the runs actually executed.  The chaos suite runs them
after every seed, and the mutant suite (raftlab.mutants) verifies they
actually fire when the protocol is deliberately broken.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    )  # (term, leader_id, effective log snapshot at election)
    # Longest log prefix each (node, term) leadership has ever shown; a
    # later, shorter or different log for the same leadership breaks
    # Leader Append-Only.
    leader_prefixes: dict[tuple[int, int], tuple[LogEntry, ...]] = field(default_factory=dict)

    def observe(self, nodes: list[RaftNode], seen_leaders: set[tuple[int, int]]) -> None:
        for node in nodes:
            if node.role is Role.LEADER:
                key = (node.current_term, node.id)
                self.leaders_by_term.setdefault(node.current_term, set()).add(node.id)
                effective = tuple(node.effective_entries())
                if key not in seen_leaders:
                    seen_leaders.add(key)
                    self.leader_logs.append((node.current_term, node.id, effective))
                prior = self.leader_prefixes.get(key)
                if prior is not None and effective[: len(prior)] != prior:
                    raise InvariantViolation(
                        f"leader append-only violated: node {node.id} in term "
                        f"{node.current_term} changed its own log prefix "
                        f"({len(prior)} entries were not preserved)"
                    )
                if prior is None or len(effective) > len(prior):
                    self.leader_prefixes[key] = effective
            for index in range(node.commit_index + 1):
                entry = node.entry_at(index)
                if entry is None:
                    raise InvariantViolation(
                        f"node {node.id} claims commit_index {node.commit_index} "
                        f"but has no entry at index {index}"
                    )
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


def check_leader_append_only(history: History) -> None:
    """Re-verify the append-only records gathered during observation.

    The live check runs inside :meth:`History.observe` (it needs the
    time series); this function exists so ``check_all`` has a uniform
    shape and so a hand-built history can be validated: any recorded
    leader log must extend the first prefix recorded for that leadership.
    """
    first_seen: dict[tuple[int, int], tuple[LogEntry, ...]] = {}
    for term, leader_id, snapshot in history.leader_logs:
        key = (leader_id, term)
        prior = first_seen.get(key)
        if prior is not None and snapshot[: len(prior)] != prior:
            raise InvariantViolation(
                f"leader append-only violated: node {leader_id} term {term} "
                "does not extend its earlier log"
            )
        if prior is None:
            first_seen[key] = snapshot


def check_log_matching(nodes: list[RaftNode]) -> None:
    effective = {node.id: node.effective_entries() for node in nodes}
    ids = [node.id for node in nodes]
    for pos, a_id in enumerate(ids):
        for b_id in ids[pos + 1 :]:
            a, b = effective[a_id], effective[b_id]
            shared = min(len(a), len(b))
            for index in range(shared):
                if a[index].term == b[index].term:
                    if a[: index + 1] != b[: index + 1]:
                        raise InvariantViolation(
                            f"log matching violated: nodes {a_id}/{b_id} agree on term "
                            f"at index {index} but prefixes differ"
                        )
                    if a[index].command != b[index].command:
                        raise InvariantViolation(
                            f"same index/term, different command at {index} "
                            f"on nodes {a_id}/{b_id}"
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
    check_leader_append_only(history)
    check_log_matching(nodes)
    check_state_machine_safety(nodes)
    check_leader_completeness(history)
    return {
        "election_safety": True,
        "leader_append_only": True,
        "log_matching": True,
        "state_machine_safety": True,
        "leader_completeness": True,
    }
