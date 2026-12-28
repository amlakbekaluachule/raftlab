"""Cluster configuration and joint consensus (Raft dissertation, ch. 4).

A *configuration* is the set of servers that may vote and whose agreement
is required to commit an entry.  Membership changes use **joint
consensus**: the cluster passes through a joint configuration
``C_old,new`` in which an election or commit decision requires a majority
of ``C_old`` **and** a majority of ``C_new``.  Once ``C_old,new`` itself is
committed, the leader appends the plain ``C_new`` entry; once that is
committed the old configuration is retired.

Configurations travel inside the Raft log as special commands, so every
server learns about them through ordinary replication:

* ``{"op": "config", "voters": [...]}``       — a plain configuration.
* ``{"op": "config_joint", "old": [...], "new": [...]}`` — a joint one.

Per the dissertation, a server uses the *latest* configuration in its log
(committed or not) for all voting/commit decisions.  That rule is what
makes it safe to overlap the two phases: no server ever acts on a stale
configuration once it has seen a newer one.

This module is pure data + quorum arithmetic; it knows nothing about
transport or timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Union

from .raft_types import Command


@dataclass(frozen=True)
class Config:
    """A plain (non-joint) configuration: one set of voters."""

    voters: frozenset[int]

    def __post_init__(self) -> None:
        if not self.voters:
            raise ValueError("a configuration needs at least one voter")

    def union(self) -> frozenset[int]:
        return self.voters

    def contains(self, node_id: int) -> bool:
        return node_id in self.voters


@dataclass(frozen=True)
class JointConfig:
    """A joint configuration ``C_old,new`` used during a membership change."""

    old: frozenset[int]
    new: frozenset[int]

    def __post_init__(self) -> None:
        if not self.old or not self.new:
            raise ValueError("both sides of a joint configuration need voters")

    def union(self) -> frozenset[int]:
        return self.old | self.new

    def contains(self, node_id: int) -> bool:
        return node_id in self.old or node_id in self.new


Configuration = Union[Config, JointConfig]


def plain_config(voters: Iterable[int]) -> Config:
    return Config(frozenset(voters))


def joint_config(old: Iterable[int], new: Iterable[int]) -> JointConfig:
    return JointConfig(frozenset(old), frozenset(new))


def voter_union(config: Configuration) -> frozenset[int]:
    """Every server that is a voter in at least one side of ``config``."""
    return config.union()


def is_member(config: Configuration, node_id: int) -> bool:
    return config.contains(node_id)


def _is_majority(voters: frozenset[int], votes: frozenset[int]) -> bool:
    """Strict majority of ``voters`` present in ``votes``."""
    return 2 * len(voters & votes) > len(voters)


def is_quorum(config: Configuration, votes: Iterable[int]) -> bool:
    """Do ``votes`` constitute a quorum under ``config``?

    Plain configuration: a majority of its voters.  Joint configuration:
    a majority of the old voters **and** a majority of the new voters —
    this intersection property is what prevents two disjoint majorities
    from electing leaders or committing entries during a reconfiguration.
    """
    vote_set = frozenset(votes)
    if isinstance(config, JointConfig):
        return _is_majority(config.old, vote_set) and _is_majority(config.new, vote_set)
    return _is_majority(config.voters, vote_set)


def quorum_count_ok(config: Configuration, counts: dict[int, int], threshold: int) -> bool:
    """Quorum check over per-voter counters (e.g. ``match_index``).

    Returns True when, for every side of the configuration, a majority of
    its voters have ``counts[voter] >= threshold``.  Used by leaders to
    decide whether a log index is replicated on a quorum.
    """

    def side_ok(voters: frozenset[int]) -> bool:
        reached = sum(1 for v in voters if counts.get(v, -1) >= threshold)
        return 2 * reached > len(voters)

    if isinstance(config, JointConfig):
        return side_ok(config.old) and side_ok(config.new)
    return side_ok(config.voters)


def config_command(voters: Iterable[int]) -> Command:
    """Log command installing a plain configuration."""
    return {"op": "config", "voters": sorted(int(v) for v in voters)}


def joint_config_command(old: Iterable[int], new: Iterable[int]) -> Command:
    """Log command installing a joint configuration ``C_old,new``."""
    return {
        "op": "config_joint",
        "old": sorted(int(v) for v in old),
        "new": sorted(int(v) for v in new),
    }


def parse_config_command(command: Command) -> Optional[Configuration]:
    """Return the configuration a log command installs, or ``None``.

    Non-configuration commands (``set``/``delete``/``noop``) return None so
    callers can scan a log and keep the last configuration they saw.
    """
    op = command.get("op")
    if op == "config":
        return Config(frozenset(int(v) for v in command["voters"]))
    if op == "config_joint":
        return JointConfig(
            frozenset(int(v) for v in command["old"]),
            frozenset(int(v) for v in command["new"]),
        )
    return None


def describe(config: Configuration) -> str:
    """Human-readable rendering, used in timelines and reports."""
    if isinstance(config, JointConfig):
        return f"C{sorted(config.old)},C{sorted(config.new)} (joint)"
    return f"C{sorted(config.voters)}"
