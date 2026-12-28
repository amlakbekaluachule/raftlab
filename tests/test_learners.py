"""Learner nodes: non-voting members and safe promotion.

A learner receives replication and applies committed entries but never
votes, never campaigns, and never counts toward a quorum.  It is the
safe on-ramp for a new server: catch up as a learner, then promote
through joint consensus once the log is replicated.  These tests pin
each half of that contract — what a learner *does* get (the log, the
state machine) and what it must never contribute (a vote, a quorum, an
election).
"""

from __future__ import annotations

import random

import pytest

from raftlab.config import (
    Config,
    JointConfig,
    config_command,
    is_quorum,
    joint_config_command,
    learner_set,
    member_union,
    parse_config_command,
    voter_union,
)
from raftlab.raft import Message, RaftNode, Role
from raftlab.raft_types import set_command
from raftlab.simulator import Simulator


def test_config_commands_carry_learners():
    parsed = parse_config_command(config_command([0, 1, 2], learners=[3]))
    assert isinstance(parsed, Config)
    assert parsed.voters == frozenset({0, 1, 2})
    assert parsed.learners == frozenset({3})
    # Commands written before learners existed keep their exact shape
    # and parse with an empty learner set.
    assert config_command([0, 1, 2]) == {"op": "config", "voters": [0, 1, 2]}
    parsed = parse_config_command({"op": "config", "voters": [0, 1]})
    assert parsed is not None and parsed.learners == frozenset()
    parsed = parse_config_command(joint_config_command([0, 1], [0, 1, 2], learners=[3]))
    assert isinstance(parsed, JointConfig) and parsed.learners == frozenset({3})


def test_config_rejects_voter_learner_overlap():
    with pytest.raises(ValueError):
        Config(frozenset({0, 1}), frozenset({1}))
    with pytest.raises(ValueError):
        JointConfig(frozenset({0}), frozenset({0, 1}), frozenset({1}))


def test_learners_never_count_for_quorum():
    config = Config(frozenset({0, 1, 2}), frozenset({3, 4}))
    assert member_union(config) == frozenset({0, 1, 2, 3, 4})
    assert not is_quorum(config, {0, 3, 4})  # one voter + all learners
    assert is_quorum(config, {0, 1, 3})  # two voters; learner irrelevant


def test_learner_node_never_campaigns_and_never_votes():
    rng = random.Random(5)
    learner = RaftNode(
        3,
        [0, 1, 2],
        rng,
        initial_config=Config(frozenset({0, 1, 2}), frozenset({3})),
    )
    assert learner._is_learner() and not learner._is_voter()
    for now in range(0, 5000, 37):
        learner.tick(now)
        assert learner.role is Role.FOLLOWER
    replies = learner.receive(
        Message(
            kind="request_vote", src=0, dst=3, term=1,
            last_log_index=10, last_log_term=1,
        ),
        now=6000,
    )
    assert len(replies) == 1 and replies[0].vote_granted is False


def test_learner_receives_and_applies_the_log():
    sim = Simulator(cluster_size=3, seed=21)
    sim.wait_for_leader()
    learner_id = sim.add_learner()
    assert learner_id is not None
    learner = sim.nodes[learner_id]
    assert learner_id in learner_set(sim.current_config())
    assert learner_id not in voter_union(sim.current_config())
    for i in range(4):
        result = sim.client_write(set_command(f"k{i}", i))
        assert result and sim.wait_committed(result[1])
    sim.run_until(lambda s: len(s.nodes[learner_id].kv) >= 4, max_ticks=2000)
    leader = sim.leader()
    assert leader is not None
    assert learner.kv == {f"k{i}": i for i in range(4)}
    assert learner.role is Role.FOLLOWER
    sim.check_invariants()


def test_learner_does_not_count_toward_commit():
    sim = Simulator(cluster_size=3, seed=22)
    leader = sim.wait_for_leader()
    assert leader is not None
    learner_id = sim.add_learner()
    assert learner_id is not None
    base = sim.client_write(set_command("base", 1))
    assert base and sim.wait_committed(base[1])
    others = [n.id for n in sim.nodes if n.id not in (leader.id, learner_id)]
    assert len(others) == 2
    # Minority partition: leader + learner on one side, both remaining
    # voters on the other.  The entry reaches leader + learner — two
    # servers, but only one *voter*.
    sim.partition([[leader.id, learner_id], others])
    ghost = sim.client_write(set_command("ghost", "minority"), node_id=leader.id)
    assert ghost is not None
    sim.run(200)
    learner = sim.nodes[learner_id]
    assert learner.last_log_index >= ghost[1]  # it *has* the entry…
    assert leader.commit_index < ghost[1]  # …but it is not committed
    assert learner.commit_index < ghost[1]
    sim.heal()
    sim.run(300)
    sim.check_invariants()


def test_learner_catches_up_via_snapshot():
    sim = Simulator(cluster_size=3, seed=23, snapshot_threshold=5)
    sim.wait_for_leader()
    for i in range(12):
        result = sim.client_write(set_command(f"k{i}", i))
        assert result and sim.wait_committed(result[1])
    leader = sim.leader()
    assert leader is not None and leader.last_included_index >= 5
    learner_id = sim.add_learner()
    assert learner_id is not None
    learner = sim.nodes[learner_id]
    sim.run_until(lambda s: s.nodes[learner_id].last_applied >= 11, max_ticks=3000)
    assert learner.last_included_index > 0  # it was brought up by snapshot
    assert learner.stats["snapshot_installs"] >= 1
    assert learner.kv == {f"k{i}": i for i in range(12)}


def test_promotion_through_joint_consensus():
    sim = Simulator(cluster_size=5, seed=24)
    sim.wait_for_leader()
    learner_id = sim.add_learner()
    assert learner_id is not None
    for i in range(3):
        result = sim.client_write(set_command(f"k{i}", i))
        assert result and sim.wait_committed(result[1])
    sim.run_until(lambda s: len(s.nodes[learner_id].kv) >= 3, max_ticks=2000)
    assert sim.promote_learner(learner_id)
    config = sim.current_config()
    assert learner_id in voter_union(config)
    assert learner_id not in learner_set(config)
    # The promoted node now counts.  Six voters need four for a quorum;
    # crash the leader and one original voter and exactly four voters
    # remain alive — the promoted node among them.  A write can only
    # commit if the promoted node's copy counts toward the quorum.
    leader = sim.leader()
    assert leader is not None
    victim = next(
        n.id for n in sim.nodes if n.id not in (leader.id, learner_id)
    )
    sim.crash(leader.id)
    sim.crash(victim)
    result = None
    for _ in range(20):
        sim.wait_for_leader()
        result = sim.client_write(set_command("after", "promotion"))
        if result and sim.wait_committed(result[1], max_ticks=1000):
            break
    assert result and sim.is_committed(result[1])
    # Its copy was one of the four the quorum counted; the commit
    # notification reaches it a few ticks later.
    sim.run_until(
        lambda s: s.nodes[learner_id].last_applied >= result[1], max_ticks=1000
    )
    assert sim.nodes[learner_id].kv["after"] == "promotion"
    sim.check_invariants()


def test_promoted_node_can_lead():
    sim = Simulator(cluster_size=3, seed=25)
    sim.wait_for_leader()
    learner_id = sim.add_learner()
    assert learner_id is not None
    assert sim.promote_learner(learner_id)
    leader = sim.leader()
    assert leader is not None
    sim.crash(leader.id)
    # Drain in-flight heartbeats from the dead leader first: one landing
    # after the deadlines are set would legitimately reset a parked
    # timer.  Then make the promoted node the only plausible candidate.
    sim.run(10)
    promoted = sim.nodes[learner_id]
    promoted._election_deadline = sim.now + 1
    for node in sim.nodes:
        if node.id not in (leader.id, learner_id) and node.alive:
            node._election_deadline = sim.now + 100_000
    sim.run_until(
        lambda s: s.nodes[learner_id].role is Role.LEADER, max_ticks=2000
    )
    assert promoted.role is Role.LEADER


def test_removed_learner_stops_receiving():
    sim = Simulator(cluster_size=3, seed=26)
    sim.wait_for_leader()
    learner_id = sim.add_learner()
    assert learner_id is not None
    result = sim.client_write(set_command("a", 1))
    assert result and sim.wait_committed(result[1])
    learner = sim.nodes[learner_id]
    sim.run_until(lambda s: s.nodes[learner_id].last_applied >= result[1], 2000)
    index = sim.set_learners(set())
    assert index is not None and sim.wait_committed(index)
    sim.run(100)
    frozen_at = learner.last_log_index
    for i in range(3):
        result = sim.client_write(set_command(f"b{i}", i))
        assert result and sim.wait_committed(result[1])
    sim.run(200)
    assert learner.last_log_index == frozen_at
    assert learner_id not in learner_set(sim.current_config())
