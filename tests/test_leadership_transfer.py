"""Leadership transfer (Raft dissertation §3.10, TimeoutNow).

The failure these tests exist to exclude is a *disruptive* handover:
leadership given to a server whose log is incomplete (its first act as
leader would be legal, but committed entries it lacks could be lost
under a later leader), a transfer that wedges the old leader so it
refuses writes forever, or a transferee whose election keeps being
postponed by the old leader's heartbeats until the order is pointless.
"""

from __future__ import annotations

import random

from raftlab import LogEntry, Message, RaftNode, Role, Simulator, set_command


def settled_sim(seed: int = 21, writes: int = 3) -> Simulator:
    sim = Simulator(cluster_size=3, seed=seed)
    assert sim.wait_for_leader() is not None
    for i in range(writes):
        result = sim.client_write(set_command(f"k{i}", i))
        assert result is not None and sim.wait_committed(result[1])
    sim.run_until(lambda s: s.converged(), max_ticks=2000)
    assert sim.converged()
    return sim


def test_transfer_hands_over_leadership_end_to_end():
    sim = settled_sim()
    old = sim.leader()
    assert old is not None
    target = next(n for n in sim.nodes if n.id != old.id)
    old_term = old.current_term

    msgs = old.transfer_leadership(target.id, sim._local(old.id))
    assert len(msgs) == 1 and msgs[0].kind == "timeout_now"
    assert old.stats["transfers_sent"] == 1

    # While the transfer is pending the old leader refuses new writes.
    assert old.client_command(set_command("nope", 1), sim._local(old.id)) is None

    # Deliver the order; the transferee campaigns on its next tick and
    # the simulator carries the election from there.
    assert target.receive(msgs[0], sim._local(target.id)) == []
    sim.run_until(lambda s: s.leader() is target, max_ticks=500)
    # Completion is counted when the new leader's first AppendEntries
    # reaches the old leader — give it a few ticks to arrive.
    sim.run(30)

    assert target.role is Role.LEADER
    assert target.current_term == old_term + 1
    assert old.role is Role.FOLLOWER
    assert old.stats["transfers_completed"] == 1

    # The cluster keeps working under the new leader, with history intact.
    result = sim.client_write(set_command("after", 99))
    assert result is not None and sim.wait_committed(result[1])
    sim.run_until(lambda s: s.converged(), max_ticks=2000)
    for node in sim.nodes:
        assert node.kv["after"] == 99 and node.kv["k0"] == 0
    sim.check_invariants()


def test_transfer_aborts_after_deadline_and_leadership_resumes():
    sim = settled_sim(seed=22)
    old = sim.leader()
    assert old is not None
    target = next(n for n in sim.nodes if n.id != old.id)
    msgs = old.transfer_leadership(target.id, sim._local(old.id))
    assert len(msgs) == 1
    # The TimeoutNow is never delivered (lost in the network).
    sim.run(200)
    assert old.role is Role.LEADER
    assert old.stats["transfers_aborted"] == 1
    assert old.stats["transfers_completed"] == 0
    # Writes are accepted again.
    result = sim.client_write(set_command("resumed", 1))
    assert result is not None and sim.wait_committed(result[1])
    sim.check_invariants()


def _fabricated_leader() -> RaftNode:
    rng = random.Random(5)
    node = RaftNode(0, [1, 2], rng)
    node.role = Role.LEADER
    node.current_term = 2
    node.log = [LogEntry(2, set_command("a", 1)), LogEntry(2, set_command("b", 2))]
    return node


def test_transfer_requires_caught_up_voter():
    leader = _fabricated_leader()
    leader.match_index = {1: 1, 2: 0}
    # Node 2 is a voter but lags one entry: not eligible.
    assert leader.transfer_leadership(2, now=10) == []
    # Node 1 holds every entry: eligible.
    msgs = leader.transfer_leadership(1, now=10)
    assert len(msgs) == 1 and msgs[0].dst == 1
    # A second transfer while one is pending is refused.
    assert leader.transfer_leadership(1, now=11) == []


def test_transfer_rejected_for_non_leader_self_and_non_voter():
    leader = _fabricated_leader()
    leader.match_index = {1: 1, 2: 1}
    assert leader.transfer_leadership(0, now=10) == []  # self
    assert leader.transfer_leadership(7, now=10) == []  # not a voter
    follower = RaftNode(1, [0, 2], random.Random(6))
    assert follower.transfer_leadership(2, now=10) == []  # not leader


def test_timeout_now_ignored_by_lagging_server():
    node = RaftNode(1, [0, 2], random.Random(7))
    node.current_term = 2
    order = Message(
        kind="timeout_now", src=0, dst=1, term=2,
        last_log_index=5, last_log_term=2,
    )
    assert node.receive(order, now=10) == []
    assert node._campaign_now is False
    node.tick(10_000)  # even a long-expired timer must not campaign early
    assert node.current_term == 2 and node.role is not Role.CANDIDATE


def test_timeout_now_makes_caught_up_server_campaign_immediately():
    node = RaftNode(1, [0, 2], random.Random(8))
    node.current_term = 2
    node.log = [LogEntry(2, set_command("a", 1)), LogEntry(2, set_command("b", 2))]
    order = Message(
        kind="timeout_now", src=0, dst=1, term=2,
        last_log_index=1, last_log_term=2,
    )
    assert node.receive(order, now=10) == []
    out = node.tick(10)
    assert node.role is Role.CANDIDATE and node.current_term == 3
    assert [m.kind for m in out] == ["request_vote", "request_vote"]
    # The old leader's heartbeat must not postpone the campaign: after
    # receiving TimeoutNow, an AppendEntries from the old leader leaves
    # the (already expired) election deadline untouched.
    node2 = RaftNode(2, [0, 1], random.Random(9))
    node2.current_term = 2
    node2.log = list(node.log)
    assert node2.receive(order.__class__(
        kind="timeout_now", src=0, dst=2, term=2,
        last_log_index=1, last_log_term=2), now=20) == []
    deadline = node2._election_deadline
    heartbeat = Message(
        kind="append_entries", src=0, dst=2, term=2,
        prev_log_index=1, prev_log_term=2, entries=(), leader_commit=1,
    )
    node2.receive(heartbeat, now=21)
    assert node2._election_deadline == deadline
