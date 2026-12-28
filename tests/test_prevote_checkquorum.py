"""PreVote and CheckQuorum (Raft dissertation §9.6 and §4.2.3).

PreVote: a server must win a term-less "pre-election" before it may
increment its term and campaign for real.  A disrupted (partitioned,
restart-looping) server therefore cannot inflate its term and depose a
healthy leader when it returns.

CheckQuorum: a leader that stops hearing from a quorum of its voters
steps down on its own, instead of wielding stale authority forever.
"""

import random

import pytest

from raftlab import Message, RaftNode, Role, Simulator, set_command


def make_sim(nodes=5, seed=7, **kw):
    sim = Simulator(cluster_size=nodes, seed=seed, **kw)
    assert sim.wait_for_leader() is not None
    return sim


def write_and_commit(sim, key, value):
    result = sim.client_write(set_command(key, value))
    assert result is not None
    assert sim.wait_committed(result[1])
    return result


# ------------------------------------------------------------------- PreVote
def test_isolated_server_term_does_not_inflate_with_prevote():
    sim = make_sim()
    victim = next(n for n in sim.nodes if n.role is not Role.LEADER)
    others = [n.id for n in sim.nodes if n.id != victim.id]
    term_before = victim.current_term
    sim.partition([[victim.id], others])
    sim.run(600)  # many election timeouts fire in there
    # It may *attempt* prevotes, but without a quorum it can never start
    # a real election, so its term is frozen.
    assert victim.current_term == term_before
    assert victim.role is not Role.LEADER
    stats = sim.aggregate_node_stats()
    assert stats["prevote_rounds"] > 0  # it really was trying
    sim.heal()
    sim.run(100)
    sim.check_invariants()


def test_isolated_server_term_inflates_without_prevote_control():
    # Control run proving the test above is meaningful: with PreVote
    # disabled, the same isolation *does* inflate the victim's term.
    sim = make_sim(prevote_enabled=False)
    victim = next(n for n in sim.nodes if n.role is not Role.LEADER)
    others = [n.id for n in sim.nodes if n.id != victim.id]
    term_before = victim.current_term
    sim.partition([[victim.id], others])
    sim.run(600)
    assert victim.current_term > term_before + 3


def test_returning_disrupted_server_does_not_depose_leader():
    sim = make_sim()
    leader = sim.leader()
    write_and_commit(sim, "stable", 1)
    victim = next(n for n in sim.nodes if n.id != leader.id)
    others = [n.id for n in sim.nodes if n.id != victim.id]
    sim.partition([[victim.id], others])
    sim.run(400)
    sim.heal()
    sim.run(150)
    # The healthy leader survived the victim's return: same node, and no
    # term bump was forced by the rejoining server.
    assert sim.nodes[leader.id].role is Role.LEADER
    assert sim.leader().id == leader.id
    write_and_commit(sim, "still", "works")
    sim.check_invariants()


def test_prevote_denied_while_leader_is_alive_and_contacted():
    rng = random.Random(5)
    follower = RaftNode(0, [1, 2], rng)
    follower.current_term = 4
    follower._last_leader_contact = 100  # heard from the leader just now
    ask = Message(kind="prevote", src=1, dst=0, term=5,
                  last_log_index=10, last_log_term=4)
    reply = follower.receive(ask, now=105)[0]
    assert reply.vote_granted is False
    # Once the leader has been silent for a full timeout, the same
    # candidate may proceed.
    reply = follower.receive(ask, now=100 + follower.election_timeout_range[0] + 1)[0]
    assert reply.vote_granted is True


def test_prevote_denied_for_stale_candidate_log():
    rng = random.Random(6)
    from raftlab import LogEntry

    voter = RaftNode(0, [1, 2], rng)
    voter.current_term = 2
    voter.log = [LogEntry(2, set_command("a", 1)), LogEntry(2, set_command("b", 2))]
    voter._last_leader_contact = -(10**9)  # no live leader
    stale = Message(kind="prevote", src=1, dst=0, term=3,
                    last_log_index=9, last_log_term=1)  # older last term
    assert voter.receive(stale, now=50)[0].vote_granted is False
    fresh = Message(kind="prevote", src=1, dst=0, term=3,
                    last_log_index=1, last_log_term=2)
    assert voter.receive(fresh, now=51)[0].vote_granted is True


def test_prevote_does_not_change_any_term_by_itself():
    sim = make_sim(nodes=3)
    terms = {n.id: n.current_term for n in sim.nodes}
    follower = next(n for n in sim.nodes if n.role is not Role.LEADER)
    # Force prevote rounds from one follower while the leader lives.
    follower._election_deadline = sim.now + 1
    sim.run(30)
    assert {n.id: n.current_term for n in sim.nodes} == terms


# --------------------------------------------------------------- CheckQuorum
def test_isolated_leader_steps_down_via_checkquorum():
    sim = make_sim()
    leader = sim.leader()
    write_and_commit(sim, "before", 1)
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition([[leader.id], others])
    # Within a bounded time the old leader must abdicate on its own.
    stepped_down = sim.run_until(
        lambda s: s.nodes[leader.id].role is not Role.LEADER, max_ticks=300
    )
    assert stepped_down
    assert sim.aggregate_node_stats()["checkquorum_stepdowns"] >= 1
    # The majority side elects a replacement and keeps making progress.
    assert sim.wait_for_leader() is not None
    assert sim.leader().id != leader.id
    write_and_commit(sim, "after", 2)
    sim.heal()
    sim.run(200)
    assert sim.converged()
    sim.check_invariants()


def test_healthy_leader_does_not_step_down():
    sim = make_sim()
    leader = sim.leader()
    sim.run(500)
    assert sim.nodes[leader.id].role is Role.LEADER
    assert sim.aggregate_node_stats()["checkquorum_stepdowns"] == 0


def test_leader_of_minority_partition_loses_quorum_but_majority_continues():
    sim = make_sim()
    leader = sim.leader()
    partner = next(n for n in sim.nodes if n.id != leader.id)
    majority = [n.id for n in sim.nodes if n.id not in (leader.id, partner.id)]
    sim.partition([[leader.id, partner.id], majority])
    sim.run(200)
    # 2 of 5 is not a quorum: the old leader abdicated.
    assert sim.nodes[leader.id].role is not Role.LEADER
    write_and_commit(sim, "majority-write", 1)
    sim.heal()
    sim.run(200)
    write_and_commit(sim, "healed", 2)
    sim.run(150)  # let the final commit index reach every voter
    assert sim.converged()
    sim.check_invariants()


def test_checkquorum_disabled_keeps_stale_leader_control():
    # Control: with CheckQuorum off, an isolated leader keeps its title
    # (it still cannot commit — that part is the quorum commit rule).
    sim = make_sim(check_quorum_enabled=False)
    leader = sim.leader()
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition([[leader.id], others])
    sim.run(200)
    assert sim.nodes[leader.id].role is Role.LEADER
    sim.heal()


@pytest.mark.parametrize("seed", range(6))
def test_prevote_checkquorum_under_chaos(seed):
    from raftlab import chaos_run

    sim = chaos_run(seed=seed, duration=1200)
    assert all(sim.check_invariants().values())
    assert sim.converged()
