"""Linearizable reads: ReadIndex and leader-lease reads.

The contract under test: a read is served only when it is guaranteed to
reflect every write committed before the read began.  Anything less —
no leader, unconfirmed leadership, expired lease — must *reject* the
read, never serve a stale value.
"""

import pytest

from raftlab import Role, Simulator, set_command


def make_sim(nodes=5, seed=7, **kw):
    sim = Simulator(cluster_size=nodes, seed=seed, **kw)
    assert sim.wait_for_leader() is not None
    return sim


def write_and_commit(sim, key, value):
    result = sim.client_write(set_command(key, value))
    assert result is not None
    assert sim.wait_committed(result[1])
    sim.run(30)  # let the leader's state machine apply it everywhere
    return result


# ----------------------------------------------------------------- happy path
def test_readindex_returns_latest_committed_value():
    sim = make_sim()
    write_and_commit(sim, "color", "blue")
    read = sim.client_read("color", mode="readindex")
    assert read.ok and read.value == "blue"
    write_and_commit(sim, "color", "green")
    read = sim.client_read("color", mode="readindex")
    assert read.ok and read.value == "green"
    assert sim.metrics.reads_served == 2
    sim.check_invariants()


def test_lease_read_returns_latest_committed_value():
    sim = make_sim()
    write_and_commit(sim, "n", 41)
    read = sim.client_read("n", mode="lease")
    assert read.ok and read.value == 41
    sim.check_invariants()


def test_read_of_missing_key_is_ok_with_none_value():
    sim = make_sim()
    read = sim.client_read("never-written", mode="readindex")
    assert read.ok and read.value is None


def test_read_from_follower_is_rejected():
    sim = make_sim()
    write_and_commit(sim, "k", "v")
    follower = next(n for n in sim.nodes if n.role is not Role.LEADER)
    read = sim.client_read("k", mode="readindex", node_id=follower.id)
    assert not read.ok
    read = sim.client_read("k", mode="lease", node_id=follower.id)
    assert not read.ok


def test_reads_see_every_prior_write_in_order():
    sim = make_sim(nodes=3)
    for i in range(10):
        write_and_commit(sim, "counter", i)
        read = sim.client_read("counter", mode="readindex")
        assert read.ok and read.value == i
    sim.check_invariants()


# ------------------------------------------------------------- stale rejection
def test_isolated_leader_rejects_readindex_after_partition():
    sim = make_sim()
    leader = sim.leader()
    write_and_commit(sim, "v", "old")
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition([[leader.id], others])
    sim.run(60)
    # The majority side moves on and commits a newer value.
    assert sim.wait_for_leader() is not None
    write_and_commit(sim, "v", "new")
    # The isolated ex-leader must refuse to serve its stale "old".
    stale = sim.client_read("v", mode="readindex", node_id=leader.id,
                            max_ticks=200)
    assert not stale.ok
    # And the current leader serves the fresh value.
    fresh = sim.client_read("v", mode="readindex")
    assert fresh.ok and fresh.value == "new"
    sim.heal()
    sim.run(150)
    sim.check_invariants()


def test_isolated_leader_lease_expires():
    # CheckQuorum disabled so the ex-leader keeps its title: the *lease*
    # alone must stop it serving reads once quorum contact ages out.
    sim = make_sim(check_quorum_enabled=False)
    leader = sim.leader()
    write_and_commit(sim, "v", "old")
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition([[leader.id], others])
    sim.run(10)
    assert sim.nodes[leader.id].role is Role.LEADER  # still titled leader
    sim.run(200)  # lease (min election timeout) is long past
    stale = sim.client_read("v", mode="lease", node_id=leader.id)
    assert not stale.ok
    sim.heal()
    sim.run(100)
    sim.check_invariants()


def test_readindex_rejected_while_leader_cannot_confirm():
    # Asymmetric partition: the leader can *send* heartbeats but the
    # replies are black-holed, so its ReadIndex round can never confirm.
    sim = make_sim()
    leader = sim.leader()
    write_and_commit(sim, "v", 1)
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition_one_way(others, [leader.id])  # replies to leader die
    read = sim.client_read("v", mode="readindex", node_id=leader.id,
                           max_ticks=300)
    assert not read.ok
    sim.heal()
    sim.run(150)
    read = sim.client_read("v", mode="readindex")
    assert read.ok and read.value == 1
    sim.check_invariants()


def test_no_leader_no_read():
    sim = Simulator(cluster_size=3, seed=7)
    read = sim.client_read("anything", mode="readindex", max_ticks=50)
    # Either a leader emerged and served it (fine) or it was rejected;
    # the hard requirement is only that a *served* read is correct.
    if read.ok:
        assert read.value is None
    sim2 = make_sim(nodes=3)
    for node in sim2.nodes:
        sim2.crash(node.id)
    read = sim2.client_read("anything", mode="readindex", max_ticks=50)
    assert not read.ok


@pytest.mark.parametrize("seed", range(5))
def test_reads_interleaved_with_writes_and_partitions(seed):
    sim = make_sim(nodes=5, seed=50 + seed)
    write_and_commit(sim, "acct", 0)
    for round_no in range(3):
        leader = sim.leader()
        others = [n.id for n in sim.nodes if n.id != leader.id]
        sim.partition([[leader.id], others])
        sim.run(80)
        # Stale reads from the isolated leader are always rejected.
        stale = sim.client_read("acct", mode="readindex",
                                node_id=leader.id, max_ticks=150)
        assert not stale.ok
        sim.heal()
        sim.run(60)
        write_and_commit(sim, "acct", round_no + 1)
        read = sim.client_read("acct", mode="readindex")
        assert read.ok and read.value == round_no + 1
    sim.check_invariants()
