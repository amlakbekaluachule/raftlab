"""Integration: membership changes *while* snapshotting is active.

test_membership.py reconfigures without compaction and
test_snapshots.py compacts without (much) reconfiguration.  The
combination is where the two mechanisms can disagree: a configuration
travels inside snapshots as well as inside log entries, so a server
that catches up by snapshot must learn the *current* configuration from
the snapshot, and a reconfiguration that spans a compaction boundary
must still satisfy joint consensus.  These tests drive exactly that
overlap, including crashes mid-change.
"""

import pytest

from raftlab import Simulator, set_command


def make_sim(nodes=3, seed=7, **kw):
    kw.setdefault("snapshot_threshold", 8)
    kw.setdefault("snapshot_chunk_bytes", 64)
    sim = Simulator(cluster_size=nodes, seed=seed, **kw)
    assert sim.wait_for_leader() is not None
    return sim


def write_and_commit(sim, key, value):
    result = sim.client_write(set_command(key, value))
    assert result is not None
    assert sim.wait_committed(result[1])
    return result


def test_grow_cluster_with_active_snapshotting():
    sim = make_sim(nodes=3)
    for i in range(30):
        write_and_commit(sim, f"pre{i}", i)
    assert sim.leader().last_included_index > 0  # compaction really happened

    new_server = sim.add_server()
    assert sim.reconfigure({0, 1, 2, new_server})
    for i in range(15):
        write_and_commit(sim, f"post{i}", i)
    # Format-v2 (JSON) snapshots are larger than the old pickle ones,
    # so the 64-byte-chunk transfer to the new server needs more
    # rounds to land; the budget covers transfer time, not a deadline.
    sim.run(600)

    node = sim.nodes[new_server]
    assert node.kv == sim.leader().kv
    assert sim.converged()
    sim.check_invariants()


def test_shrink_cluster_with_active_snapshotting():
    sim = make_sim(nodes=5)
    for i in range(25):
        write_and_commit(sim, f"k{i}", i)
    assert sim.reconfigure({0, 1, 2})
    # If the old leader was among the removed servers it steps down;
    # wait for a leader among the survivors before writing again.
    assert sim.wait_for_leader() is not None
    for i in range(10):
        write_and_commit(sim, f"after{i}", i)
    sim.run(300)
    leader = sim.leader()
    for node_id in (0, 1, 2):
        assert sim.nodes[node_id].kv == leader.kv
    assert sim.converged()
    sim.check_invariants()


def test_crash_during_reconfiguration_with_snapshots():
    sim = make_sim(nodes=3)
    for i in range(20):
        write_and_commit(sim, f"w{i}", i)
    new_server = sim.add_server()
    # Start the joint phase, then crash a voter before it finishes.
    index = sim.begin_reconfiguration({0, 1, 2, new_server})
    assert index is not None
    victim = next(n for n in sim.nodes if n.id not in (sim.leader().id, new_server))
    sim.crash(victim.id)
    sim.run(400)
    sim.restart(victim.id)
    assert sim.finish_reconfiguration({0, 1, 2, new_server}) is not None
    sim.run(400)
    assert sim.nodes[new_server].kv == sim.leader().kv
    assert sim.converged()
    sim.check_invariants()


def test_removed_server_restarts_and_stays_out():
    """A server removed from the configuration, then crashed and
    restarted after further compaction, must not rejoin as a voter or
    disrupt the cluster — its snapshot-era configuration is stale."""
    sim = make_sim(nodes=5)
    for i in range(20):
        write_and_commit(sim, f"r{i}", i)
    removed = 4
    assert sim.reconfigure({0, 1, 2, 3})
    sim.crash(removed)
    for i in range(15):
        write_and_commit(sim, f"more{i}", i)
    sim.restart(removed)
    sim.run(400)
    leader = sim.leader()
    assert leader is not None and leader.id != removed
    assert sim.converged()
    sim.check_invariants()


def test_snapshot_carries_the_new_configuration_to_a_late_joiner():
    """Grow the cluster, compact past the configuration entries, then
    add another server: the only way it can learn the current
    configuration is from a snapshot."""
    sim = make_sim(nodes=3)
    for i in range(20):
        write_and_commit(sim, f"a{i}", i)
    fourth = sim.add_server()
    assert sim.reconfigure({0, 1, 2, fourth})
    for i in range(25):
        write_and_commit(sim, f"b{i}", i)
    # The config entries are now behind the compaction boundary.
    assert sim.leader().last_included_index > 0
    fifth = sim.add_server()
    assert sim.reconfigure({0, 1, 2, fourth, fifth})
    sim.run(300)
    assert sim.nodes[fifth].kv == sim.leader().kv
    assert sim.nodes[fifth].last_included_index > 0
    assert sim.converged()
    sim.check_invariants()


@pytest.mark.parametrize("seed", [3, 11, 19, 28, 42])
def test_reconfiguration_with_snapshotting_sweep(seed):
    """Seeded sweep: writes, a grow, more writes, a shrink, invariants
    and convergence checked at every stage."""
    sim = make_sim(nodes=3, seed=seed)
    for i in range(18):
        write_and_commit(sim, f"s{i}", i)
    sim.check_invariants()
    new_server = sim.add_server()
    assert sim.reconfigure({0, 1, 2, new_server})
    for i in range(12):
        write_and_commit(sim, f"t{i}", i)
    sim.check_invariants()
    assert sim.reconfigure({1, 2, new_server})
    sim.run(300)
    assert sim.converged()
    sim.check_invariants()
    leader = sim.leader()
    for node_id in (1, 2, new_server):
        assert sim.nodes[node_id].kv == leader.kv
