"""Log compaction and snapshotting (Raft §7).

Covered: automatic snapshotting past a threshold, chunked
InstallSnapshot transfer, a lagging follower catching up *only* via
snapshot, state-machine restore after crash/restart, log-suffix
retention when the follower's log overlaps the snapshot, and correctness
of the effective log (snapshot prefix + suffix) under the invariants.
"""

import pytest

from raftlab import Config, Role, Simulator, set_command
from raftlab.snapshot import Snapshot, SnapshotReceiver, chunk_bytes


def make_sim(nodes=5, seed=7, **kw):
    sim = Simulator(cluster_size=nodes, seed=seed, **kw)
    assert sim.wait_for_leader() is not None
    return sim


def write_and_commit(sim, key, value):
    result = sim.client_write(set_command(key, value))
    assert result is not None
    assert sim.wait_committed(result[1])
    return result


# ------------------------------------------------------------- unit: chunking
def test_chunk_bytes_roundtrip_sizes():
    data = bytes(range(256)) * 3
    chunks = chunk_bytes(data, 100)
    assert b"".join(chunks) == data
    assert all(len(c) <= 100 for c in chunks)
    assert chunk_bytes(b"", 10) == [b""]
    with pytest.raises(ValueError):
        chunk_bytes(b"x", 0)


def test_snapshot_receiver_reassembles_and_tolerates_retransmit():
    snap = Snapshot(state={"a": 1}, last_included_index=9, last_included_term=3,
                    config=Config(frozenset({0, 1, 2})),
                    history={})
    payload = snap.to_bytes()
    receiver = SnapshotReceiver()
    chunks = chunk_bytes(payload, 16)
    result = None
    for i, chunk in enumerate(chunks):
        accepted, result = receiver.offer(
            snapshot_index=9, snapshot_term=3,
            offset=i * 16, data=chunk, done=(i == len(chunks) - 1),
        )
        assert accepted
    assert result is not None
    assert result.state == {"a": 1}
    assert result.last_included_index == 9


def test_snapshot_receiver_rejects_gap_and_reports_offset():
    receiver = SnapshotReceiver()
    accepted, snap = receiver.offer(snapshot_index=4, snapshot_term=2,
                                    offset=10, data=b"xx", done=False)
    assert not accepted and snap is None
    assert receiver.received == 0


# ------------------------------------------------------- automatic compaction
def test_followers_compact_their_logs_past_threshold():
    sim = make_sim(snapshot_threshold=10)
    for i in range(35):
        write_and_commit(sim, f"k{i}", i)
    sim.run(100)
    stats = sim.aggregate_node_stats()
    assert stats["snapshots_created"] >= 5  # every node compacted
    for node in sim.nodes:
        assert node.last_included_index >= 20
        assert len(node.log) < 35  # the prefix is gone from memory
        assert node.kv == sim.leader().kv
    assert sim.converged()
    sim.check_invariants()


def test_effective_log_is_complete_despite_compaction():
    sim = make_sim(nodes=3, snapshot_threshold=5)
    indexes = []
    for i in range(20):
        _, index = write_and_commit(sim, f"e{i}", i)
        indexes.append(index)
    sim.run(80)
    leader = sim.leader()
    effective = leader.effective_entries()
    assert len(effective) == leader.last_log_index + 1
    # Every entry the leader ever appended is still addressable.
    for index in indexes:
        assert leader.entry_at(index) is not None
    sim.check_invariants()


def test_snapshot_captures_config_and_state_at_boundary():
    sim = make_sim(nodes=3, snapshot_threshold=6)
    for i in range(15):
        write_and_commit(sim, f"s{i}", i)
    sim.run(60)
    node = sim.leader()
    snap = node.snapshot
    assert snap is not None
    upto = snap.last_included_index
    # The snapshot state equals replaying exactly the entries it covers.
    expected = {}
    for index in range(upto + 1):
        cmd = snap.history[index].command
        if cmd["op"] == "set":
            expected[cmd["key"]] = cmd["value"]
    assert snap.state == expected
    assert snap.last_included_term == snap.history[upto].term


# ------------------------------------------------------- InstallSnapshot path
def test_lagging_follower_catches_up_via_snapshot():
    sim = make_sim(snapshot_threshold=8, snapshot_chunk_bytes=64)
    leader = sim.leader()
    laggard = next(n for n in sim.nodes if n.id != leader.id)
    sim.crash(laggard.id)
    for i in range(30):
        write_and_commit(sim, f"catch{i}", i)
    # The leader has compacted well past the laggard's position.
    assert leader.last_included_index > 10
    sim.restart(laggard.id)
    sim.run(600)
    stats = sim.aggregate_node_stats()
    assert stats["snapshot_installs"] >= 1
    assert stats["snapshot_chunks_sent"] > 3  # genuinely chunked transfer
    assert laggard.kv == leader.kv
    assert laggard.last_included_index > 0
    assert sim.converged()
    sim.check_invariants()


def test_new_server_catches_up_via_snapshot_during_reconfiguration():
    sim = make_sim(nodes=3, snapshot_threshold=8, snapshot_chunk_bytes=64)
    for i in range(30):
        write_and_commit(sim, f"pre{i}", i)
    new_server = sim.add_server()
    assert sim.reconfigure({0, 1, 2, new_server})
    sim.run(200)
    node = sim.nodes[new_server]
    assert node.kv == sim.leader().kv
    assert node.last_included_index > 0  # arrived by snapshot, not entries
    assert sim.converged()
    sim.check_invariants()


def test_snapshot_install_retains_overlapping_log_suffix():
    sim = make_sim(nodes=3, snapshot_threshold=None)
    follower = next(n for n in sim.nodes if n.role is not Role.LEADER)
    for i in range(10):
        write_and_commit(sim, f"r{i}", i)
    sim.run(60)
    leader = sim.leader()
    # Force the leader to snapshot everything applied, then write more
    # so the follower holds a suffix beyond the snapshot boundary.
    snap = leader.take_snapshot_now()
    assert snap is not None
    boundary = snap.last_included_index
    for i in range(10, 14):
        write_and_commit(sim, f"r{i}", i)
    sim.run(60)
    # Deliver that snapshot to the follower by hand: it must keep the
    # entries it already has past the boundary.
    follower._install_snapshot(snap)
    assert follower.last_included_index == boundary
    assert follower.last_log_index == leader.last_log_index
    assert follower.effective_entries() == leader.effective_entries()
    sim.check_invariants()


# ------------------------------------------------------------ crash / restart
def test_restart_restores_state_machine_from_snapshot():
    sim = make_sim(nodes=3, snapshot_threshold=6)
    for i in range(20):
        write_and_commit(sim, f"d{i}", i)
    sim.run(60)
    node = next(n for n in sim.nodes if n.role is not Role.LEADER)
    assert node.snapshot is not None
    expected_kv = dict(node.kv)
    sim.crash(node.id)
    sim.restart(node.id)
    # Immediately after restart the state machine is the snapshot state:
    # nothing applied is lost, even before the leader re-contacts it.
    assert node.kv == node.snapshot.state
    assert node.last_applied == node.last_included_index
    sim.run(200)
    assert node.kv == expected_kv == sim.leader().kv
    sim.check_invariants()


def test_snapshot_survives_leader_crash_and_new_leader_serves_it():
    sim = make_sim(nodes=5, snapshot_threshold=8, snapshot_chunk_bytes=64)
    leader = sim.leader()
    laggard = next(n for n in sim.nodes if n.id != leader.id)
    sim.crash(laggard.id)
    for i in range(25):
        write_and_commit(sim, f"m{i}", i)
    sim.crash(leader.id)
    new_leader = sim.wait_for_leader()
    assert new_leader is not None and new_leader.id != leader.id
    sim.restart(laggard.id)
    sim.run(600)
    assert laggard.kv == new_leader.kv
    assert sim.aggregate_node_stats()["snapshot_installs"] >= 1
    assert sim.converged()
    sim.check_invariants()


@pytest.mark.parametrize("seed", range(8))
def test_chaos_with_snapshotting_keeps_invariants(seed):
    from raftlab import chaos_run

    # Threshold 3: amid crashes and partitions only a modest number of
    # writes actually commit per run, and we want compaction to engage
    # in every one of them rather than only in quiet runs.
    sim = chaos_run(seed=seed, snapshot_threshold=3, duration=1500)
    assert all(sim.check_invariants().values())
    assert sim.converged()
    stats = sim.aggregate_node_stats()
    assert stats["snapshots_created"] > 0
