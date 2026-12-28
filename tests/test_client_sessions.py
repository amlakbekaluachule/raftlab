"""Client sessions: exactly-once semantics (Raft dissertation §8).

The failure these tests exist to exclude is the *duplicate execution*:
a client submits a request, the entry commits, but the reply is lost —
so the client retries, a (possibly different) leader appends a second
entry for the same request, and a non-idempotent operation runs twice.
With session envelopes, the retry carries the same ``(client_id, seq)``
and the state machine returns the recorded result instead of
re-executing.  ``append`` is the workload throughout precisely because
it is not idempotent: a double execution is visible as a duplicated
list element.
"""

from __future__ import annotations

import pytest

from raftlab.network import NetworkConfig
from raftlab.raft_types import append_command, delete_command, set_command
from raftlab.simulator import Simulator


def settled_cluster(sim: Simulator) -> None:
    """Run until every alive voter has applied the same state."""
    sim.run_until(lambda s: s.converged(), max_ticks=2000)
    assert sim.converged()


def test_append_command_is_not_idempotent_without_sessions():
    # Control: raw appends really do execute per entry — otherwise the
    # dedup tests below would be vacuous.
    sim = Simulator(cluster_size=3, seed=11)
    sim.wait_for_leader()
    for _ in range(2):
        result = sim.client_write(append_command("xs", "a"))
        assert result and sim.wait_committed(result[1])
    settled_cluster(sim)
    for node in sim.nodes:
        assert node.kv["xs"] == ["a", "a"]


def test_session_write_records_result_and_applies_once():
    sim = Simulator(cluster_size=3, seed=12)
    sim.wait_for_leader()
    result = sim.client_session_write("client-a", 0, append_command("xs", "x"))
    assert result is not None
    found, value = sim.wait_session_result("client-a", 0)
    assert found and value == 1  # append returns the new list length
    settled_cluster(sim)
    for node in sim.nodes:
        assert node.kv["xs"] == ["x"]
        # Every replica records the same result for the same pair.
        assert node.session_result("client-a", 0) == (True, 1)


def test_duplicate_retry_entry_executes_once():
    # The retry is a second log entry with the same (client, seq) — the
    # exact shape of a retry after a lost reply.
    sim = Simulator(cluster_size=3, seed=13)
    sim.wait_for_leader()
    for _ in range(2):
        result = sim.client_session_write("client-a", 0, append_command("xs", "x"))
        assert result and sim.wait_committed(result[1])
    found, value = sim.wait_session_result("client-a", 0)
    assert found and value == 1
    settled_cluster(sim)
    for node in sim.nodes:
        assert node.kv["xs"] == ["x"]


def test_retry_after_leader_change_executes_once():
    sim = Simulator(cluster_size=3, seed=14)
    leader = sim.wait_for_leader()
    assert leader is not None
    result = sim.client_session_write("client-a", 0, append_command("xs", "x"))
    assert result and sim.wait_committed(result[1])
    # The client never learned the result; the leader dies; the client
    # retries the same (client, seq) against the new leader.
    sim.crash(leader.id)
    new_leader = sim.wait_for_leader()
    assert new_leader is not None and new_leader.id != leader.id
    retry = sim.client_session_write("client-a", 0, append_command("xs", "x"))
    assert retry and sim.wait_committed(retry[1])
    found, value = sim.wait_session_result("client-a", 0)
    assert found and value == 1
    # The next sequence number proceeds normally.
    nxt = sim.client_session_write("client-a", 1, append_command("xs", "y"))
    assert nxt and sim.wait_committed(nxt[1])
    found, value = sim.wait_session_result("client-a", 1)
    assert found and value == 2
    settled_cluster(sim)
    for node in sim.nodes:
        if node.alive:
            assert node.kv["xs"] == ["x", "y"]


def test_set_and_delete_session_results_are_recorded():
    sim = Simulator(cluster_size=3, seed=15)
    sim.wait_for_leader()
    assert sim.client_session_write("c", 0, set_command("k", 41)) is not None
    assert sim.wait_session_result("c", 0) == (True, 41)
    assert sim.client_session_write("c", 1, delete_command("k")) is not None
    assert sim.wait_session_result("c", 1) == (True, True)  # key existed
    # Retrying the delete returns the *original* result (True), even
    # though the key is long gone — the answer is about the first
    # execution, not about current state.
    retry = sim.client_session_write("c", 1, delete_command("k"))
    assert retry and sim.wait_committed(retry[1])
    assert sim.wait_session_result("c", 1) == (True, True)
    assert sim.client_session_write("c", 2, delete_command("k")) is not None
    assert sim.wait_session_result("c", 2) == (True, False)  # now absent


def test_sessions_of_different_clients_are_independent():
    sim = Simulator(cluster_size=3, seed=16)
    sim.wait_for_leader()
    assert sim.client_session_write("alice", 0, append_command("xs", "a")) is not None
    assert sim.client_session_write("bob", 0, append_command("xs", "b")) is not None
    assert sim.wait_session_result("alice", 0) == (True, 1)
    assert sim.wait_session_result("bob", 0) == (True, 2)
    settled_cluster(sim)
    for node in sim.nodes:
        assert node.kv["xs"] == ["a", "b"]


def test_session_table_survives_snapshot_and_restart():
    sim = Simulator(cluster_size=3, seed=17, snapshot_threshold=4)
    sim.wait_for_leader()
    for seq in range(6):
        result = sim.client_session_write(
            "client-a", seq, append_command("xs", f"v{seq}")
        )
        assert result and sim.wait_committed(result[1])
    assert sim.wait_session_result("client-a", 5) == (True, 6)
    # Snapshots have folded the early entries on at least the leader.
    leader = sim.leader()
    assert leader is not None and leader.last_included_index >= 0
    assert any(n.last_included_index >= 3 for n in sim.nodes)
    # Restart every node: session state must come back from snapshots /
    # log replay, and a retry of an old pair must still dedup.
    for node in list(sim.nodes):
        sim.crash(node.id)
    for node in list(sim.nodes):
        sim.restart(node.id)
    sim.wait_for_leader()
    retry = sim.client_session_write("client-a", 2, append_command("xs", "v2"))
    assert retry and sim.wait_committed(retry[1])
    assert sim.wait_session_result("client-a", 2) == (True, 3)
    settled_cluster(sim)
    for node in sim.nodes:
        assert node.kv["xs"] == [f"v{i}" for i in range(6)]


def test_session_dedup_survives_snapshot_install_on_follower():
    # A follower that missed the original entries and receives them via
    # a snapshot must still dedup a later retry: the session table is
    # part of the snapshot.
    sim = Simulator(cluster_size=3, seed=18, snapshot_threshold=3)
    leader = sim.wait_for_leader()
    assert leader is not None
    lagging = next(n for n in sim.nodes if n.id != leader.id)
    sim.crash(lagging.id)
    for seq in range(5):
        result = sim.client_session_write(
            "client-a", seq, append_command("xs", f"v{seq}")
        )
        assert result and sim.wait_committed(result[1])
    assert sim.wait_session_result("client-a", 4) == (True, 5)
    sim.restart(lagging.id)
    sim.run_until(lambda s: s.nodes[lagging.id].last_applied >= 4, max_ticks=2000)
    assert sim.nodes[lagging.id].session_result("client-a", 4) == (True, 5)
    retry = sim.client_session_write("client-a", 4, append_command("xs", "v4"))
    assert retry and sim.wait_committed(retry[1])
    settled_cluster(sim)
    for node in sim.nodes:
        if node.alive:
            assert node.kv["xs"] == [f"v{i}" for i in range(5)]


def test_session_retries_under_duplicating_lossy_network():
    # End-to-end: a client that retries every request once (whether or
    # not the first attempt landed) over a duplicating, lossy network
    # still observes each append exactly once.
    sim = Simulator(
        cluster_size=5,
        seed=19,
        network=NetworkConfig(
            min_delay=1, max_delay=5, drop_probability=0.05,
            duplicate_probability=0.3,
        ),
        record_timeline=False,
    )
    sim.wait_for_leader()
    expected = []
    for seq in range(8):
        for _attempt in range(2):  # submit, then blindly retry once
            sim.client_session_write("client-a", seq, append_command("xs", f"v{seq}"))
        found, value = sim.wait_session_result("client-a", seq, max_ticks=3000)
        assert found and value == seq + 1
        expected.append(f"v{seq}")
    sim.heal()
    sim.network.drop_probability = 0.0
    sim.network.duplicate_probability = 0.0
    settled_cluster(sim)
    for node in sim.nodes:
        assert node.kv["xs"] == expected
    sim.check_invariants()


def test_session_command_validation():
    from raftlab.raft_types import session_command

    with pytest.raises(ValueError):
        session_command("c", 0, {"op": "config", "voters": [1]})
    with pytest.raises(ValueError):
        session_command("c", -1, append_command("xs", 1))
