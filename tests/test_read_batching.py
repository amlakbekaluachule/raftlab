"""ReadIndex batching: concurrent reads share one confirmation round.

The failure these tests exist to exclude is batching that *weakens*
the guarantee — a read served off a round that began before it, a
batched read confirming without a quorum, or reads silently getting
their own rounds anyway (no batching at all, which would make the
feature a label, not an optimization).
"""

from __future__ import annotations

from raftlab import Simulator, set_command


def make_sim(seed: int = 41) -> Simulator:
    sim = Simulator(cluster_size=3, seed=seed)
    assert sim.wait_for_leader() is not None
    result = sim.client_write(set_command("color", "blue"))
    assert result is not None and sim.wait_committed(result[1])
    sim.run(30)
    return sim


def test_concurrent_reads_share_one_heartbeat_round():
    sim = make_sim()
    leader = sim.leader()
    assert leader is not None
    now = sim._local(leader.id)
    r1 = leader.begin_read(now)
    r2 = leader.begin_read(now)
    r3 = leader.begin_read(now)
    assert None not in (r1, r2, r3)
    assert leader.stats["reads_batched"] == 2

    # Only the round leader's heartbeat exists; batched reads add none.
    assert len(leader.read_heartbeat(r1)) == 2  # one per follower
    assert leader.read_heartbeat(r2) == []
    assert leader.read_heartbeat(r3) == []

    sim._send(leader.read_heartbeat(r1))
    sim.run_until(
        lambda s: all(
            leader.read_status(r) == "confirmed" for r in (r1, r2, r3)
        ),
        max_ticks=500,
    )
    for r in (r1, r2, r3):
        ok, value = leader.read_value(r, "color")
        assert ok and value == "blue"
    assert leader.stats["reads_confirmed"] == 3
    sim.check_invariants()


def test_batched_reads_keep_their_own_read_index():
    sim = make_sim(seed=42)
    leader = sim.leader()
    assert leader is not None
    r1 = leader.begin_read(sim._local(leader.id))
    result = sim.client_write(set_command("color", "green"))
    assert result is not None and sim.wait_committed(result[1])
    r2 = leader.begin_read(sim._local(leader.id))
    assert leader.stats["reads_batched"] == 1
    # Same round, different read indexes: r2 linearized after the
    # second write, r1 before it.
    assert leader.read_index_of(r1) < leader.read_index_of(r2)
    sim._send(leader.read_heartbeat(r1))
    sim.run_until(
        lambda s: leader.read_status(r2) == "confirmed", max_ticks=500
    )
    assert leader.read_status(r1) == "confirmed"


def test_batched_reads_never_confirm_without_quorum():
    sim = make_sim(seed=43)
    leader = sim.leader()
    assert leader is not None
    r1 = leader.begin_read(sim._local(leader.id))
    r2 = leader.begin_read(sim._local(leader.id))
    assert leader.stats["reads_batched"] == 1
    sim._send(leader.read_heartbeat(r1))
    # Cut the leader off: no quorum of acks can ever arrive, so neither
    # the round leader nor the batched read may confirm.
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition([[leader.id], others])
    sim.run(120)
    # Neither read may confirm.  (The isolated leader eventually steps
    # down under CheckQuorum, which reports the reads "lost" — equally
    # safe: what matters is that no value is ever served.)
    assert leader.read_status(r1) in ("pending", "lost")
    assert leader.read_status(r2) in ("pending", "lost")
    assert leader.read_value(r1, "color") == (False, None)
    assert leader.read_value(r2, "color") == (False, None)


def test_sequential_reads_use_separate_rounds():
    sim = make_sim(seed=44)
    leader = sim.leader()
    assert leader is not None
    r1 = leader.begin_read(sim._local(leader.id))
    sim._send(leader.read_heartbeat(r1))
    sim.run_until(lambda s: leader.read_status(r1) == "confirmed", max_ticks=500)
    # The first round is settled, so the next read leads a fresh round
    # with its own heartbeat broadcast — nothing is batched onto a
    # completed round.
    r2 = leader.begin_read(sim._local(leader.id))
    assert leader.stats["reads_batched"] == 0
    assert len(leader.read_heartbeat(r2)) == 2
    sim._send(leader.read_heartbeat(r2))
    sim.run_until(lambda s: leader.read_status(r2) == "confirmed", max_ticks=500)
    sim.check_invariants()
