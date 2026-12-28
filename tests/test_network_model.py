"""The upgraded deterministic network model: reordering, duplication,
asymmetric (one-way) partitions, and clock skew/drift.

The model lives in raftlab.network and is exercised both directly
(unit-level transmit decisions) and through the simulator (end-to-end
effects on elections and replication).
"""

import random

import pytest

from raftlab import NetworkConfig, Simulator, set_command
from raftlab.network import NetworkModel


def make_model(**cfg):
    return NetworkModel(random.Random(42), NetworkConfig(**cfg))


# ------------------------------------------------------------- wire decisions
def test_transmit_drop_and_duplicate_probabilities():
    model = make_model(drop_probability=1.0)
    assert model.transmit(0, 1) == []
    assert model.stats.dropped == 1

    model = make_model(duplicate_probability=1.0, min_delay=2, max_delay=2)
    delays = model.transmit(0, 1)
    assert delays == [2, 2]  # two copies, both delayed by 2
    assert model.stats.duplicated == 1


def test_transmit_delay_bounds():
    model = make_model(min_delay=3, max_delay=7)
    for _ in range(200):
        (delay,) = model.transmit(0, 1)
        assert 3 <= delay <= 7


def test_symmetric_partition_blocks_both_directions():
    model = make_model()
    model.block_between_groups([[0, 1], [2]])
    assert model.transmit(0, 2) == []
    assert model.transmit(2, 0) == []
    assert model.transmit(0, 1) != []  # inside a group: fine
    assert model.stats.asymmetric_drops == 0


def test_asymmetric_partition_blocks_one_direction_only():
    model = make_model()
    model.block_one_way([0], [1])
    assert model.transmit(0, 1) == []       # black-holed
    assert model.transmit(1, 0) != []       # reverse direction flows
    assert model.stats.asymmetric_drops == 1
    model.heal()
    assert model.transmit(0, 1) != []


def test_reordering_is_detected_per_link():
    model = make_model()
    model.note_delivery(0, 1, seq=10)
    model.note_delivery(0, 1, seq=12)
    assert model.stats.reordered == 0
    model.note_delivery(0, 1, seq=11)  # overtaken by seq 12
    assert model.stats.reordered == 1
    model.note_delivery(1, 0, seq=3)   # different link: independent
    assert model.stats.reordered == 1


def test_clock_skew_and_drift():
    model = make_model()
    model.set_clock_skew(1, 50)
    assert model.local_now(1, 100) == 150
    assert model.local_now(0, 100) == 100
    model.set_clock_drift(1, 0.5)
    model.advance_clocks()
    model.advance_clocks()
    assert model.local_now(1, 100) == 151
    model.clear_clock_faults()
    assert model.local_now(1, 100) == 100


# ------------------------------------------------------- simulator-level effects
def test_simulator_reports_reordering_under_variable_delay():
    sim = Simulator(cluster_size=5, seed=3,
                    network=NetworkConfig(min_delay=1, max_delay=12,
                                          duplicate_probability=0.05))
    assert sim.wait_for_leader(max_ticks=2000) is not None
    for i in range(8):
        result = sim.client_write(set_command(f"r{i}", i))
        assert result and sim.wait_committed(result[1], max_ticks=1000)
    sim.run(100)
    assert sim.metrics.reordered > 0
    assert sim.converged()
    sim.check_invariants()


def test_one_way_partition_starves_leader_of_replies():
    sim = Simulator(cluster_size=5, seed=7)
    leader = sim.wait_for_leader()
    assert leader is not None
    result = sim.client_write(set_command("x", 1))
    assert result and sim.wait_committed(result[1])
    followers = [n.id for n in sim.nodes if n.id != leader.id]
    # Followers can hear the leader, but nothing they send reaches it:
    # from the leader's chair the cluster has gone silent.
    sim.partition_one_way(followers, [leader.id])
    drops_before = sim.metrics.asymmetric_drops
    sim.run(120)
    assert sim.metrics.asymmetric_drops > drops_before
    # CheckQuorum notices the silence and the leader abdicates, even
    # though its own heartbeats were flowing out the whole time.
    assert sim.nodes[leader.id].role.name != "LEADER"
    sim.heal()
    sim.run(150)
    assert sim.wait_for_leader() is not None
    sim.check_invariants()


def test_clock_skew_fast_clock_campaigns_early():
    sim = Simulator(cluster_size=3, seed=7)
    leader = sim.wait_for_leader()
    assert leader is not None
    victim = next(n for n in sim.nodes if n.id != leader.id)
    # Kill the leader, then give one follower a clock far in the future:
    # its election timer is already expired from its own point of view.
    sim.crash(leader.id)
    sim.set_clock_skew(victim.id, 10_000)
    # From the victim's skewed clock its election timer is already long
    # expired, so it starts PreVote rounds almost immediately — while
    # the honest-clock follower has not even timed out yet.  (Who
    # ultimately wins the election is a race; the skew mechanism is
    # what is under test here.)
    sim.run(5)
    assert sim.nodes[victim.id].stats["prevote_rounds"] > 0
    other = next(n for n in sim.nodes if n.id not in (leader.id, victim.id))
    assert sim.nodes[other.id].stats["prevote_rounds"] == 0
    # And the cluster does elect a replacement and stays safe.
    assert sim.wait_for_leader() is not None
    sim.check_invariants()
    sim.check_invariants()


def test_clock_skew_slow_clock_stays_follower():
    sim = Simulator(cluster_size=3, seed=7)
    leader = sim.wait_for_leader()
    assert leader is not None
    slow = next(n for n in sim.nodes if n.id != leader.id)
    sim.set_clock_skew(slow.id, -10_000)  # its clock is far in the past
    sim.crash(leader.id)
    sim.run(200)
    # The other follower (honest clock) leads; the skewed one never
    # timed out from its own point of view.
    assert sim.nodes[slow.id].role.name != "LEADER"
    new_leader = sim.leader()
    assert new_leader is not None and new_leader.id != slow.id
    sim.check_invariants()


def test_skewed_cluster_still_converges_after_heal():
    sim = Simulator(cluster_size=5, seed=13,
                    network=NetworkConfig(min_delay=1, max_delay=5))
    leader = sim.wait_for_leader()
    assert leader is not None
    sim.set_clock_skew(1, 40)
    sim.set_clock_skew(2, -40)
    sim.set_clock_drift(3, 0.05)
    for i in range(6):
        result = sim.client_write(set_command(f"s{i}", i))
        assert result and sim.wait_committed(result[1], max_ticks=1500)
    sim.model.clear_clock_faults()
    sim.run(200)
    assert sim.converged()
    sim.check_invariants()


@pytest.mark.parametrize("seed", range(6))
def test_chaos_with_skew_and_asymmetric_faults(seed):
    from raftlab import chaos_run

    # chaos_run injects skew changes and one-way partitions among its
    # randomized faults; the safety bar is unchanged.
    sim = chaos_run(seed=seed, duration=1200)
    assert all(sim.check_invariants().values())
    assert sim.converged()
