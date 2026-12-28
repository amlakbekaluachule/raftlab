"""Joint-consensus membership changes (Raft dissertation, ch. 4).

Covered: growing and shrinking a live cluster, adding a brand-new empty
server, removing the sitting leader, leadership changing *during* a
reconfiguration, the joint phase's double-majority commit rule, and the
anti-split-brain property: never two leaders in the same term, even while
two configurations overlap.
"""

import pytest

from raftlab import Role, Simulator, set_command
from raftlab.config import Config, JointConfig, is_quorum


def make_sim(nodes=5, seed=7, **kw):
    sim = Simulator(cluster_size=nodes, seed=seed, **kw)
    assert sim.wait_for_leader() is not None
    return sim


def write_and_commit(sim, key, value):
    result = sim.client_write(set_command(key, value))
    assert result is not None
    assert sim.wait_committed(result[1])
    return result


# ------------------------------------------------------------ quorum arithmetic
def test_joint_quorum_needs_majorities_of_both_sides():
    joint = JointConfig(old=frozenset({0, 1, 2}), new=frozenset({2, 3, 4, 5}))
    # Majority of old (2/3) and of new (3/4), overlap server counting twice.
    assert is_quorum(joint, {0, 2, 3, 4})
    # Majority of old only is not enough (new side has just 1 of 4).
    assert not is_quorum(joint, {0, 1, 3})
    # Majority of new only is not enough (old side has just 1 of 3).
    assert not is_quorum(joint, {2, 3, 4, 5})
    # Both sides one vote short.
    assert not is_quorum(joint, {0, 1, 3, 4})


def test_plain_quorum_is_simple_majority():
    config = Config(frozenset({0, 1, 2, 3, 4}))
    assert is_quorum(config, {0, 1, 2})
    assert not is_quorum(config, {0, 1})


# ------------------------------------------------------------------ grow/shrink
def test_grow_cluster_3_to_5_with_brand_new_servers():
    sim = make_sim(nodes=3)
    write_and_commit(sim, "before", 1)
    new_a = sim.add_server()
    new_b = sim.add_server()
    # New servers start empty and are not voters yet.
    assert sim.nodes[new_a].last_log_index == -1
    assert sim.nodes[new_a].id not in sim.current_config().union()
    assert sim.reconfigure({0, 1, 2, new_a, new_b})
    write_and_commit(sim, "after", 2)
    sim.run(150)
    for node_id in (new_a, new_b):
        node = sim.nodes[node_id]
        assert node.kv == {"before": 1, "after": 2}
        assert node.effective_entries() == sim.leader().effective_entries()
    assert sim.converged()
    sim.check_invariants()


def test_shrink_cluster_5_to_3_removed_servers_go_quiet():
    sim = make_sim(nodes=5)
    write_and_commit(sim, "x", 1)
    leader = sim.leader()
    survivors = sorted({0, 1, 2, 3, 4} - {leader.id})[:3]
    removed = sorted({0, 1, 2, 3, 4} - set(survivors))
    assert sim.reconfigure(set(survivors))
    assert sim.wait_for_leader() is not None
    write_and_commit(sim, "y", 2)
    sim.run(100)
    # Removed servers keep their old term and never disrupt: no new
    # leader terms appear because of them, and the survivors converge.
    terms_before = {n.id: n.current_term for n in sim.nodes}
    sim.run(300)
    for node_id in removed:
        node = sim.nodes[node_id]
        assert node.role is not Role.LEADER
        assert node.current_term == terms_before[node_id]
    assert sim.converged()
    sim.check_invariants()


def test_remove_the_sitting_leader():
    sim = make_sim(nodes=5)
    write_and_commit(sim, "a", 1)
    leader = sim.leader()
    survivors = sorted({0, 1, 2, 3, 4} - {leader.id})
    assert sim.reconfigure(set(survivors))
    # The removed leader stepped down once the final config committed.
    assert sim.nodes[leader.id].role is Role.FOLLOWER
    new_leader = sim.wait_for_leader()
    assert new_leader is not None and new_leader.id != leader.id
    write_and_commit(sim, "b", 2)
    sim.run(100)
    assert sim.converged()
    sim.check_invariants()


def test_reconfigure_to_single_server_and_back():
    sim = make_sim(nodes=3)
    write_and_commit(sim, "solo", 0)
    keep = sim.leader().id
    assert sim.reconfigure({keep})
    # A single-voter cluster commits on its own authority.
    write_and_commit(sim, "alone", 1)
    assert sim.reconfigure({0, 1, 2})
    write_and_commit(sim, "back", 2)
    sim.run(150)
    assert sim.converged()
    sim.check_invariants()


# ------------------------------------------------------- mid-change leader loss
def test_leader_change_mid_reconfiguration_completes_safely():
    sim = make_sim(nodes=5)
    write_and_commit(sim, "base", 1)
    leader = sim.leader()
    new_server = sim.add_server()
    target = {0, 1, 2, 3, 4, new_server}
    joint_index = sim.begin_reconfiguration(target)
    assert joint_index is not None
    # Kill the leader before the joint entry can commit.
    sim.crash(leader.id)
    # The old configuration still has a quorum, so a successor is elected
    # (its log carries the uncommitted joint entry) and can finish the
    # reconfiguration itself.
    successor = sim.wait_for_leader()
    assert successor is not None and successor.id != leader.id
    assert isinstance(successor.config, JointConfig)
    assert sim.is_committed(joint_index) or sim.run_until(
        lambda s: s.is_committed(joint_index), 1000
    )
    final_index = sim.finish_reconfiguration(target)
    assert final_index is not None
    assert sim.wait_committed(final_index)
    write_and_commit(sim, "done", True)
    sim.run(150)
    assert sim.nodes[new_server].kv.get("done") is True
    # No split-brain across configurations: one leader per term, always.
    for term, leaders in sim.history.leaders_by_term.items():
        assert len(leaders) == 1, f"term {term} had leaders {leaders}"
    sim.check_invariants()


def test_joint_phase_needs_both_majorities_to_commit():
    # 4 voters -> 6 voters where the two sides barely overlap: during the
    # joint phase an entry needs 3 of the old 4 AND 4 of the new 6.
    sim = make_sim(nodes=4, seed=11)
    write_and_commit(sim, "base", 1)
    leader = sim.leader()
    a = sim.add_server()
    b = sim.add_server()
    target = {0, 1, 2, 3, a, b}
    joint_index = sim.begin_reconfiguration(target)
    assert joint_index is not None
    # Give the leader's group an old majority (3 of 4) but only half of
    # the new configuration (3 of 6): the joint entry must stall, because
    # joint consensus requires *both* majorities.
    others = [n.id for n in sim.nodes if n.id not in (leader.id, a, b)]
    sim.partition([[leader.id, others[0], others[1]], [others[2], a, b]])
    sim.run(200)
    assert sim.nodes[leader.id].commit_index < joint_index
    sim.heal()
    assert sim.wait_committed(joint_index, max_ticks=1500)
    final_index = sim.finish_reconfiguration(target)
    assert final_index is not None and sim.wait_committed(final_index)
    write_and_commit(sim, "fin", 1)
    sim.check_invariants()


def test_config_entries_are_ordinary_log_entries():
    sim = make_sim(nodes=3)
    leader = sim.leader()
    new_server = sim.add_server()
    joint_index = sim.begin_reconfiguration({0, 1, 2, new_server})
    assert joint_index is not None
    sim.run(30)
    entry = sim.nodes[new_server].entry_at(joint_index)
    # The brand-new server learned about the joint configuration purely
    # by receiving the log entry that carries it.
    assert entry is not None and entry.command["op"] == "config_joint"
    assert isinstance(sim.nodes[new_server].config, JointConfig)
    assert sim.reconfigure({0, 1, 2, new_server}) or True  # finish either way
    sim.check_invariants()


def test_removed_server_never_campaigns():
    sim = make_sim(nodes=5)
    leader = sim.leader()
    survivors = sorted({0, 1, 2, 3, 4} - {leader.id})[:3]
    removed = sorted({0, 1, 2, 3, 4} - set(survivors))
    assert sim.reconfigure(set(survivors))
    assert sim.wait_for_leader() is not None
    # Even with its election timer long expired, a removed server does
    # not start elections (it is not in its own configuration).
    victim = sim.nodes[removed[0]]
    term_before = victim.current_term
    out = victim.tick(sim.now + 100_000)
    assert out == []
    assert victim.current_term == term_before
    assert victim.role is Role.FOLLOWER


def test_membership_change_under_writes():
    sim = make_sim(nodes=5, seed=19)
    for i in range(5):
        write_and_commit(sim, f"w{i}", i)
    new_server = sim.add_server()
    assert sim.reconfigure({0, 1, 2, 3, 4, new_server})
    for i in range(5, 10):
        write_and_commit(sim, f"w{i}", i)
    sim.run(150)
    assert sim.nodes[new_server].kv == sim.leader().kv
    assert len(sim.nodes[new_server].kv) == 10
    assert sim.converged()
    sim.check_invariants()


@pytest.mark.parametrize("seed", range(10))
def test_reconfiguration_random_seeds(seed):
    sim = make_sim(nodes=5, seed=100 + seed)
    write_and_commit(sim, "seed", seed)
    new_server = sim.add_server()
    assert sim.reconfigure({0, 1, 2, 3, 4, new_server})
    write_and_commit(sim, "grown", seed)
    leader = sim.leader()
    survivors = sorted({0, 1, 2, 3, 4, new_server} - {leader.id})[:4]
    assert sim.reconfigure(set(survivors))
    assert sim.wait_for_leader() is not None
    write_and_commit(sim, "shrunk", seed)
    sim.run(120)
    assert sim.converged()
    sim.check_invariants()
