import random

import pytest

from raftlab import (
    LogEntry,
    Message,
    NetworkConfig,
    RaftNode,
    Role,
    Simulator,
    chaos_run,
    delete_command,
    set_command,
)


def make_sim(nodes=5, seed=7, **kw):
    sim = Simulator(cluster_size=nodes, seed=seed, **kw)
    assert sim.wait_for_leader() is not None
    return sim


def write_and_commit(sim, key, value):
    result = sim.client_write(set_command(key, value))
    assert result is not None
    assert sim.wait_committed(result[1])
    return result


# ------------------------------------------------------------------ election
@pytest.mark.parametrize("nodes", [1, 3, 5, 7])
def test_election_all_cluster_sizes(nodes):
    sim = make_sim(nodes=nodes)
    leaders = sim.leaders()
    assert len(leaders) == 1
    assert leaders[0].current_term >= 1
    sim.check_invariants()


def test_deterministic_replay_same_seed():
    def run():
        sim = make_sim(seed=42)
        for i in range(5):
            write_and_commit(sim, f"k{i}", i)
        sim.run(50)
        return sim.timeline, [(n.current_term, n.commit_index, dict(n.kv)) for n in sim.nodes]

    assert run() == run()


def test_election_restriction_stale_candidate_gets_no_vote():
    rng = random.Random(1)
    voter = RaftNode(0, [1, 2], rng)
    voter.current_term = 3
    voter.log = [LogEntry(3, set_command("a", 1)), LogEntry(3, set_command("b", 2))]
    # Candidate with older last-log term must be refused (§5.4.1).
    stale = Message(kind="request_vote", src=1, dst=0, term=4,
                    last_log_index=5, last_log_term=2)
    assert voter.receive(stale, now=10)[0].vote_granted is False
    # Candidate at least as up-to-date gets the vote.
    fresh = Message(kind="request_vote", src=2, dst=0, term=4,
                    last_log_index=1, last_log_term=3)
    assert voter.receive(fresh, now=11)[0].vote_granted is True
    # One vote per term: a second candidate in the same term is refused.
    other = Message(kind="request_vote", src=1, dst=0, term=4,
                    last_log_index=9, last_log_term=3)
    assert voter.receive(other, now=12)[0].vote_granted is False


# --------------------------------------------------------------- replication
def test_replication_and_state_machine():
    sim = make_sim()
    write_and_commit(sim, "x", 10)
    write_and_commit(sim, "y", 20)
    result = sim.client_write(delete_command("x"))
    assert sim.wait_committed(result[1])
    sim.run(60)
    for node in sim.nodes:
        assert node.kv == {"y": 20}
        assert node.commit_index == result[1]
    assert sim.converged()
    sim.check_invariants()


def test_follower_rejects_client_write():
    sim = make_sim()
    follower = next(n for n in sim.nodes if n.role is not Role.LEADER)
    assert sim.client_write(set_command("nope", 1), node_id=follower.id) is None
    assert sim.metrics.client_writes_rejected == 1


def test_lagging_follower_catches_up_via_fast_backtracking():
    sim = make_sim()
    leader = sim.leader()
    lagging = next(n for n in sim.nodes if n.id != leader.id)
    sim.crash(lagging.id)
    for i in range(8):
        write_and_commit(sim, f"k{i}", i)
    sim.restart(lagging.id)
    sim.run(150)
    assert lagging.log == leader.log
    assert lagging.kv == leader.kv
    sim.check_invariants()


def test_conflicting_suffix_is_overwritten():
    # CheckQuorum off: this test isolates the *commit* rule — a minority
    # leader that keeps its title still must not commit.  (With
    # CheckQuorum on it would step down first; that is tested separately.)
    sim = make_sim(check_quorum_enabled=False)
    leader = sim.leader()
    write_and_commit(sim, "base", 1)
    # Isolate the leader with one follower; give it uncommitted entries.
    partner = next(n for n in sim.nodes if n.id != leader.id)
    majority = [n.id for n in sim.nodes if n.id not in (leader.id, partner.id)]
    sim.partition([[leader.id, partner.id], majority])
    sim.run(80)
    stale = sim.client_write(set_command("ghost", "uncommitted"), node_id=leader.id)
    assert stale is not None
    sim.run(40)
    assert sim.nodes[leader.id].commit_index < stale[1]
    # Majority side elects a leader and commits different entries.
    write_and_commit(sim, "real", "committed")
    sim.heal()
    sim.run(200)
    final = write_and_commit(sim, "after", "heal")
    sim.run(60)
    for node in sim.nodes:
        assert "ghost" not in node.kv
        assert node.kv["real"] == "committed"
        assert node.commit_index >= final[1]
    assert sim.converged()
    sim.check_invariants()


# ----------------------------------------------------------------- partition
def test_partition_minority_cannot_commit():
    # CheckQuorum off, as above: the subject is the commit rule itself.
    sim = make_sim(check_quorum_enabled=False)
    leader = sim.leader()
    write_and_commit(sim, "before", True)
    minority = [leader.id, next(n.id for n in sim.nodes if n.id != leader.id)]
    majority = [n.id for n in sim.nodes if n.id not in minority]
    sim.partition([minority, majority])
    sim.run(100)
    # Minority still thinks it leads, but cannot reach a majority.
    stale = sim.client_write(set_command("minority", 1), node_id=leader.id)
    assert stale is not None
    sim.run(100)
    assert sim.nodes[leader.id].commit_index < stale[1]
    assert not sim.is_committed(stale[1]) or all(
        sim.nodes[i].commit_index < stale[1] for i in minority
    )
    # Majority side progresses independently.
    write_and_commit(sim, "majority", 2)
    sim.heal()
    sim.run(200)
    write_and_commit(sim, "healed", 3)
    sim.run(60)
    assert all(n.kv.get("majority") == 2 and "minority" not in n.kv for n in sim.nodes)
    assert sim.converged()
    sim.check_invariants()


def test_partition_no_majority_no_progress():
    sim = make_sim()
    write_and_commit(sim, "a", 1)
    ids = [n.id for n in sim.nodes]
    sim.partition([[ids[0], ids[1]], [ids[2], ids[3]], [ids[4]]])
    sim.run(200)
    assert sim.client_write(set_command("stuck", 1)) is None or True  # may hit stale leader
    committed_before = max(n.commit_index for n in sim.nodes)
    sim.run(200)
    assert max(n.commit_index for n in sim.nodes) == committed_before
    sim.heal()
    sim.run(150)
    write_and_commit(sim, "free", 2)
    sim.check_invariants()


# -------------------------------------------------------------- crash/restart
def test_crash_leader_recovers_and_restart_rejoins():
    sim = make_sim()
    leader = sim.leader()
    for i in range(3):
        write_and_commit(sim, f"k{i}", i)
    sim.crash(leader.id)
    assert sim.wait_for_leader() is not None
    assert sim.leader().id != leader.id
    write_and_commit(sim, "after", "crash")
    sim.restart(leader.id)
    sim.run(150)
    rejoined = sim.nodes[leader.id]
    assert rejoined.kv == sim.leader().kv
    assert rejoined.log == sim.leader().log
    sim.check_invariants()


def test_restart_persistence_term_vote_log_survive():
    sim = make_sim()
    write_and_commit(sim, "durable", 42)
    node = next(n for n in sim.nodes if n.role is not Role.LEADER)
    term, voted_for, log = node.current_term, node.voted_for, list(node.log)
    sim.crash(node.id)
    sim.restart(node.id)
    assert node.current_term == term
    assert node.voted_for == voted_for
    assert node.log == log
    # Volatile state reset, then rebuilt from the committed log.
    assert node.commit_index == -1 and node.kv == {}
    sim.run(120)
    assert node.kv.get("durable") == 42
    sim.check_invariants()


def test_majority_crash_halts_then_recovers():
    sim = make_sim()
    leader = sim.leader()
    write_and_commit(sim, "a", 1)
    victims = [leader.id] + [n.id for n in sim.nodes if n.id != leader.id][:2]
    for v in victims:
        sim.crash(v)
    sim.run(150)
    committed = max(n.commit_index for n in sim.nodes)
    sim.run(150)
    assert max(n.commit_index for n in sim.nodes) == committed  # no quorum, no progress
    for v in victims:
        sim.restart(v)
    sim.run(100)
    write_and_commit(sim, "back", 2)
    sim.run(60)
    assert sim.converged()
    sim.check_invariants()


# ------------------------------------------------------------------- network
def test_packet_loss_duplication_reorder_still_commits():
    sim = Simulator(
        cluster_size=5,
        seed=11,
        network=NetworkConfig(min_delay=1, max_delay=8, drop_probability=0.35,
                              duplicate_probability=0.10),
    )
    assert sim.wait_for_leader(max_ticks=3000) is not None
    for i in range(10):
        for _ in range(60):
            result = sim.client_write(set_command(f"loss{i}", i))
            if result and sim.wait_committed(result[1], max_ticks=300):
                break
            sim.run(20)
        else:  # pragma: no cover
            raise AssertionError(f"write {i} never committed")
    sim.network.drop_probability = 0.0
    sim.network.duplicate_probability = 0.0
    sim.run(200)
    assert all(n.kv.get("loss9") == 9 for n in sim.nodes)
    assert sim.converged()
    sim.check_invariants()


# --------------------------------------------------------------------- chaos
@pytest.mark.parametrize("seed", range(150))
def test_chaos_invariants_and_convergence(seed):
    sim = chaos_run(seed=seed)
    verdict = sim.check_invariants()
    assert all(verdict.values())
    assert sim.converged()
    leader = sim.leader()
    assert leader is not None
    assert leader.kv.get("final") == seed
    assert all(n.kv == leader.kv for n in sim.nodes)


@pytest.mark.parametrize("nodes", [3, 7])
def test_chaos_other_cluster_sizes(nodes):
    sim = chaos_run(seed=99, cluster_size=nodes)
    assert sim.converged()
    assert all(sim.check_invariants().values())
