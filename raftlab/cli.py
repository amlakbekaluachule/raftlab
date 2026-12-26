"""Scenario CLI:  python -m raftlab.cli <scenario> [--nodes N] [--seed S]

Scenarios: election, partition, crash-leader, packet-loss, chaos.
Prints the event timeline, metrics, final cluster state and the invariant
verdict.  Every run is deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import sys

from .raft import set_command
from .simulator import NetworkConfig, Simulator, chaos_run


def _report(sim: Simulator, title: str) -> int:
    print(f"\n=== {title} (seed={sim.seed}, nodes={len(sim.nodes)}, t={sim.now}) ===")
    for line in sim.timeline:
        print(line)
    m = sim.metrics
    print(f"\nmessages: sent={m.sent} delivered={m.delivered} dropped={m.dropped} "
          f"duplicated={m.duplicated} partition-drops={m.partitioned_drops}")
    print(f"elections won={m.elections} client writes={m.client_writes} "
          f"rejected={m.client_writes_rejected}")
    for node in sim.nodes:
        print(f"node {node.id}: {'alive' if node.alive else 'DOWN '} "
              f"{node.role.value:<9} term={node.current_term} "
              f"log={len(node.log)} commit={node.commit_index} kv={node.kv}")
    try:
        verdict = sim.check_invariants()
    except AssertionError as exc:
        print(f"\nINVARIANTS: VIOLATED — {exc}")
        return 1
    print("\nINVARIANTS: " + "  ".join(f"{k}=OK" for k in verdict))
    print(f"converged={sim.converged()}")
    return 0


def scenario_election(nodes: int, seed: int) -> int:
    sim = Simulator(cluster_size=nodes, seed=seed)
    leader = sim.wait_for_leader()
    assert leader is not None
    for i in range(3):
        result = sim.client_write(set_command(f"key{i}", i))
        assert result and sim.wait_committed(result[1])
    sim.run(30)
    return _report(sim, "election + replication")


def scenario_partition(nodes: int, seed: int) -> int:
    sim = Simulator(cluster_size=nodes, seed=seed)
    leader = sim.wait_for_leader()
    assert leader is not None
    result = sim.client_write(set_command("before", "partition"))
    assert result and sim.wait_committed(result[1])

    minority = [leader.id]
    others = [n.id for n in sim.nodes if n.id != leader.id]
    while len(minority) < nodes // 2:  # keep leader in the minority
        minority.append(others.pop())
    sim.partition([minority, others])
    sim.run(80)
    stale = sim.client_write(set_command("minority-write", "must-not-commit"),
                             node_id=leader.id)
    sim.run(60)
    minority_committed = stale is not None and sim.nodes[leader.id].commit_index >= stale[1]
    print(f"minority leader commit attempt: index={stale[1] if stale else None} "
          f"committed={minority_committed} (expected False)")

    majority_write = sim.client_write(set_command("majority-write", "commits"))
    if majority_write:
        sim.wait_committed(majority_write[1])
    sim.heal()
    sim.run(150)
    final = sim.client_write(set_command("after", "heal"))
    if final:
        sim.wait_committed(final[1])
    sim.run(60)
    rc = _report(sim, "partition (split-brain) then heal")
    return rc or (1 if minority_committed else 0)


def scenario_crash_leader(nodes: int, seed: int) -> int:
    sim = Simulator(cluster_size=nodes, seed=seed)
    leader = sim.wait_for_leader()
    assert leader is not None
    for i in range(3):
        result = sim.client_write(set_command(f"k{i}", i))
        assert result and sim.wait_committed(result[1])
    sim.crash(leader.id)
    new_leader = sim.wait_for_leader()
    assert new_leader is not None and new_leader.id != leader.id
    result = sim.client_write(set_command("after-crash", True))
    assert result and sim.wait_committed(result[1])
    sim.restart(leader.id)
    sim.run(120)
    return _report(sim, "crash leader, elect successor, restart")


def scenario_packet_loss(nodes: int, seed: int) -> int:
    sim = Simulator(
        cluster_size=nodes,
        seed=seed,
        network=NetworkConfig(min_delay=1, max_delay=8, drop_probability=0.35,
                              duplicate_probability=0.10),
    )
    leader = sim.wait_for_leader(max_ticks=2000)
    assert leader is not None
    committed = 0
    for i in range(10):
        for _attempt in range(50):
            result = sim.client_write(set_command(f"loss{i}", i))
            if result and sim.wait_committed(result[1], max_ticks=300):
                committed += 1
                break
            sim.run(20)
    sim.network.drop_probability = 0.0
    sim.run(150)
    print(f"committed {committed}/10 writes under 35% packet loss")
    return _report(sim, "packet loss + duplication + reorder")


def scenario_chaos(nodes: int, seed: int) -> int:
    sim = chaos_run(seed=seed, cluster_size=nodes)
    sim.record_timeline = True
    return _report(sim, "randomized chaos (crashes, partitions, loss)")


SCENARIOS = {
    "election": scenario_election,
    "partition": scenario_partition,
    "crash-leader": scenario_crash_leader,
    "packet-loss": scenario_packet_loss,
    "chaos": scenario_chaos,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="raftlab", description=__doc__)
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--nodes", type=int, default=5, choices=[1, 3, 5, 7])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    return SCENARIOS[args.scenario](args.nodes, args.seed)


if __name__ == "__main__":
    sys.exit(main())
