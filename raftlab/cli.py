"""Scenario CLI:  python -m raftlab.cli <scenario> [--nodes N] [--seed S]

Scenarios: election, partition, crash-leader, packet-loss, chaos,
reconfigure, snapshot, reads, report.
Prints the event timeline, metrics, final cluster state and the invariant
verdict.  Every run is deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import sys

from .network import NetworkConfig
from .raft import set_command
from .simulator import Simulator, chaos_run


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


def scenario_reconfigure(nodes: int, seed: int) -> int:
    sim = Simulator(cluster_size=nodes, seed=seed)
    leader = sim.wait_for_leader()
    assert leader is not None
    for i in range(3):
        result = sim.client_write(set_command(f"k{i}", i))
        assert result and sim.wait_committed(result[1])
    # Grow the cluster by two brand-new servers via joint consensus.
    new_a = sim.add_server()
    new_b = sim.add_server()
    target = set(range(nodes)) | {new_a, new_b}
    assert sim.reconfigure(target)
    result = sim.client_write(set_command("after-grow", True))
    assert result and sim.wait_committed(result[1])
    sim.run(100)
    print(f"grew cluster {nodes} -> {len(target)} voters via joint consensus; "
          f"new servers hold {len(sim.nodes[new_a].log)} log entries")
    # Shrink back down, removing the original leader as well.
    current_leader = sim.leader()
    assert current_leader is not None
    survivors = sorted(target - {current_leader.id})[:nodes]
    assert sim.reconfigure(set(survivors))
    # The removed leader stepped down on commit; the survivors elect a
    # replacement before the next write can be accepted.
    assert sim.wait_for_leader() is not None
    result = sim.client_write(set_command("after-shrink", True))
    assert result and sim.wait_committed(result[1])
    sim.run(100)
    print(f"shrank to {sorted(survivors)}; removed leader "
          f"{current_leader.id} role is now {sim.nodes[current_leader.id].role.value}")
    return _report(sim, "membership change (joint consensus)")


def scenario_snapshot(nodes: int, seed: int) -> int:
    sim = Simulator(cluster_size=nodes, seed=seed, snapshot_threshold=8,
                    snapshot_chunk_bytes=128)
    leader = sim.wait_for_leader()
    assert leader is not None
    laggard = next(n for n in sim.nodes if n.id != leader.id)
    sim.crash(laggard.id)
    for i in range(30):
        result = sim.client_write(set_command(f"snap{i}", i))
        assert result and sim.wait_committed(result[1])
    sim.restart(laggard.id)
    sim.run(400)
    stats = sim.aggregate_node_stats()
    print(f"snapshots created={stats['snapshots_created']} "
          f"chunks sent={stats['snapshot_chunks_sent']} "
          f"installs={stats['snapshot_installs']}")
    print(f"laggard node {laggard.id}: log suffix={len(laggard.log)} entries "
          f"after snapshot@{laggard.last_included_index}, kv keys={len(laggard.kv)}")
    assert laggard.kv == sim.leader().kv
    return _report(sim, "log compaction + InstallSnapshot catch-up")


def scenario_reads(nodes: int, seed: int) -> int:
    sim = Simulator(cluster_size=nodes, seed=seed)
    leader = sim.wait_for_leader()
    assert leader is not None
    result = sim.client_write(set_command("color", "blue"))
    assert result and sim.wait_committed(result[1])
    sim.run(30)
    read = sim.client_read("color", mode="readindex")
    print(f"ReadIndex read: ok={read.ok} value={read.value!r}")
    lease = sim.client_read("color", mode="lease")
    print(f"lease read:     ok={lease.ok} value={lease.value!r}")
    # Isolate the leader: its reads must now be rejected, not served stale.
    others = [n.id for n in sim.nodes if n.id != leader.id]
    sim.partition([[leader.id], others])
    sim.run(120)
    stale = sim.client_read("color", mode="readindex", node_id=leader.id)
    print(f"isolated leader ReadIndex: ok={stale.ok} (expected False)")
    stale_lease = sim.client_read("color", mode="lease", node_id=leader.id)
    print(f"isolated leader lease:     ok={stale_lease.ok} (expected False)")
    sim.heal()
    sim.run(100)
    result = sim.client_write(set_command("color", "green"))
    assert result and sim.wait_committed(result[1])
    sim.run(30)
    fresh = sim.client_read("color", mode="readindex")
    print(f"post-heal ReadIndex: ok={fresh.ok} value={fresh.value!r}")
    rc = _report(sim, "linearizable reads (ReadIndex + lease)")
    return rc or (0 if (read.ok and lease.ok and not stale.ok
                        and not stale_lease.ok and fresh.value == "green") else 1)


SCENARIOS = {
    "election": scenario_election,
    "partition": scenario_partition,
    "crash-leader": scenario_crash_leader,
    "packet-loss": scenario_packet_loss,
    "chaos": scenario_chaos,
    "reconfigure": scenario_reconfigure,
    "snapshot": scenario_snapshot,
    "reads": scenario_reads,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="raftlab", description=__doc__)
    parser.add_argument("scenario", choices=sorted(SCENARIOS) + ["report"])
    parser.add_argument("--nodes", type=int, default=5, choices=[1, 3, 5, 7])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, default=150,
                        help="report command: number of chaos seeds")
    parser.add_argument("--out", type=str, default=None,
                        help="report command: write Markdown to this file")
    args = parser.parse_args(argv)
    if args.scenario == "report":
        from .report import generate_report

        text = generate_report(seeds=range(args.seeds), cluster_size=args.nodes)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
            print(f"wrote {args.out} ({args.seeds} seeds)")
        else:
            print(text)
        return 0
    return SCENARIOS[args.scenario](args.nodes, args.seed)


if __name__ == "__main__":
    sys.exit(main())
