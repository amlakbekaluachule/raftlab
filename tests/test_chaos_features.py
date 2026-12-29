"""Combined chaos: client sessions + a learner under fire.

The earlier suites test each feature in a controlled scenario.  This
one runs the new machinery together — session retries with a
deliberately non-idempotent workload, a learner replicating along, and
snapshotting — while the simulator drops, duplicates, partitions,
crashes and restarts around it.  The properties under test are the
ones the features exist for:

* every ``(client, seq)`` append lands in the final list **exactly
  once**, in sequence order, on every voter — retries, leader changes
  and duplicated delivery notwithstanding;
* the learner, which never votes, still converges to the same state;
* after promotion the (former) learner keeps converging as a voter;
* the five Raft invariants hold throughout.
"""

from __future__ import annotations

import random

import pytest

from raftlab.config import voter_union
from raftlab.network import NetworkConfig
from raftlab.raft_types import append_command
from raftlab.simulator import Simulator


@pytest.mark.parametrize("seed", [31, 32])
def test_sessions_and_learner_under_chaos(seed: int):
    sim = Simulator(
        cluster_size=5,
        seed=seed,
        network=NetworkConfig(
            min_delay=1, max_delay=5, drop_probability=0.05,
            duplicate_probability=0.3,
        ),
        snapshot_threshold=10,
        record_timeline=False,
    )
    sim.wait_for_leader()
    learner_id = sim.add_learner()
    assert learner_id is not None
    chaos = random.Random(seed * 7919 + 13)

    def run_client_seq(seq: int) -> None:
        # The honest client loop: submit (maybe into a leaderless
        # moment — the write is then simply rejected), retry the same
        # (client, seq) until the recorded result comes back.  Retries
        # that do land are second log entries for the same request, and
        # exactly-once must hold anyway.
        for _attempt in range(60):
            sim.client_session_write(
                "chaos-client", seq, append_command("xs", f"v{seq}")
            )
            found, value = sim.wait_session_result(
                "chaos-client", seq, max_ticks=400
            )
            if found:
                assert value == seq + 1
                return
        raise AssertionError(f"session seq {seq} never completed")

    expected: list[str] = []
    for seq in range(12):
        run_client_seq(seq)
        expected.append(f"v{seq}")
        if seq % 3 == 2:
            action = chaos.choice(["crash_restart", "partition_heal", "calm"])
            if action == "crash_restart":
                victim = chaos.choice(
                    [n.id for n in sim.nodes if n.id != learner_id]
                )
                sim.crash(victim)
                sim.run(30)
                sim.restart(victim)
            elif action == "partition_heal":
                ids = [n.id for n in sim.nodes]
                chaos.shuffle(ids)
                sim.partition([ids[:2], ids[2:]])
                sim.run(40)
                sim.heal()

    # Promote the learner mid-stream and keep writing: it must keep
    # converging, now as a voter whose copy counts.  (Wait for a leader
    # first: promotion is a reconfiguration and needs one; the chaos
    # above may legitimately leave the cluster mid-election at this
    # exact tick, which is a timing artifact, not a promotion failure.)
    assert sim.wait_for_leader() is not None
    assert sim.promote_learner(learner_id)
    for seq in range(12, 15):
        run_client_seq(seq)
        expected.append(f"v{seq}")

    sim.heal()
    sim.network.drop_probability = 0.0
    sim.network.duplicate_probability = 0.0
    for node in sim.nodes:
        if not node.alive:
            sim.restart(node.id)
    sim.run_until(lambda s: s.converged(), max_ticks=3000)
    assert sim.converged()
    voters = voter_union(sim.current_config())
    for node in sim.nodes:
        if node.alive and node.id in voters:
            assert node.kv["xs"] == expected
    sim.check_invariants()
