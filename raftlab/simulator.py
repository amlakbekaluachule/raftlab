"""Deterministic discrete-event simulator with fault injection.

Time advances in ticks.  Every source of randomness (election timeouts,
message delay/drop/duplicate, chaos schedule) draws from one seeded RNG, so
``Simulator(..., seed=7)`` replays bit-for-bit on any machine.

Faults supported:

* message **delay** (uniform in a range; variable delay also reorders),
* message **drop** and **duplicate** with configurable probabilities,
* **partitions** — arbitrary group splits; cross-group traffic is dropped,
* node **crash / restart** — persistent Raft state survives, volatile resets.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from .invariants import History, check_all
from .raft import Command, Message, RaftNode, Role


@dataclass
class NetworkConfig:
    min_delay: int = 1
    max_delay: int = 3
    drop_probability: float = 0.0
    duplicate_probability: float = 0.0


@dataclass
class Metrics:
    sent: int = 0
    delivered: int = 0
    dropped: int = 0
    duplicated: int = 0
    partitioned_drops: int = 0
    elections: int = 0
    client_writes: int = 0
    client_writes_rejected: int = 0


class Simulator:
    def __init__(
        self,
        cluster_size: int = 5,
        seed: int = 7,
        network: Optional[NetworkConfig] = None,
        election_timeout: tuple[int, int] = (15, 30),
        heartbeat_interval: int = 5,
        record_timeline: bool = True,
    ) -> None:
        if cluster_size < 1:
            raise ValueError("cluster_size must be >= 1")
        self.rng = random.Random(seed)
        self.seed = seed
        self.network = network or NetworkConfig()
        self.now = 0
        self.nodes = [
            RaftNode(
                node_id=i,
                peers=[j for j in range(cluster_size) if j != i],
                rng=self.rng,
                election_timeout=election_timeout,
                heartbeat_interval=heartbeat_interval,
            )
            for i in range(cluster_size)
        ]
        self._queue: list[tuple[int, int, Message]] = []
        self._seq = 0
        self._blocked: set[tuple[int, int]] = set()
        self.metrics = Metrics()
        self.history = History()
        self._seen_leaders: set[tuple[int, int]] = set()
        self.timeline: list[str] = []
        self.record_timeline = record_timeline
        self._prev_roles = [n.role for n in self.nodes]

    # ------------------------------------------------------------- inspection
    def leader(self) -> Optional[RaftNode]:
        """Current leader with the highest term (there may be stale ones)."""
        leaders = [n for n in self.nodes if n.alive and n.role is Role.LEADER]
        return max(leaders, key=lambda n: (n.current_term, n.id), default=None)

    def leaders(self) -> list[RaftNode]:
        return [n for n in self.nodes if n.alive and n.role is Role.LEADER]

    def log(self, event: str) -> None:
        if self.record_timeline:
            self.timeline.append(f"t={self.now:>4}  {event}")

    # ---------------------------------------------------------------- faults
    def partition(self, groups: list[list[int]]) -> None:
        """Block all traffic between different groups."""
        self._blocked = set()
        owner: dict[int, int] = {}
        for gi, group in enumerate(groups):
            for node_id in group:
                owner[node_id] = gi
        for a in range(len(self.nodes)):
            for b in range(len(self.nodes)):
                if a != b and owner.get(a, -1) != owner.get(b, -2):
                    self._blocked.add((a, b))
        self.log(f"PARTITION {groups}")

    def heal(self) -> None:
        if self._blocked:
            self.log("HEAL partition")
        self._blocked = set()

    def crash(self, node_id: int) -> None:
        self.nodes[node_id].crash()
        self.log(f"CRASH node {node_id}")

    def restart(self, node_id: int) -> None:
        self.nodes[node_id].restart(self.now)
        self.log(f"RESTART node {node_id} (term={self.nodes[node_id].current_term}, "
                 f"log={len(self.nodes[node_id].log)} entries)")

    # --------------------------------------------------------------- network
    def _send(self, messages: list[Message]) -> None:
        for msg in messages:
            self.metrics.sent += 1
            if (msg.src, msg.dst) in self._blocked:
                self.metrics.partitioned_drops += 1
                continue
            if self.rng.random() < self.network.drop_probability:
                self.metrics.dropped += 1
                continue
            copies = 1
            if self.rng.random() < self.network.duplicate_probability:
                copies = 2
                self.metrics.duplicated += 1
            for _ in range(copies):
                delay = self.rng.randint(self.network.min_delay, self.network.max_delay)
                self._seq += 1
                heapq.heappush(self._queue, (self.now + delay, self._seq, msg))

    # ------------------------------------------------------------ client API
    def client_write(self, command: Command, node_id: Optional[int] = None) -> Optional[tuple[int, int]]:
        """Submit a command to the leader (or a specific node).

        Returns ``(leader_id, log_index)`` or ``None`` if rejected (no leader
        / target is not leader).  Acceptance is not commitment — poll
        :meth:`is_committed`.
        """
        target = self.nodes[node_id] if node_id is not None else self.leader()
        if target is None:
            self.metrics.client_writes_rejected += 1
            self.log(f"CLIENT {command} rejected: no leader")
            return None
        index = target.client_command(command, self.now)
        if index is None:
            self.metrics.client_writes_rejected += 1
            self.log(f"CLIENT {command} rejected by node {target.id} (not leader)")
            return None
        self.metrics.client_writes += 1
        self.log(f"CLIENT {command} -> leader {target.id} at index {index}")
        self._send(target.broadcast())
        return target.id, index

    def is_committed(self, index: int) -> bool:
        return any(n.commit_index >= index for n in self.nodes)

    # ------------------------------------------------------------------ run
    def step(self) -> None:
        self.now += 1
        # Deliver due messages first, then let timers fire.
        due: list[Message] = []
        while self._queue and self._queue[0][0] <= self.now:
            _, _, msg = heapq.heappop(self._queue)
            due.append(msg)
        for msg in due:
            self.metrics.delivered += 1
            self._send(self.nodes[msg.dst].receive(msg, self.now))
        for node in self.nodes:
            self._send(node.tick(self.now))
        self._observe()

    def _observe(self) -> None:
        for i, node in enumerate(self.nodes):
            if node.role is Role.LEADER and self._prev_roles[i] is not Role.LEADER:
                self.metrics.elections += 1
                self.log(f"LEADER node {node.id} elected for term {node.current_term}")
            if node.role is Role.CANDIDATE and self._prev_roles[i] is Role.FOLLOWER:
                self.log(f"ELECTION node {node.id} starts term {node.current_term}")
            self._prev_roles[i] = node.role
        self.history.observe(self.nodes, self._seen_leaders)

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.step()

    def run_until(self, predicate: Callable[["Simulator"], bool], max_ticks: int = 2000) -> bool:
        for _ in range(max_ticks):
            if predicate(self):
                return True
            self.step()
        return predicate(self)

    def wait_for_leader(self, max_ticks: int = 500) -> Optional[RaftNode]:
        self.run_until(lambda s: s.leader() is not None, max_ticks)
        return self.leader()

    def wait_committed(self, index: int, max_ticks: int = 500) -> bool:
        return self.run_until(lambda s: s.is_committed(index), max_ticks)

    def check_invariants(self) -> dict[str, bool]:
        return check_all(self.nodes, self.history)

    def converged(self) -> bool:
        """All alive nodes share the same log prefix up to the max commit."""
        alive = [n for n in self.nodes if n.alive]
        if not alive:
            return True
        target = max(n.commit_index for n in alive)
        reference = None
        for node in alive:
            if node.commit_index < target or len(node.log) <= target:
                return False
            prefix = node.log[: target + 1]
            if reference is None:
                reference = prefix
            elif prefix != reference:
                return False
        return True


def chaos_run(
    seed: int,
    cluster_size: int = 5,
    duration: int = 1500,
    write_every: int = 40,
) -> Simulator:
    """Randomized fault-injection run; invariants checked at the end.

    Periodically crashes/restarts nodes, partitions and heals the network,
    varies loss, and issues client writes — then heals everything, restarts
    all nodes, and lets the cluster settle so convergence can be asserted.
    """
    sim = Simulator(
        cluster_size=cluster_size,
        seed=seed,
        network=NetworkConfig(min_delay=1, max_delay=5, drop_probability=0.05,
                              duplicate_probability=0.02),
        record_timeline=False,
    )
    chaos = random.Random(seed * 1_000_003 + 17)
    sim.wait_for_leader()
    write_no = 0
    for tick in range(duration):
        sim.step()
        if tick % write_every == 0:
            write_no += 1
            sim.client_write({"op": "set", "key": f"k{write_no % 8}", "value": write_no})
        if tick % 120 == 119:
            action = chaos.choice(["crash", "restart", "partition", "heal", "loss"])
            if action == "crash":
                sim.crash(chaos.randrange(cluster_size))
            elif action == "restart":
                sim.restart(chaos.randrange(cluster_size))
            elif action == "partition":
                ids = list(range(cluster_size))
                chaos.shuffle(ids)
                cut = chaos.randrange(1, cluster_size)
                sim.partition([ids[:cut], ids[cut:]])
            elif action == "heal":
                sim.heal()
            else:
                sim.network.drop_probability = chaos.choice([0.0, 0.05, 0.15, 0.3])
    # Heal everything and settle.
    sim.heal()
    sim.network.drop_probability = 0.0
    sim.network.duplicate_probability = 0.0
    for node in sim.nodes:
        if not node.alive:
            sim.restart(node.id)
    # A stale leader from a minority partition may still believe it leads
    # at an old term while other nodes have moved on to higher terms; a
    # write it accepts would be overwritten once the higher-term leader is
    # elected.  Wait for a leader whose term is current, and retry the
    # final write — as a real client would — if leadership changes under it.
    for _ in range(10):
        sim.run_until(
            lambda s: (leader := s.leader()) is not None
            and leader.current_term >= max(n.current_term for n in s.nodes),
            max_ticks=1000,
        )
        if sim.client_write({"op": "set", "key": "final", "value": seed}) is None:
            continue
        if sim.run_until(
            lambda s: any(n.kv.get("final") == seed for n in s.nodes),
            max_ticks=1000,
        ):
            break
    sim.run(200)
    sim.check_invariants()
    return sim
