"""Deterministic discrete-event simulator with fault injection.

Time advances in ticks.  Every source of randomness (election timeouts,
message delay/drop/duplicate, chaos schedule) draws from one seeded RNG —
via the :class:`~raftlab.network.NetworkModel` for wire decisions — so
``Simulator(..., seed=7)`` replays bit-for-bit on any machine.

Faults supported:

* message **delay** (uniform in a range; variable delay also reorders),
  **drop** and **duplicate** with configurable probabilities,
* **partitions** — arbitrary group splits; cross-group traffic is dropped,
* **asymmetric partitions** — traffic one way only,
* **clock skew / drift** per node (see :mod:`raftlab.network`),
* node **crash / restart** — persistent Raft state survives, volatile resets,
* **membership churn** — servers can be added at runtime and the cluster
  reconfigured through joint consensus (see :mod:`raftlab.config`).

The simulator also exposes the client-facing operations a real deployment
would route through a leader: writes (:meth:`Simulator.client_write`) and
linearizable reads (:meth:`Simulator.client_read`, ReadIndex or lease).
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .config import Configuration, voter_union
from .invariants import History, check_all
from .network import NetworkConfig, NetworkModel
from .raft import Command, Message, RaftNode, Role, session_command


@dataclass
class Metrics:
    sent: int = 0
    delivered: int = 0
    dropped: int = 0
    duplicated: int = 0
    partitioned_drops: int = 0
    asymmetric_drops: int = 0
    reordered: int = 0
    elections: int = 0
    client_writes: int = 0
    client_writes_rejected: int = 0
    reads_served: int = 0
    reads_rejected: int = 0


@dataclass
class ReadResult:
    """Outcome of a linearizable read attempt.

    ``ok`` False means the read was *rejected* (no leader, leadership not
    confirmed, lease expired) — never that the key is missing.  A served
    read of a missing key returns ``ok=True, value=None``.
    """

    ok: bool
    value: Any = None
    leader_id: Optional[int] = None
    read_index: int = -1


class Simulator:
    def __init__(
        self,
        cluster_size: int = 5,
        seed: int = 7,
        network: Optional[NetworkConfig] = None,
        election_timeout: tuple[int, int] = (15, 30),
        heartbeat_interval: int = 5,
        record_timeline: bool = True,
        *,
        node_class: type[RaftNode] = RaftNode,
        prevote_enabled: bool = True,
        check_quorum_enabled: bool = True,
        snapshot_threshold: Optional[int] = None,
        snapshot_chunk_bytes: int = 512,
    ) -> None:
        if cluster_size < 1:
            raise ValueError("cluster_size must be >= 1")
        self.rng = random.Random(seed)
        self.seed = seed
        self.model = NetworkModel(self.rng, network or NetworkConfig())
        self.network = self.model.config  # backwards-compatible alias
        self.node_class = node_class
        self._node_kwargs = dict(
            election_timeout=election_timeout,
            heartbeat_interval=heartbeat_interval,
            prevote_enabled=prevote_enabled,
            check_quorum_enabled=check_quorum_enabled,
            snapshot_threshold=snapshot_threshold,
            snapshot_chunk_bytes=snapshot_chunk_bytes,
        )
        self.now = 0
        self.nodes = [
            self._make_node(i, [j for j in range(cluster_size) if j != i])
            for i in range(cluster_size)
        ]
        self._queue: list[tuple[int, int, Message]] = []
        self._seq = 0
        self.metrics = Metrics()
        self.history = History()
        self._seen_leaders: set[tuple[int, int]] = set()
        self.timeline: list[str] = []
        self.record_timeline = record_timeline
        self._prev_roles = [n.role for n in self.nodes]

    def _make_node(
        self,
        node_id: int,
        peers: list[int],
        initial_config: Optional[Configuration] = None,
    ) -> RaftNode:
        return self.node_class(
            node_id=node_id,
            peers=peers,
            rng=self.rng,
            initial_config=initial_config,
            **self._node_kwargs,
        )

    def _local(self, node_id: int) -> int:
        """Node ``node_id``'s (possibly skewed) view of the current tick."""
        return self.model.local_now(node_id, self.now)

    # ------------------------------------------------------------- inspection
    def leader(self) -> Optional[RaftNode]:
        """Current leader with the highest term (there may be stale ones)."""
        leaders = [n for n in self.nodes if n.alive and n.role is Role.LEADER]
        return max(leaders, key=lambda n: (n.current_term, n.id), default=None)

    def leaders(self) -> list[RaftNode]:
        return [n for n in self.nodes if n.alive and n.role is Role.LEADER]

    def current_config(self) -> Configuration:
        """The freshest configuration known (the leader's, if any)."""
        leader = self.leader()
        if leader is not None:
            return leader.config
        return self.nodes[0].config

    def log(self, event: str) -> None:
        if self.record_timeline:
            self.timeline.append(f"t={self.now:>4}  {event}")

    def aggregate_node_stats(self) -> dict[str, int]:
        """Sum the per-node diagnostic counters (snapshots, prevotes, …)."""
        totals: dict[str, int] = {}
        for node in self.nodes:
            for key, value in node.stats.items():
                totals[key] = totals.get(key, 0) + value
        return totals

    # ---------------------------------------------------------------- faults
    def partition(self, groups: list[list[int]]) -> None:
        """Block all traffic between different groups."""
        self.model.block_between_groups(groups)
        self.log(f"PARTITION {groups}")

    def partition_one_way(self, src_group: list[int], dst_group: list[int]) -> None:
        """Asymmetric partition: ``src_group -> dst_group`` traffic is
        dropped; the reverse direction keeps flowing."""
        self.model.block_one_way(src_group, dst_group)
        self.log(f"PARTITION one-way {src_group} -/-> {dst_group}")

    def block_directed(self, src: int, dst: int) -> None:
        self.model.block(src, dst)

    def heal(self) -> None:
        self.model.heal()
        self.log("HEAL partition")

    def set_clock_skew(self, node_id: int, offset: float) -> None:
        self.model.set_clock_skew(node_id, offset)
        self.log(f"CLOCK SKEW node {node_id} offset={offset:+}")

    def set_clock_drift(self, node_id: int, drift_per_tick: float) -> None:
        self.model.set_clock_drift(node_id, drift_per_tick)
        self.log(f"CLOCK DRIFT node {node_id} drift={drift_per_tick:+}/tick")

    def crash(self, node_id: int) -> None:
        self.nodes[node_id].crash()
        self.log(f"CRASH node {node_id}")

    def restart(self, node_id: int) -> None:
        self.nodes[node_id].restart(self._local(node_id))
        node = self.nodes[node_id]
        self.log(f"RESTART node {node_id} (term={node.current_term}, "
                 f"log={node.last_log_index + 1} entries, "
                 f"snapshot@{node.last_included_index})")

    # ------------------------------------------------------------- membership
    def add_server(self) -> int:
        """Start a brand-new, empty server and return its id.

        The server is *not* a voter yet: it joins the configuration only
        through a joint-consensus reconfiguration that names it.  Until
        then it never campaigns (it is not in its own configuration).
        """
        new_id = len(self.nodes)
        for node in self.nodes:
            node.peers.append(new_id)
        node = self._make_node(
            new_id,
            peers=list(range(new_id)),
            initial_config=self.current_config(),
        )
        self.nodes.append(node)
        self._prev_roles.append(node.role)
        self.log(f"ADD SERVER node {new_id} (not yet a voter)")
        return new_id

    def set_learners(self, learners: set[int]) -> Optional[int]:
        """Replace the learner set via a plain config entry on the leader.

        Returns the entry's log index, or None if there is no leader or
        a voter reconfiguration is in flight.
        """
        leader = self.leader()
        if leader is None:
            return None
        index = leader.propose_learners(set(learners), self._local(leader.id))
        if index is None:
            return None
        self.log(f"LEARNERS -> {sorted(learners)} at index {index} (leader {leader.id})")
        self._send(leader.broadcast())
        return index

    def add_learner(self, max_ticks: int = 2000) -> Optional[int]:
        """Start a new server and enroll it as a learner.

        The learner receives replication and applies committed entries
        immediately, but holds no vote until :meth:`promote_learner`.
        Returns the new node's id, or None if enrollment did not commit.
        """
        new_id = self.add_server()
        leader = self.leader()
        if leader is None:
            return None
        from .config import learner_set

        index = self.set_learners(set(learner_set(leader.config)) | {new_id})
        if index is None:
            return None
        if not self.run_until(lambda s: s.is_committed(index), max_ticks):
            return None
        return new_id

    def promote_learner(self, learner_id: int, max_ticks: int = 3000) -> bool:
        """Promote a learner to voter through joint consensus.

        The joint entry moves the learner into the new voter set (and
        out of the learner set); the final entry retires the old
        configuration.  Exactly the ordinary reconfiguration path — a
        promotion *is* a membership change.
        """
        config = self.current_config()
        new_voters = set(voter_union(config)) | {learner_id}
        return self.reconfigure(new_voters, max_ticks=max_ticks)

    def begin_reconfiguration(self, new_voters: set[int]) -> Optional[int]:
        """Phase 1 of joint consensus: the leader appends ``C_old,new``.

        Returns the joint entry's log index, or None if there is no leader
        or a reconfiguration is already in flight.
        """
        leader = self.leader()
        if leader is None:
            return None
        index = leader.propose_joint_config(set(new_voters), self._local(leader.id))
        if index is None:
            return None
        self.log(f"RECONFIGURE joint -> {sorted(new_voters)} at index {index} "
                 f"(leader {leader.id})")
        self._send(leader.broadcast())
        return index

    def finish_reconfiguration(self, new_voters: set[int]) -> Optional[int]:
        """Phase 2: the leader appends the plain ``C_new`` entry.

        Safe to call on a *different* leader than phase 1: if leadership
        changed mid-reconfiguration, the new leader's log already carries
        the joint entry, and it can finalize the change itself.
        """
        leader = self.leader()
        if leader is None:
            return None
        index = leader.propose_final_config(set(new_voters), self._local(leader.id))
        if index is None:
            return None
        self.log(f"RECONFIGURE final -> {sorted(new_voters)} at index {index} "
                 f"(leader {leader.id})")
        self._send(leader.broadcast())
        return index

    def reconfigure(self, new_voters: set[int], max_ticks: int = 3000) -> bool:
        """Drive a full joint-consensus reconfiguration to commitment."""
        joint_index = self.begin_reconfiguration(new_voters)
        if joint_index is None:
            return False
        if not self.run_until(lambda s: s.is_committed(joint_index), max_ticks):
            return False
        final_index = self.finish_reconfiguration(new_voters)
        if final_index is None:
            return False
        return self.run_until(lambda s: s.is_committed(final_index), max_ticks)

    # --------------------------------------------------------------- network
    def _send(self, messages: list[Message]) -> None:
        for msg in messages:
            for delay in self.model.transmit(msg.src, msg.dst):
                self._seq += 1
                heapq.heappush(self._queue, (self.now + delay, self._seq, msg))

    def _sync_metrics(self) -> None:
        stats = self.model.stats
        self.metrics.sent = stats.sent
        self.metrics.delivered = stats.delivered
        self.metrics.dropped = stats.dropped
        self.metrics.duplicated = stats.duplicated
        self.metrics.partitioned_drops = stats.partitioned_drops
        self.metrics.asymmetric_drops = stats.asymmetric_drops
        self.metrics.reordered = stats.reordered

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
        index = target.client_command(command, self._local(target.id))
        if index is None:
            self.metrics.client_writes_rejected += 1
            self.log(f"CLIENT {command} rejected by node {target.id} (not leader)")
            return None
        self.metrics.client_writes += 1
        self.log(f"CLIENT {command} -> leader {target.id} at index {index}")
        self._send(target.broadcast())
        return target.id, index

    def client_session_write(
        self, client_id: str, seq: int, command: Command, node_id: Optional[int] = None
    ) -> Optional[tuple[int, int]]:
        """Submit ``command`` under the ``(client_id, seq)`` session envelope.

        Same contract as :meth:`client_write` — acceptance is not
        commitment.  The client learns the outcome through
        :meth:`session_result`; retrying the same ``(client_id, seq)``
        after a timeout or a leader change is safe and is the intended
        usage (exactly-once, dissertation §8).
        """
        return self.client_write(session_command(client_id, seq, command), node_id=node_id)

    def session_result(self, client_id: str, seq: int) -> tuple[bool, Any]:
        """The recorded result for ``(client_id, seq)`` from any node that
        has applied it.  Every replica records the same result for the
        same pair, so the first hit is authoritative."""
        for node in self.nodes:
            found, result = node.session_result(client_id, seq)
            if found:
                return True, result
        return False, None

    def wait_session_result(
        self, client_id: str, seq: int, max_ticks: int = 1000
    ) -> tuple[bool, Any]:
        """Run until some node has applied ``(client_id, seq)`` (or give up)."""
        self.run_until(lambda s: s.session_result(client_id, seq)[0], max_ticks)
        return self.session_result(client_id, seq)

    def client_read(
        self,
        key: str,
        mode: str = "readindex",
        node_id: Optional[int] = None,
        max_ticks: int = 600,
    ) -> ReadResult:
        """Linearizable read of ``key`` from the leader.

        ``mode="readindex"`` runs the ReadIndex protocol: the leader takes
        its current commit index, confirms leadership with a heartbeat
        round to a quorum, and serves the read once its state machine has
        applied up to that index.  ``mode="lease"`` serves locally if the
        leader's lease is still valid.  Either way, a read that cannot be
        proven linearizable is *rejected* (``ReadResult.ok`` False) rather
        than served stale.
        """
        if mode not in ("readindex", "lease"):
            raise ValueError(f"unknown read mode {mode!r}")
        target = self.nodes[node_id] if node_id is not None else self.leader()
        if target is None or not target.alive or target.role is not Role.LEADER:
            self.metrics.reads_rejected += 1
            return ReadResult(ok=False, leader_id=None if target is None else target.id)
        if mode == "lease":
            ok, value = target.lease_read(key, self._local(target.id))
            if ok:
                self.metrics.reads_served += 1
                return ReadResult(ok=True, value=value, leader_id=target.id,
                                  read_index=target.commit_index)
            self.metrics.reads_rejected += 1
            return ReadResult(ok=False, leader_id=target.id,
                              read_index=target.commit_index)
        read_id = target.begin_read(self._local(target.id))
        if read_id is None:
            self.metrics.reads_rejected += 1
            return ReadResult(ok=False, leader_id=target.id)
        read_index = target.read_index_of(read_id)
        self._send(target.read_heartbeat(read_id))
        for _ in range(max_ticks):
            status = target.read_status(read_id)
            if status == "confirmed" and target.last_applied >= read_index:
                ok, value = target.read_value(read_id, key)
                if ok:
                    self.metrics.reads_served += 1
                    return ReadResult(ok=True, value=value, leader_id=target.id,
                                      read_index=read_index)
                break
            if status == "lost":
                break
            self.step()
        self.metrics.reads_rejected += 1
        return ReadResult(ok=False, leader_id=target.id, read_index=read_index)

    def is_committed(self, index: int) -> bool:
        return any(n.commit_index >= index for n in self.nodes)

    # ------------------------------------------------------------------ run
    def step(self) -> None:
        self.now += 1
        self.model.advance_clocks()
        # Deliver due messages first, then let timers fire.
        due: list[tuple[int, Message]] = []
        while self._queue and self._queue[0][0] <= self.now:
            _, seq, msg = heapq.heappop(self._queue)
            due.append((seq, msg))
        for seq, msg in due:
            self.model.note_delivery(msg.src, msg.dst, seq)
            self._send(self.nodes[msg.dst].receive(msg, self._local(msg.dst)))
        for node in self.nodes:
            self._send(node.tick(self._local(node.id)))
        self._sync_metrics()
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
        """All alive *voter* nodes share the same log prefix up to the max
        commit index.  (Removed servers are allowed to lag: they are no
        longer part of the cluster's contract.)"""
        voters = voter_union(self.current_config())
        alive = [n for n in self.nodes if n.alive and n.id in voters]
        if not alive:
            return True
        target = max(n.commit_index for n in alive)
        reference: Optional[list] = None
        for node in alive:
            if node.commit_index < target:
                return False
            prefix = [node.entry_at(i) for i in range(target + 1)]
            if any(entry is None for entry in prefix):
                return False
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
    *,
    snapshot_threshold: Optional[int] = None,
    prevote_enabled: bool = True,
    check_quorum_enabled: bool = True,
) -> Simulator:
    """Randomized fault-injection run; invariants checked at the end.

    Periodically crashes/restarts nodes, partitions (symmetrically and
    one-way) and heals the network, skews clocks, varies loss, and issues
    client writes — then heals everything, restarts all nodes, and lets
    the cluster settle so convergence can be asserted.
    """
    sim = Simulator(
        cluster_size=cluster_size,
        seed=seed,
        network=NetworkConfig(min_delay=1, max_delay=5, drop_probability=0.05,
                              duplicate_probability=0.02),
        record_timeline=False,
        snapshot_threshold=snapshot_threshold,
        prevote_enabled=prevote_enabled,
        check_quorum_enabled=check_quorum_enabled,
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
            action = chaos.choice(
                ["crash", "restart", "partition", "heal", "loss", "skew", "asym"]
            )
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
            elif action == "skew":
                sim.set_clock_skew(
                    chaos.randrange(cluster_size),
                    chaos.choice([-25, -10, 0, 10, 25]),
                )
            elif action == "asym":
                ids = list(range(cluster_size))
                chaos.shuffle(ids)
                cut = chaos.randrange(1, cluster_size)
                sim.partition_one_way(ids[:cut], ids[cut:])
            else:
                sim.network.drop_probability = chaos.choice([0.0, 0.05, 0.15, 0.3])
    # Heal everything and settle.
    sim.heal()
    sim.model.clear_clock_faults()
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
