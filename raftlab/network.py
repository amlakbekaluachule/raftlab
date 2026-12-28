"""Deterministic network model: delay, loss, duplication, reordering,
asymmetric partitions, and clock skew.

The simulator owns *when* things happen; this module owns *what the wire
does to a message* and *what time each node thinks it is*.  Every random
decision draws from the simulator's single seeded RNG, so a run replays
bit-for-bit.

Modelled effects:

* **Variable delay** — each message is delayed uniformly in
  ``[min_delay, max_delay]``; because delays differ per message, later
  messages routinely overtake earlier ones (**reordering**), which the
  model counts per directed link.
* **Loss and duplication** — per-message drop / duplicate probabilities.
* **Partitions** — symmetric splits (no traffic between groups) and
  **asymmetric** ones: traffic may flow ``A -> B`` while ``B -> A`` is
  black-holed, the classic "leader can shout but cannot hear" failure.
* **Clock skew** — each node has an offset (and an optional slow drift)
  applied to the global clock whenever the simulator consults or ticks
  that node.  Skew stretches/compresses election timers and read leases
  exactly as it would on real hardware with unsynchronized clocks.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class NetworkConfig:
    min_delay: int = 1
    max_delay: int = 3
    drop_probability: float = 0.0
    duplicate_probability: float = 0.0


@dataclass
class NetworkStats:
    sent: int = 0
    delivered: int = 0
    dropped: int = 0
    duplicated: int = 0
    partitioned_drops: int = 0
    asymmetric_drops: int = 0
    reordered: int = 0


class NetworkModel:
    """Stateful wire model shared by all nodes in one simulation."""

    def __init__(self, rng: random.Random, config: NetworkConfig | None = None) -> None:
        self.rng = rng
        self.config = config or NetworkConfig()
        self.stats = NetworkStats()
        # Directed blocks: (src, dst) pairs whose traffic is black-holed.
        self._blocked: set[tuple[int, int]] = set()
        # Pairs blocked by an explicitly asymmetric rule, tracked apart so
        # reports can distinguish one-way failures from full partitions.
        self._asymmetric: set[tuple[int, int]] = set()
        # Highest sequence number delivered so far per directed link; a
        # delivery below it is, by definition, a reordering.
        self._last_delivered_seq: dict[tuple[int, int], int] = {}
        # Clock model: offset per node plus a slow drift (ticks of skew
        # gained per global tick, may be fractional / negative).
        self._clock_offset: dict[int, float] = {}
        self._clock_drift: dict[int, float] = {}

    # ------------------------------------------------------------ partitions
    def block(self, src: int, dst: int) -> None:
        self._blocked.add((src, dst))

    def block_between_groups(self, groups: list[list[int]]) -> None:
        """Symmetric partition: no traffic between different groups."""
        owner: dict[int, int] = {}
        for gi, group in enumerate(groups):
            for node_id in group:
                owner[node_id] = gi
        ids = sorted(owner)
        for a in ids:
            for b in ids:
                if a != b and owner[a] != owner[b]:
                    self._blocked.add((a, b))

    def block_one_way(self, src_group: list[int], dst_group: list[int]) -> None:
        """Asymmetric partition: ``src_group -> dst_group`` traffic dies,
        while the reverse direction keeps flowing."""
        for a in src_group:
            for b in dst_group:
                if a != b:
                    self._blocked.add((a, b))
                    self._asymmetric.add((a, b))

    def heal(self) -> None:
        self._blocked.clear()
        self._asymmetric.clear()

    def is_blocked(self, src: int, dst: int) -> bool:
        return (src, dst) in self._blocked

    # ------------------------------------------------------------ wire behavior
    def transmit(self, src: int, dst: int) -> list[int]:
        """Decide the fate of one message.

        Returns the list of delivery delays (one entry per copy that will
        be delivered); an empty list means the message was lost (partition
        or random drop).  Updates the wire statistics.
        """
        self.stats.sent += 1
        if (src, dst) in self._blocked:
            self.stats.partitioned_drops += 1
            if (src, dst) in self._asymmetric:
                self.stats.asymmetric_drops += 1
            return []
        cfg = self.config
        if self.rng.random() < cfg.drop_probability:
            self.stats.dropped += 1
            return []
        copies = 1
        if self.rng.random() < cfg.duplicate_probability:
            copies = 2
            self.stats.duplicated += 1
        return [self.rng.randint(cfg.min_delay, cfg.max_delay) for _ in range(copies)]

    def note_delivery(self, src: int, dst: int, seq: int) -> None:
        """Record a delivery; count it if it overtook an earlier message."""
        self.stats.delivered += 1
        key = (src, dst)
        if seq < self._last_delivered_seq.get(key, -1):
            self.stats.reordered += 1
        else:
            self._last_delivered_seq[key] = seq

    # ---------------------------------------------------------------- clocks
    def set_clock_skew(self, node_id: int, offset: float) -> None:
        """Set a node's clock offset relative to the global clock."""
        self._clock_offset[node_id] = float(offset)

    def set_clock_drift(self, node_id: int, drift_per_tick: float) -> None:
        """Set a node's clock drift (skew gained per global tick)."""
        self._clock_drift[node_id] = float(drift_per_tick)

    def clear_clock_faults(self) -> None:
        self._clock_offset.clear()
        self._clock_drift.clear()

    def clock_offset(self, node_id: int) -> float:
        return self._clock_offset.get(node_id, 0.0)

    def local_now(self, node_id: int, global_now: int) -> int:
        """The time ``node_id`` believes it is at global tick ``global_now``."""
        return int(global_now + self._clock_offset.get(node_id, 0.0))

    def advance_clocks(self) -> None:
        """Apply one tick of drift to every drifting clock."""
        for node_id, drift in self._clock_drift.items():
            self._clock_offset[node_id] = self._clock_offset.get(node_id, 0.0) + drift
