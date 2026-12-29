"""Core Raft consensus logic (Ongaro & Ousterhout, 2014), extended with
the dissertation's production features:

* **Joint consensus** membership changes (dissertation ch. 4) — see
  :mod:`raftlab.config`.
* **Log compaction / snapshotting** (§7) with chunked InstallSnapshot.
* **PreVote** (§9.6) — a disrupted server cannot inflate its term and
  force a healthy leader to step down, because it must first win a
  "pre-election" that does not change any term.
* **CheckQuorum** (§6.4 in some editions / dissertation §4.2.3) — a leader
  that can no longer reach a quorum steps down instead of serving stale
  authority indefinitely.
* **Linearizable reads** — ReadIndex (dissertation §6.4) and lease-based
  reads (§6.4 / §8): a read is only served once the leader has confirmed,
  via a heartbeat round or a valid lease, that it is still the leader for
  the term in which the read index was taken.

This module is deliberately transport-free: a :class:`RaftNode` consumes
messages and clock ticks and *returns* messages to send.  The deterministic
simulator in :mod:`raftlab.simulator` owns time, the network, crashes and
partitions, which makes every run perfectly reproducible from a seed.

Log indexes are 0-based and *absolute*: ``-1`` is the sentinel "before the
log" index.  After compaction, entries up to ``last_included_index`` live
only in the node's snapshot; ``self.log`` holds the suffix after it, so
the entry at absolute index ``i`` is ``self.log[i - last_included_index
- 1]``.  All index arithmetic in this module goes through the helpers
(:meth:`RaftNode._term_at`, :meth:`RaftNode.entry_at`) so the compaction
offset is applied exactly once per access.

Persistent state (survives crash/restart): ``current_term``, ``voted_for``,
``log``, and the latest snapshot.  Volatile state (reset on restart):
role, ``commit_index``/``last_applied`` (rebuilt from snapshot + log),
the key-value state machine, and leader bookkeeping.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from .config import (
    Configuration,
    JointConfig,
    Config,
    config_command,
    is_quorum,
    joint_config_command,
    learner_set,
    member_union,
    parse_config_command,
    quorum_count_ok,
    voter_union,
)
from .raft_types import (
    Command,
    LogEntry,
    append_command,
    delete_command,
    noop_command,
    session_command,
    set_command,
)
from .snapshot import Snapshot, SnapshotReceiver

__all__ = [
    "Command",
    "LogEntry",
    "Message",
    "RaftNode",
    "Role",
    "append_command",
    "delete_command",
    "noop_command",
    "session_command",
    "set_command",
]

_NO_LEADER_CONTACT = -(10**9)


class Role(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass
class Message:
    """One Raft RPC (request or response)."""

    kind: str  # request_vote | request_vote_reply | append_entries |
    #            append_entries_reply | prevote | prevote_reply |
    #            install_snapshot | install_snapshot_reply | timeout_now
    src: int
    dst: int
    term: int
    # RequestVote / PreVote
    last_log_index: int = -1
    last_log_term: int = 0
    vote_granted: bool = False
    # AppendEntries
    prev_log_index: int = -1
    prev_log_term: int = 0
    entries: tuple[LogEntry, ...] = ()
    leader_commit: int = -1
    success: bool = False
    match_index: int = -1
    conflict_index: int = -1
    conflict_term: int = -1
    # InstallSnapshot
    snapshot_index: int = -1
    snapshot_term: int = 0
    snapshot_offset: int = 0
    snapshot_data: bytes = b""
    snapshot_done: bool = False
    # ReadIndex: identifies the read whose leadership-confirmation
    # heartbeat this AppendEntries (or its reply) belongs to.
    read_id: int = -1


@dataclass
class _PendingRead:
    """A ReadIndex read waiting for its confirmation heartbeat round.

    ``round_id`` is the id of the read whose heartbeat round confirms
    this one, when it is batched onto an in-flight round; -1 means this
    read leads its own round.  Batched reads share the round leader's
    ``acks`` set object, so one quorum of heartbeat replies confirms
    every read in the round at once — each still serves at its own
    ``read_index``.
    """

    read_index: int
    term: int
    acks: set[int]
    confirmed: bool = False
    round_id: int = -1


class RaftNode:
    def __init__(
        self,
        node_id: int,
        peers: list[int],
        rng: random.Random,
        election_timeout: tuple[int, int] = (15, 30),
        heartbeat_interval: int = 5,
        *,
        prevote_enabled: bool = True,
        check_quorum_enabled: bool = True,
        snapshot_threshold: Optional[int] = None,
        snapshot_chunk_bytes: int = 512,
        initial_config: Optional[Configuration] = None,
    ) -> None:
        self.id = node_id
        self.peers = list(peers)
        self.rng = rng
        self.election_timeout_range = election_timeout
        self.heartbeat_interval = heartbeat_interval
        self.prevote_enabled = prevote_enabled
        self.check_quorum_enabled = check_quorum_enabled
        self.snapshot_threshold = snapshot_threshold
        self.snapshot_chunk_bytes = snapshot_chunk_bytes

        # --- persistent state ---
        self.current_term = 0
        self.voted_for: Optional[int] = None
        self.log: list[LogEntry] = []  # suffix after the snapshot
        self.snapshot: Optional[Snapshot] = None
        self.last_included_index = -1
        self.last_included_term = 0

        # --- configuration (derived from snapshot + log; see _refresh_config)
        if initial_config is None:
            initial_config = Config(frozenset([node_id, *peers]))
        self._snapshot_config: Configuration = initial_config
        self._snapshot_config_index = -1  # index up to which _snapshot_config is exact
        self.config: Configuration = initial_config
        self._latest_config_index = -1  # absolute index of newest config entry

        # --- volatile state ---
        self.role = Role.FOLLOWER
        self.commit_index = -1
        self.last_applied = -1
        self.kv: dict[str, Any] = {}
        # Full apply history (kept across restarts) for invariant checking.
        self.applied_history: dict[int, Command] = {}

        # --- client sessions (dissertation §8): exactly-once execution ---
        # session_table: client_id -> {"seq": latest executed seq,
        # "result": its result}.  session_results: (client_id, seq) ->
        # result, for every executed pair.  Both are deterministic
        # functions of the applied log, so every replica builds identical
        # tables; both are folded into snapshots so dedup survives
        # compaction and restarts.
        self.session_table: dict[str, dict[str, Any]] = {}
        self.session_results: dict[tuple[str, int], Any] = {}

        # --- leader volatile state ---
        self.next_index: dict[int, int] = {}
        self.match_index: dict[int, int] = {}
        self.votes_received: set[int] = set()
        self._last_ack: dict[int, int] = {}  # voter -> last ack tick (leader only)
        self._snapshot_send_offset: dict[int, int] = {}
        self._snapshot_payload: bytes = b""
        self._pending_reads: dict[int, _PendingRead] = {}
        self._next_read_id = 0
        # Index of this leader's first entry in its current term (the
        # no-op appended on election).  Linearizable reads may not be
        # served until that entry is committed (dissertation §6.4):
        # before it, the leader cannot know that entries a previous
        # leader committed have all reached its state machine.
        self._current_term_entry_index = -1
        # Leadership transfer (dissertation §3.10): while a transfer we
        # initiated is pending we refuse new client commands; the target
        # campaigns immediately on TimeoutNow instead of waiting out its
        # election timer.
        self._transfer_target: Optional[int] = None
        self._transfer_term: int = -1
        self._transfer_deadline: int = -1
        self._campaign_now: bool = False

        # --- prevote state ---
        self._in_prevote = False
        self._prevote_votes: set[int] = set()

        # --- snapshot receiving state ---
        self._snapshot_receiver = SnapshotReceiver()

        self.alive = True
        self.known_leader: Optional[int] = None
        self._last_leader_contact = _NO_LEADER_CONTACT
        self._election_deadline = 0
        self._next_heartbeat = 0
        # Diagnostic counters (read by the simulator's report generator).
        self.stats = {
            "snapshots_created": 0,
            "snapshot_installs": 0,
            "snapshot_chunks_sent": 0,
            "prevote_rounds": 0,
            "prevote_wins": 0,
            "checkquorum_stepdowns": 0,
            "elections_started": 0,
            "reads_confirmed": 0,
            "transfers_sent": 0,
            "transfers_completed": 0,
            "transfers_aborted": 0,
            "reads_batched": 0,
        }
        self.reset_election_timer(now=0)

    # ------------------------------------------------------------------ util
    @property
    def cluster_size(self) -> int:
        return len(voter_union(self.config))

    @property
    def majority(self) -> int:
        """Simple majority of the *current* configuration's voter union.

        Only used for the degenerate single-configuration shortcut paths;
        real quorum decisions go through :func:`raftlab.config.is_quorum`.
        """
        return len(voter_union(self.config)) // 2 + 1

    @property
    def last_log_index(self) -> int:
        return self.last_included_index + len(self.log)

    @property
    def last_log_term(self) -> int:
        return self.log[-1].term if self.log else self.last_included_term

    def _term_at(self, index: int) -> Optional[int]:
        """Term of the entry at absolute ``index`` (None if compacted away
        and not the snapshot boundary, or beyond the log)."""
        if index < 0:
            return 0
        if index == self.last_included_index:
            return self.last_included_term
        if index < self.last_included_index:
            entry = self.snapshot.entry_at(index) if self.snapshot else None
            return entry.term if entry is not None else None
        pos = index - self.last_included_index - 1
        if pos >= len(self.log):
            return None
        return self.log[pos].term

    def entry_at(self, index: int) -> Optional[LogEntry]:
        """The log entry at absolute ``index``, wherever it now lives."""
        if index < 0 or index > self.last_log_index:
            return None
        if index <= self.last_included_index:
            return self.snapshot.entry_at(index) if self.snapshot else None
        return self.log[index - self.last_included_index - 1]

    def effective_entries(self) -> list[LogEntry]:
        """The full logical log, snapshot prefix + in-memory suffix."""
        entries: list[LogEntry] = []
        for index in range(self.last_log_index + 1):
            entry = self.entry_at(index)
            assert entry is not None, f"gap in effective log at {index}"
            entries.append(entry)
        return entries

    def reset_election_timer(self, now: int) -> None:
        lo, hi = self.election_timeout_range
        self._election_deadline = now + self.rng.randint(lo, hi)

    def _step_down(self, term: int, now: int) -> None:
        """Observe a higher term: become follower, clear vote (Raft §5.1)."""
        if term > self.current_term:
            self.current_term = term
            self.voted_for = None
        self.role = Role.FOLLOWER
        self.votes_received = set()
        self._in_prevote = False
        self._prevote_votes = set()
        self._pending_reads = {}
        self._current_term_entry_index = -1
        self.reset_election_timer(now)

    # ------------------------------------------------------------- configuration
    def _refresh_config(self) -> None:
        """Recompute the effective configuration from snapshot + log.

        The latest configuration *in the log* wins, committed or not
        (dissertation §4.1).  Called after every log mutation.
        """
        config = self._snapshot_config
        latest_index = self._snapshot_config_index
        for pos, entry in enumerate(self.log):
            parsed = parse_config_command(entry.command)
            if parsed is not None:
                config = parsed
                latest_index = self.last_included_index + 1 + pos
        self.config = config
        self._latest_config_index = latest_index

    def _config_at(self, index: int) -> Configuration:
        """Configuration in effect considering only entries up to ``index``."""
        config = self._snapshot_config
        for pos, entry in enumerate(self.log):
            absolute = self.last_included_index + 1 + pos
            if absolute > index:
                break
            parsed = parse_config_command(entry.command)
            if parsed is not None:
                config = parsed
        return config

    def _is_voter(self) -> bool:
        return self.id in voter_union(self.config)

    def _is_learner(self) -> bool:
        return self.id in learner_set(self.config) and not self._is_voter()

    def propose_joint_config(
        self, new_voters: set[int], now: int, learners: Optional[set[int]] = None
    ) -> Optional[int]:
        """Leader only: append the ``C_old,new`` entry starting a
        membership change.  Returns its log index.

        ``learners`` defaults to the current learners minus any server
        being promoted into ``new_voters`` — the standard promotion
        path, in which a caught-up learner becomes a voter through the
        joint phase and stops being a learner in the same motion.
        """
        if not self.alive or self.role is not Role.LEADER:
            return None
        if isinstance(self.config, JointConfig):
            return None  # one reconfiguration at a time (§4.1)
        old = voter_union(self.config)
        if learners is None:
            learners = set(learner_set(self.config)) - set(new_voters)
        entry = LogEntry(
            self.current_term, joint_config_command(old, new_voters, learners)
        )
        return self._append_local(entry, now)

    def propose_final_config(self, new_voters: set[int], now: int) -> Optional[int]:
        """Leader only: append the plain ``C_new`` entry completing a
        membership change that is already in its joint phase.  The
        joint phase's learners carry over, minus any just promoted."""
        if not self.alive or self.role is not Role.LEADER:
            return None
        if not isinstance(self.config, JointConfig):
            return None
        if set(self.config.new) != set(new_voters):
            return None
        learners = set(learner_set(self.config)) - set(new_voters)
        entry = LogEntry(self.current_term, config_command(new_voters, learners))
        return self._append_local(entry, now)

    def propose_learners(self, learners: set[int], now: int) -> Optional[int]:
        """Leader only: replace the learner set with ``learners``.

        Learner changes travel as a *plain* config entry, not a joint
        one: learners hold no vote, so adding or removing one cannot
        split a quorum, and the two-phase joint protocol — whose whole
        purpose is quorum intersection — has nothing to protect here.
        The voter set is carried over unchanged.  Returns the entry's
        log index, or None if not leader or mid-reconfiguration.
        """
        if not self.alive or self.role is not Role.LEADER:
            return None
        if isinstance(self.config, JointConfig):
            return None  # finish the voter change first
        if set(learners) & voter_union(self.config):
            return None  # a voter cannot also be a learner
        entry = LogEntry(
            self.current_term, config_command(voter_union(self.config), learners)
        )
        return self._append_local(entry, now)

    def _append_local(self, entry: LogEntry, now: int) -> int:
        self.log.append(entry)
        self._refresh_config()
        # Give brand-new members a CheckQuorum grace period: their first
        # ack is expected within one timeout, like at leader election.
        for member in member_union(self.config):
            if member != self.id:
                self.next_index.setdefault(member, self.last_log_index + 1)
                self.match_index.setdefault(member, -1)
                self._last_ack.setdefault(member, now)
        self._advance_commit_index()
        return self.last_log_index

    # ------------------------------------------------------------- lifecycle
    def crash(self) -> None:
        self.alive = False

    def restart(self, now: int) -> None:
        """Restart with persistent state intact; volatile state rebuilt.

        The state machine is rebuilt from the snapshot (if any); log
        entries after the snapshot are replayed once the leader re-drives
        ``commit_index`` forward.
        """
        self.alive = True
        self.role = Role.FOLLOWER
        self.commit_index = self.last_included_index
        self.last_applied = self.last_included_index
        self.kv = self.snapshot.state_copy() if self.snapshot else {}
        if self.snapshot is not None:
            self.session_table = copy.deepcopy(self.snapshot.session_table)
            self.session_results = copy.deepcopy(self.snapshot.session_results)
        else:
            self.session_table = {}
            self.session_results = {}
        self.votes_received = set()
        self.next_index = {}
        self.match_index = {}
        self._last_ack = {}
        self._snapshot_send_offset = {}
        self._pending_reads = {}
        self._in_prevote = False
        self._prevote_votes = set()
        self._snapshot_receiver.reset()
        self._transfer_target = None
        self._transfer_term = -1
        self._transfer_deadline = -1
        self._campaign_now = False
        self.known_leader = None
        self._last_leader_contact = _NO_LEADER_CONTACT
        self._refresh_config()
        self.reset_election_timer(now)

    # ----------------------------------------------------------------- clock
    def tick(self, now: int) -> list[Message]:
        if not self.alive:
            return []
        if self.role is Role.LEADER:
            if self._transfer_target is not None and now > self._transfer_deadline:
                # The transferee never took over in time: resume normal
                # leadership (client commands are accepted again).
                self._transfer_target = None
                self._transfer_term = -1
                self._transfer_deadline = -1
                self.stats["transfers_aborted"] += 1
            if self.check_quorum_enabled and self._quorum_lost(now):
                # CheckQuorum: a leader cut off from its quorum must not
                # keep acting as leader.  Step down and let the reachable
                # majority elect a replacement.
                self.stats["checkquorum_stepdowns"] += 1
                self.role = Role.FOLLOWER
                self.known_leader = None
                self._pending_reads = {}
                self.reset_election_timer(now)
                return []
            if now >= self._next_heartbeat:
                self._next_heartbeat = now + self.heartbeat_interval
                return self._broadcast_append_entries()
            return []
        if now >= self._election_deadline:
            if not self._is_voter():
                # A server removed from the configuration (or not yet
                # added) never campaigns: it cannot disrupt the cluster.
                self.reset_election_timer(now)
                return []
            if self._campaign_now:
                # TimeoutNow: campaign for real, immediately — PreVote
                # would only add a round the old leader already endorsed.
                self._campaign_now = False
                return self._start_election(now)
            if self.prevote_enabled:
                return self._start_prevote(now)
            return self._start_election(now)
        return []

    # -------------------------------------------------------------- elections
    def _start_prevote(self, now: int) -> list[Message]:
        """PreVote round: ask "would you vote for me?" *without*
        incrementing our term, so a disrupted server's repeated attempts
        cannot inflate terms cluster-wide (dissertation §9.6)."""
        self._in_prevote = True
        self.stats["prevote_rounds"] += 1
        self._prevote_votes = {self.id} if self._is_voter() else set()
        self.reset_election_timer(now)
        if is_quorum(self.config, self._prevote_votes):
            return self._prevote_won(now)
        would_be_term = self.current_term + 1
        return [
            Message(
                kind="prevote",
                src=self.id,
                dst=peer,
                term=would_be_term,
                last_log_index=self.last_log_index,
                last_log_term=self.last_log_term,
            )
            for peer in voter_union(self.config)
            if peer != self.id
        ]

    def _prevote_won(self, now: int) -> list[Message]:
        self._in_prevote = False
        self.stats["prevote_wins"] += 1
        return self._start_election(now)

    def _on_prevote(self, msg: Message, now: int) -> list[Message]:
        # Grant only if the candidate could actually win a real election:
        # its log is at least as up-to-date as ours, its would-be term is
        # newer than ours, and we have not heard from a live leader within
        # the minimum election timeout (the anti-disruption condition).
        granted = False
        min_timeout = self.election_timeout_range[0]
        leader_alive = (now - self._last_leader_contact) < min_timeout
        if (
            msg.term > self.current_term
            and self.role is not Role.LEADER
            and not leader_alive
            and self._log_is_up_to_date(msg.last_log_term, msg.last_log_index)
        ):
            granted = True
        return [
            Message(
                kind="prevote_reply",
                src=self.id,
                dst=msg.src,
                term=self.current_term,
                vote_granted=granted,
            )
        ]

    def _on_prevote_reply(self, msg: Message, now: int) -> list[Message]:
        if msg.term > self.current_term:
            # A replier already lives in a newer term: learn it and stop.
            self._step_down(msg.term, now)
            return []
        if not self._in_prevote:
            return []
        if msg.vote_granted:
            self._prevote_votes.add(msg.src)
            if is_quorum(self.config, self._prevote_votes):
                return self._prevote_won(now)
        return []

    def _start_election(self, now: int) -> list[Message]:
        self.role = Role.CANDIDATE
        self.stats["elections_started"] += 1
        self.current_term += 1
        self.voted_for = self.id
        self.votes_received = {self.id}
        self.known_leader = None
        self.reset_election_timer(now)
        if is_quorum(self.config, self.votes_received):  # single-voter config
            return self._become_leader(now)
        return [
            Message(
                kind="request_vote",
                src=self.id,
                dst=peer,
                term=self.current_term,
                last_log_index=self.last_log_index,
                last_log_term=self.last_log_term,
            )
            for peer in voter_union(self.config)
            if peer != self.id
        ]

    def _become_leader(self, now: int) -> list[Message]:
        self.role = Role.LEADER
        self.known_leader = self.id
        members = member_union(self.config)
        self.next_index = {p: self.last_log_index + 1 for p in members if p != self.id}
        self.match_index = {p: -1 for p in members if p != self.id}
        self._last_ack = {p: now for p in members}
        self._snapshot_send_offset = {}
        self._pending_reads = {}
        self._next_heartbeat = now + self.heartbeat_interval
        # No-op entry in the new term: lets the leader commit entries from
        # previous terms indirectly (Raft §5.4.2) and proves leadership.
        self.log.append(LogEntry(term=self.current_term, command=noop_command()))
        self._current_term_entry_index = self.last_log_index
        self._refresh_config()
        # A single-voter leader commits its no-op immediately, which
        # opens the current-term read gate below at once.
        self._advance_commit_index()
        return self._broadcast_append_entries()

    def _current_term_committed(self) -> bool:
        """Has this leader committed an entry from its current term?

        Until it has, neither ReadIndex nor lease reads may be served
        (dissertation §6.4): the leader's commit index could still be
        behind a committed entry it has not yet learned about.
        """
        return (
            self._current_term_entry_index >= 0
            and self.commit_index >= self._current_term_entry_index
        )

    # -------------------------------------------------------------- receiving
    def receive(self, msg: Message, now: int) -> list[Message]:
        if not self.alive:
            return []
        handler = {
            "request_vote": self._on_request_vote,
            "request_vote_reply": self._on_request_vote_reply,
            "append_entries": self._on_append_entries,
            "append_entries_reply": self._on_append_entries_reply,
            "prevote": self._on_prevote,
            "prevote_reply": self._on_prevote_reply,
            "install_snapshot": self._on_install_snapshot,
            "install_snapshot_reply": self._on_install_snapshot_reply,
            "timeout_now": self._on_timeout_now,
        }[msg.kind]
        return handler(msg, now)

    def _log_is_up_to_date(self, last_log_term: int, last_log_index: int) -> bool:
        """Election restriction (Raft §5.4.1)."""
        if last_log_term != self.last_log_term:
            return last_log_term > self.last_log_term
        return last_log_index >= self.last_log_index

    def _on_request_vote(self, msg: Message, now: int) -> list[Message]:
        granted = False
        if not self._is_voter():
            # Learners and removed servers never vote.  Candidates only
            # solicit the voter union of their own configuration, so
            # this guard fires only for stale candidates working from
            # an outdated configuration — exactly the ones whose
            # elections must not be helped.  (A newer term is still
            # learned, as in the voter path below.)
            if msg.term > self.current_term:
                self._step_down(msg.term, now)
            return [
                Message(
                    kind="request_vote_reply",
                    src=self.id,
                    dst=msg.src,
                    term=self.current_term,
                    vote_granted=False,
                )
            ]
        if msg.term >= self.current_term:
            if msg.term > self.current_term:
                self._step_down(msg.term, now)
            can_vote = self.voted_for is None or self.voted_for == msg.src
            if can_vote and self._log_is_up_to_date(msg.last_log_term, msg.last_log_index):
                granted = True
                self.voted_for = msg.src
                self.reset_election_timer(now)
        return [
            Message(
                kind="request_vote_reply",
                src=self.id,
                dst=msg.src,
                term=self.current_term,
                vote_granted=granted,
            )
        ]

    def _on_request_vote_reply(self, msg: Message, now: int) -> list[Message]:
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
            return []
        if self.role is not Role.CANDIDATE or msg.term != self.current_term:
            return []
        if msg.vote_granted:
            self.votes_received.add(msg.src)
            if is_quorum(self.config, self.votes_received):
                return self._become_leader(now)
        return []

    # ----------------------------------------------------------- append entries
    def _on_append_entries(self, msg: Message, now: int) -> list[Message]:
        def reply(success: bool, **kw: Any) -> list[Message]:
            return [
                Message(
                    kind="append_entries_reply",
                    src=self.id,
                    dst=msg.src,
                    term=self.current_term,
                    success=success,
                    read_id=msg.read_id,
                    **kw,
                )
            ]

        if (
            self._transfer_target is not None
            and msg.src == self._transfer_target
            and msg.term > self._transfer_term
        ):
            # The transferee won its election and is leading: the
            # transfer we initiated is complete.
            self.stats["transfers_completed"] += 1
            self._transfer_target = None
            self._transfer_term = -1
            self._transfer_deadline = -1

        if msg.term < self.current_term:
            return reply(False)

        # A legitimate leader for this term exists: step down and follow it.
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
        else:
            self.role = Role.FOLLOWER
            self.votes_received = set()
            self._in_prevote = False
        self.known_leader = msg.src
        self._last_leader_contact = now
        if not self._campaign_now:
            # A server ordered to campaign (TimeoutNow) must not let the
            # old leader's heartbeats postpone its election.
            self.reset_election_timer(now)

        entries = msg.entries
        prev_index = msg.prev_log_index
        prev_term = msg.prev_log_term

        # Entries at or below our snapshot boundary are already durable:
        # drop that prefix of the batch and re-anchor the check there.
        if prev_index < self.last_included_index:
            skip = self.last_included_index - prev_index
            if skip >= len(entries):
                # The whole batch is compacted history.  Still honour a
                # newer leader_commit so our state machine can advance.
                if msg.leader_commit > self.commit_index:
                    self.commit_index = min(msg.leader_commit, self.last_log_index)
                    self._apply_committed()
                return reply(True, match_index=prev_index + len(entries))
            entries = entries[skip:]
            prev_index = self.last_included_index
            prev_term = self.last_included_term

        # Log-matching check on the entry preceding the new ones (§5.3).
        if prev_index >= 0:
            if prev_index > self.last_log_index:
                return reply(False, conflict_index=self.last_log_index + 1,
                             conflict_term=-1)
            actual_term = self._term_at(prev_index)
            if actual_term != prev_term:
                conflict_index = prev_index
                while (
                    conflict_index - 1 > self.last_included_index
                    and self._term_at(conflict_index - 1) == actual_term
                ):
                    conflict_index -= 1
                return reply(False, conflict_index=conflict_index,
                             conflict_term=actual_term if actual_term is not None else -1)

        # Committed-entry protection, checked for the WHOLE batch before
        # any mutation: an entry at or below commit_index whose term
        # differs from ours is a committed entry a (buggy or crafted)
        # leader is trying to overwrite.  Reject the batch untouched —
        # the old code checked this with an assert inside the merge
        # loop, which vanishes under `python -O` and, even when live,
        # fired only after earlier entries in the batch had already
        # mutated the log.
        for offset, entry in enumerate(entries):
            index = prev_index + 1 + offset
            if index <= self.last_included_index or index > self.commit_index:
                continue
            existing = self.entry_at(index)
            if existing is not None and existing.term != entry.term:
                return reply(False, conflict_index=index,
                             conflict_term=existing.term)

        # Merge entries: overwrite any conflicting suffix, never committed
        # (the pre-scan above guarantees no committed entry conflicts).
        for offset, entry in enumerate(entries):
            index = prev_index + 1 + offset
            if index <= self.last_included_index:
                continue
            pos = index - self.last_included_index - 1
            if pos < len(self.log):
                if self.log[pos].term != entry.term:
                    del self.log[pos:]
                    self.log.append(entry)
            else:
                self.log.append(entry)
        self._refresh_config()

        if msg.leader_commit > self.commit_index:
            self.commit_index = min(msg.leader_commit, self.last_log_index)
            self._apply_committed()

        match = prev_index + len(entries)
        return reply(True, match_index=match)

    def _on_append_entries_reply(self, msg: Message, now: int) -> list[Message]:
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
            return []
        if self.role is not Role.LEADER or msg.term != self.current_term:
            return []
        # Only a *successful* reply from a voter in our term proves the
        # follower accepted this leader's log (CheckQuorum / lease):
        # a failure or conflict reply means the follower is behind or
        # diverging, so counting it could validate a lease — and serve
        # a lease read — while the follower's committed entries have
        # not reached this leader's state machine.
        if msg.success:
            self._last_ack[msg.src] = now
            if msg.match_index > self.match_index.get(msg.src, -1):
                self.match_index[msg.src] = msg.match_index
                self.next_index[msg.src] = msg.match_index + 1
            # Advance the commit index *before* confirming reads: this
            # very reply may be the one that commits the leader's first
            # current-term entry, opening the §6.4 read gate.
            advanced = self._advance_commit_index()
            # ReadIndex: this reply may be a confirmation heartbeat ack.
            if msg.read_id >= 0:
                pending = self._pending_reads.get(msg.read_id)
                if pending is not None and pending.term == self.current_term:
                    pending.acks.add(msg.src)
                    # Confirm the round leader and every read batched onto
                    # its round (they share the acks set, so one quorum
                    # settles them all in the same instant).
                    for other in self._pending_reads.values():
                        if other is pending or other.round_id == msg.read_id:
                            if (
                                not other.confirmed
                                and other.term == self.current_term
                                and self._current_term_committed()
                                and is_quorum(self.config, other.acks)
                            ):
                                other.confirmed = True
                                self.stats["reads_confirmed"] += 1
            if advanced:
                return self._broadcast_append_entries()
            return []
        # Fast backtracking using the follower's conflict hint (§5.3).
        next_idx = self.next_index.get(msg.src, self.last_log_index + 1)
        if msg.conflict_term >= 0:
            leader_indexes = [
                i
                for i in range(self.last_included_index + 1, self.last_log_index + 1)
                if self._term_at(i) == msg.conflict_term
            ]
            if leader_indexes:
                next_idx = leader_indexes[-1] + 1
            elif self.last_included_term == msg.conflict_term:
                next_idx = self.last_included_index + 1
            else:
                next_idx = msg.conflict_index
        elif msg.conflict_index >= 0:
            next_idx = msg.conflict_index
        else:
            next_idx -= 1
        self.next_index[msg.src] = max(0, min(next_idx, self.last_log_index + 1))
        return [self._append_entries_for(msg.src)]

    # --------------------------------------------------------------- snapshots
    def _maybe_snapshot(self) -> None:
        """Compact the log into a snapshot once enough applied entries
        have accumulated past the previous snapshot (§7.1)."""
        if self.snapshot_threshold is None:
            return
        if self.last_applied - self.last_included_index >= self.snapshot_threshold:
            self._create_snapshot(self.last_applied)

    def _create_snapshot(self, upto_index: int) -> None:
        if upto_index <= self.last_included_index:
            return
        term = self._term_at(upto_index)
        assert term is not None
        history = {}
        for index in range(upto_index + 1):
            entry = self.entry_at(index)
            assert entry is not None
            history[index] = entry
        snapshot = Snapshot(
            state=copy.deepcopy(self.kv),
            last_included_index=upto_index,
            last_included_term=term,
            config=self._config_at(upto_index),
            history=history,
            session_table=copy.deepcopy(self.session_table),
            session_results=copy.deepcopy(self.session_results),
        )
        self.snapshot = snapshot
        self._snapshot_payload = snapshot.to_bytes()
        self._snapshot_config = snapshot.config
        self._snapshot_config_index = upto_index
        # Any InstallSnapshot transfer in flight is now stale: receivers
        # are assembling the *old* snapshot's bytes.  Forgetting the
        # send offsets restarts those transfers at offset 0 with the new
        # snapshot, which receivers correctly treat as a fresh transfer.
        self._snapshot_send_offset = {}
        del self.log[: upto_index - self.last_included_index]
        self.last_included_index = upto_index
        self.last_included_term = term
        self.stats["snapshots_created"] += 1
        self._refresh_config()

    def take_snapshot_now(self) -> Optional[Snapshot]:
        """Force a snapshot of everything applied so far (used by tests
        and by operators; the automatic path is :meth:`_maybe_snapshot`)."""
        if self.last_applied <= self.last_included_index:
            return self.snapshot
        self._create_snapshot(self.last_applied)
        return self.snapshot

    def _snapshot_chunk_for(self, peer: int) -> Message:
        """Build the next InstallSnapshot chunk for a lagging follower."""
        if not self._snapshot_payload and self.snapshot is not None:
            self._snapshot_payload = self.snapshot.to_bytes()
        offset = self._snapshot_send_offset.get(peer, 0)
        if offset >= len(self._snapshot_payload):
            offset = 0
        chunk = self._snapshot_payload[offset : offset + self.snapshot_chunk_bytes]
        done = offset + len(chunk) >= len(self._snapshot_payload)
        self.stats["snapshot_chunks_sent"] += 1
        return Message(
            kind="install_snapshot",
            src=self.id,
            dst=peer,
            term=self.current_term,
            snapshot_index=self.last_included_index,
            snapshot_term=self.last_included_term,
            snapshot_offset=offset,
            snapshot_data=chunk,
            snapshot_done=done,
        )

    def _on_install_snapshot(self, msg: Message, now: int) -> list[Message]:
        def reply(success: bool, **kw: Any) -> list[Message]:
            # Report the snapshot this node is *assembling* (or, when
            # idle, the one it has installed) so the leader can tell a
            # resync within the current transfer from a stale transfer
            # of an older snapshot.
            assembling = (
                self._snapshot_receiver.snapshot_index
                if self._snapshot_receiver.active
                else self.last_included_index
            )
            return [
                Message(
                    kind="install_snapshot_reply",
                    src=self.id,
                    dst=msg.src,
                    term=self.current_term,
                    success=success,
                    snapshot_index=assembling,
                    snapshot_offset=self._snapshot_receiver.received,
                    **kw,
                )
            ]

        if msg.term < self.current_term:
            return reply(False)
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
        else:
            self.role = Role.FOLLOWER
            self.votes_received = set()
            self._in_prevote = False
        self.known_leader = msg.src
        self._last_leader_contact = now
        self.reset_election_timer(now)

        if msg.snapshot_index <= self.last_included_index:
            # We already cover this snapshot; tell the leader to move on.
            return reply(True, match_index=self.last_included_index)

        accepted, snapshot = self._snapshot_receiver.offer(
            snapshot_index=msg.snapshot_index,
            snapshot_term=msg.snapshot_term,
            offset=msg.snapshot_offset,
            data=msg.snapshot_data,
            done=msg.snapshot_done,
        )
        if not accepted:
            return reply(False)
        if snapshot is None:
            return reply(True, match_index=-1)  # chunk buffered; send more
        self._install_snapshot(snapshot)
        return reply(True, match_index=self.last_included_index)

    def _install_snapshot(self, snapshot: Snapshot) -> None:
        """Replace local state with ``snapshot`` (Raft §7.5).

        If our log contains an entry at the snapshot's last index with the
        same term, the suffix after it is retained; otherwise the whole
        log is discarded — the snapshot subsumes it either way.
        """
        index = snapshot.last_included_index
        retain_from = index + 1
        if self._term_at(index) == snapshot.last_included_term and index <= self.last_log_index:
            suffix = [
                self.entry_at(i)
                for i in range(retain_from, self.last_log_index + 1)
            ]
            assert all(e is not None for e in suffix)
            self.log = list(suffix)  # type: ignore[arg-type]
        else:
            self.log = []
        self.snapshot = snapshot
        self._snapshot_payload = snapshot.to_bytes()
        self._snapshot_config = snapshot.config
        self._snapshot_config_index = index
        self.last_included_index = index
        self.last_included_term = snapshot.last_included_term
        self.kv = snapshot.state_copy()
        self.session_table = copy.deepcopy(snapshot.session_table)
        self.session_results = copy.deepcopy(snapshot.session_results)
        for i in range(index + 1):
            entry = snapshot.entry_at(i)
            if entry is not None:
                self.applied_history[i] = copy.deepcopy(entry.command)
        if self.commit_index < index:
            self.commit_index = index
        if self.last_applied < index:
            self.last_applied = index
        self.stats["snapshot_installs"] += 1
        self._refresh_config()

    def _on_install_snapshot_reply(self, msg: Message, now: int) -> list[Message]:
        if msg.term > self.current_term:
            self._step_down(msg.term, now)
            return []
        if self.role is not Role.LEADER or msg.term != self.current_term:
            return []
        self._last_ack[msg.src] = now
        if msg.success and msg.match_index >= self.last_included_index and (
            msg.match_index >= 0 and msg.snapshot_offset == 0
        ):
            # Follower now covers our snapshot: resume AppendEntries.
            self.match_index[msg.src] = max(
                self.match_index.get(msg.src, -1), self.last_included_index
            )
            self.next_index[msg.src] = self.last_included_index + 1
            self._snapshot_send_offset[msg.src] = 0
            if self._advance_commit_index():
                return self._broadcast_append_entries()
            return [self._append_entries_for(msg.src)]
        if msg.success:
            # Partial progress: send the next chunk from where the
            # follower says it is.
            self._snapshot_send_offset[msg.src] = msg.snapshot_offset
            return [self._snapshot_chunk_for(msg.src)]
        # Rejected.  Two cases, distinguished by the snapshot index the
        # follower reports it is assembling:
        # - Same snapshot as ours: it hit a gap (a stale duplicate chunk
        #   truncated its buffer).  Resync to the follower's true byte
        #   count and continue from there.
        # - An older snapshot: its byte count is meaningless for our
        #   payload.  Restart at offset 0, which receivers treat as a
        #   fresh transfer for the current snapshot.
        if msg.snapshot_index == self.last_included_index:
            self._snapshot_send_offset[msg.src] = msg.snapshot_offset
        else:
            self._snapshot_send_offset[msg.src] = 0
        return [self._snapshot_chunk_for(msg.src)]

    # ---------------------------------------------------------------- leader
    def transfer_leadership(self, target: int, now: int) -> list[Message]:
        """Hand leadership to ``target`` (dissertation §3.10, TimeoutNow).

        Only a *caught-up voter* may take over: the target must already
        hold every log entry (``match_index`` at our last index), so the
        transfer never has to wait for replication and the new leader's
        log is complete the moment it is elected.  While the transfer is
        pending this leader refuses new client commands (callers see the
        usual None and retry against the new leader); if the target has
        not taken over within one maximum election timeout the transfer
        aborts and normal leadership resumes.  Returns the TimeoutNow
        message to deliver, or [] when the transfer cannot start.
        """
        if not self.alive or self.role is not Role.LEADER:
            return []
        if target == self.id or target not in voter_union(self.config):
            return []
        if self._transfer_target is not None:
            return []
        if self.match_index.get(target, -1) < self.last_log_index:
            return []
        self._transfer_target = target
        self._transfer_term = self.current_term
        self._transfer_deadline = now + self.election_timeout_range[1]
        self.stats["transfers_sent"] += 1
        return [
            Message(
                kind="timeout_now",
                src=self.id,
                dst=target,
                term=self.current_term,
                last_log_index=self.last_log_index,
                last_log_term=self.last_log_term,
            )
        ]

    def _on_timeout_now(self, msg: Message, now: int) -> list[Message]:
        """TimeoutNow received: campaign immediately, if we may take over.

        Ignored when stale, when we already lead, when we cannot vote, or
        when our log does not yet cover the leader's last entry as of the
        order — a lagging server must never be handed leadership.
        """
        if msg.term < self.current_term:
            return []
        if self.role is Role.LEADER or not self._is_voter():
            return []
        if (self.last_log_term, self.last_log_index) < (
            msg.last_log_term,
            msg.last_log_index,
        ):
            return []
        self._campaign_now = True
        self._in_prevote = False
        self._election_deadline = now
        return []

    def client_command(self, command: Command, now: int) -> Optional[int]:
        """Append a client command. Returns its log index, or None if not leader."""
        if not self.alive or self.role is not Role.LEADER:
            return None
        if self._transfer_target is not None:
            return None  # leadership is being handed over; retry there
        self.log.append(LogEntry(term=self.current_term, command=copy.deepcopy(command)))
        index = self.last_log_index
        self._refresh_config()
        self._advance_commit_index()  # single-node / already-majority case
        return index

    def client_session_command(
        self, client_id: str, seq: int, inner: Command, now: int
    ) -> Optional[int]:
        """Append ``inner`` under the ``(client_id, seq)`` session envelope.

        The client retries the same pair until :meth:`session_result`
        reports the recorded result; retries are safe because the state
        machine executes each pair at most once (see
        :meth:`_execute_session`).  Returns the log index of *this*
        attempt's entry, or None if not leader.
        """
        return self.client_command(session_command(client_id, seq, inner), now)

    def session_result(self, client_id: str, seq: int) -> tuple[bool, Any]:
        """``(True, recorded result)`` once this node has applied the
        entry for ``(client_id, seq)``; ``(False, None)`` before that.
        Every replica records the same result for the same pair."""
        key = (str(client_id), int(seq))
        if key in self.session_results:
            return True, copy.deepcopy(self.session_results[key])
        return False, None

    def _append_entries_for(self, peer: int, read_id: int = -1) -> Message:
        next_idx = self.next_index.get(peer, self.last_log_index + 1)
        if next_idx <= self.last_included_index:
            # The entries this follower needs have been compacted away:
            # bring it up to date with a snapshot instead (§7.5).  A
            # pending read confirmation rides along on the next regular
            # heartbeat once the follower is caught up.
            return self._snapshot_chunk_for(peer)
        prev_index = next_idx - 1
        prev_term = self._term_at(prev_index)
        assert prev_term is not None
        start = next_idx - self.last_included_index - 1
        return Message(
            kind="append_entries",
            src=self.id,
            dst=peer,
            term=self.current_term,
            prev_log_index=prev_index,
            prev_log_term=prev_term,
            entries=tuple(self.log[start:]),
            leader_commit=self.commit_index,
            read_id=read_id,
        )

    def _broadcast_append_entries(self, read_id: int = -1) -> list[Message]:
        # Replication goes to every member — voters and learners alike.
        # Only voters' replies count toward commit and CheckQuorum, which
        # the quorum arithmetic enforces; learners' replies simply keep
        # their match_index honest for catch-up and promotion decisions.
        return [
            self._append_entries_for(peer, read_id=read_id)
            for peer in member_union(self.config)
            if peer != self.id
        ]

    def broadcast(self) -> list[Message]:
        """Force an immediate AppendEntries round (used after client writes)."""
        if self.role is Role.LEADER and self.alive:
            return self._broadcast_append_entries()
        return []

    def _advance_commit_index(self) -> bool:
        """Commit the highest current-term index replicated on a quorum
        of the *current* configuration (joint quorums while reconfiguring)."""
        advanced = False
        counts = dict(self.match_index)
        counts[self.id] = self.last_log_index
        for index in range(self.last_log_index, self.commit_index, -1):
            entry = self.entry_at(index)
            if entry is None or entry.term != self.current_term:
                continue  # only commit current-term entries directly (§5.4.2)
            if quorum_count_ok(self.config, counts, index):
                self.commit_index = index
                advanced = True
                break
        if advanced:
            self._apply_committed()
        return advanced

    # ------------------------------------------------------------ quorum / lease
    def _quorum_ack_time(self, now: int) -> int:
        """The most recent tick by which a quorum of voters had all
        acknowledged this leader.  For a joint configuration this is the
        older of the two sides' quorum times (both must be fresh)."""

        def side_time(voters: frozenset[int]) -> int:
            times = sorted(
                (now if v == self.id else self._last_ack.get(v, _NO_LEADER_CONTACT))
                for v in voters
            )
            # The (majority)-th largest time: at that tick, a majority had
            # acked at least that recently.
            majority = len(voters) // 2 + 1
            return times[-majority]

        if isinstance(self.config, JointConfig):
            return min(side_time(self.config.old), side_time(self.config.new))
        return side_time(self.config.voters)  # type: ignore[union-attr]

    def _quorum_lost(self, now: int) -> bool:
        return now - self._quorum_ack_time(now) > self.election_timeout_range[0]

    def lease_valid(self, now: int) -> bool:
        """Is this leader's read lease still valid?

        The lease is conservatively shorter than the minimum election
        timeout: if a quorum acknowledged us within that window, no other
        server can have timed out, campaigned, and won in the meantime
        (assuming bounded clock drift — the standard lease caveat).
        """
        if self.role is not Role.LEADER or not self.alive:
            return False
        return now - self._quorum_ack_time(now) < self.election_timeout_range[0]

    # ------------------------------------------------------------------- reads
    def begin_read(self, now: int) -> Optional[int]:
        """Start a ReadIndex read.  Returns a read id, or None if not leader.

        The read index is the leader's current commit index; the read may
        be served once a heartbeat round confirms (to a quorum) that this
        node is still leader in the same term, and the state machine has
        applied up to the read index.
        """
        if not self.alive or self.role is not Role.LEADER:
            return None
        self._next_read_id += 1
        read_id = self._next_read_id
        if is_quorum(self.config, {self.id}):  # single-voter cluster
            self._pending_reads[read_id] = _PendingRead(
                read_index=self.commit_index,
                term=self.current_term,
                acks={self.id},
                # §6.4 gate: even a lone leader must have committed a
                # current-term entry before serving (its no-op commits
                # inside _become_leader, so this is normally True).
                confirmed=self._current_term_committed(),
            )
            return read_id
        # Batching: if a confirmation round is already in flight in
        # this term, ride on it instead of broadcasting a second
        # heartbeat round.  The round proves leadership in this term
        # *after* every batched read began, which is all ReadIndex
        # requires; each read still serves at its own read index.
        for other_id, other in self._pending_reads.items():
            if (
                not other.confirmed
                and other.term == self.current_term
                and other.round_id in (-1, other_id)
            ):
                self._pending_reads[read_id] = _PendingRead(
                    read_index=self.commit_index,
                    term=self.current_term,
                    acks=other.acks,  # shared with the round leader
                    round_id=other_id,
                )
                self.stats["reads_batched"] += 1
                return read_id
        self._pending_reads[read_id] = _PendingRead(
            read_index=self.commit_index,
            term=self.current_term,
            acks={self.id},
        )
        return read_id

    def read_heartbeat(self, read_id: int) -> list[Message]:
        """The confirmation heartbeat round for a pending ReadIndex read.

        A batched read has no round of its own: the round leader's
        heartbeat (already broadcast, or broadcast by its own
        ``read_heartbeat`` call) carries it, so this returns [].
        """
        if self.role is not Role.LEADER or read_id not in self._pending_reads:
            return []
        pending = self._pending_reads[read_id]
        if pending.round_id not in (-1, read_id):
            return []
        return self._broadcast_append_entries(read_id=read_id)

    def read_status(self, read_id: int) -> str:
        """'confirmed' | 'pending' | 'lost' (leadership given up)."""
        pending = self._pending_reads.get(read_id)
        if pending is None:
            return "lost"
        return "confirmed" if pending.confirmed else "pending"

    def read_index_of(self, read_id: int) -> int:
        pending = self._pending_reads.get(read_id)
        return pending.read_index if pending is not None else -1

    def read_value(self, read_id: int, key: str) -> tuple[bool, Any]:
        """Serve a ReadIndex read once confirmed and applied.

        Returns ``(False, None)`` while the read is not yet safe to serve
        — callers must treat that as "retry / redirect", never as a value.
        """
        pending = self._pending_reads.get(read_id)
        if pending is None or not pending.confirmed:
            return False, None
        if self.role is not Role.LEADER or pending.term != self.current_term:
            return False, None
        if self.last_applied < pending.read_index:
            return False, None
        return True, copy.deepcopy(self.kv.get(key))

    def lease_read(self, key: str, now: int) -> tuple[bool, Any]:
        """Serve a read under the leader lease, if the lease is valid and
        the state machine is caught up with the commit index."""
        if not self._current_term_committed():
            return False, None  # §6.4 gate: no current-term commit yet
        if not self.lease_valid(now):
            return False, None
        if self.last_applied < self.commit_index:
            return False, None
        return True, copy.deepcopy(self.kv.get(key))

    # ------------------------------------------------------------ state machine
    def _execute(self, cmd: Command) -> Any:
        """Execute one state-machine command and return its result.

        ``set`` returns the value written, ``delete`` whether the key
        existed, ``append`` the new list length (None when the key holds
        a non-list).  ``session`` commands route through the exactly-once
        session table; ``noop``/config commands have no key-value effect
        and return None (config takes effect via ``_refresh_config``).
        """
        op = cmd.get("op")
        if op == "session":
            return self._execute_session(cmd)
        if op == "set":
            self.kv[cmd["key"]] = copy.deepcopy(cmd["value"])
            return copy.deepcopy(cmd["value"])
        if op == "delete":
            existed = cmd["key"] in self.kv
            self.kv.pop(cmd["key"], None)
            return existed
        if op == "append":
            current = self.kv.get(cmd["key"])
            if current is None:
                self.kv[cmd["key"]] = [copy.deepcopy(cmd["value"])]
                return 1
            if not isinstance(current, list):
                return None
            current.append(copy.deepcopy(cmd["value"]))
            return len(current)
        return None

    def _execute_session(self, cmd: Command) -> Any:
        """Execute a session-wrapped command at most once (dissertation §8).

        A ``(client, seq)`` pair that has executed before — on this
        replica, which by State Machine Safety means on every replica —
        returns its recorded result without touching the state machine.
        This is what makes client retries safe: a retry is a *new log
        entry* carrying the same pair, and dedup happens here, at apply
        time, identically everywhere.
        """
        client = str(cmd["client"])
        seq = int(cmd["seq"])
        key = (client, seq)
        if key in self.session_results:
            return self.session_results[key]
        result = self._execute(cmd["cmd"])
        self.session_results[key] = copy.deepcopy(result)
        latest = self.session_table.get(client)
        if latest is None or seq > latest["seq"]:
            self.session_table[client] = {
                "seq": seq,
                "result": copy.deepcopy(result),
            }
        return result

    def _apply_committed(self) -> None:
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            entry = self.entry_at(self.last_applied)
            assert entry is not None, f"no entry at applied index {self.last_applied}"
            cmd = entry.command
            self._execute(cmd)
            previous = self.applied_history.get(self.last_applied)
            assert previous is None or previous == cmd, (
                f"state machine safety violated at index {self.last_applied}"
            )
            self.applied_history[self.last_applied] = copy.deepcopy(cmd)
        self._maybe_snapshot()
        self._check_removed_leader()

    def _check_removed_leader(self) -> None:
        """A leader that has been removed by a *committed* plain config
        steps down (dissertation §4.2.2); a removed follower simply never
        campaigns again (enforced in :meth:`tick`)."""
        if self.role is not Role.LEADER:
            return
        if isinstance(self.config, JointConfig):
            return  # still a member of the old side until the change finalizes
        if self._latest_config_index <= self.commit_index and not self._is_voter():
            self.role = Role.FOLLOWER
            self.known_leader = None
            self._pending_reads = {}
