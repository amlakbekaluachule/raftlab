"""Deliberately broken Raft variants ("mutants") used to prove the
invariant checker has teeth.

A safety check that never fails is worthless: it might be vacuous.  So
the test-suite runs *mutation testing* on the protocol itself — each
mutant below removes one load-bearing safety rule from
:class:`~raftlab.raft.RaftNode`, and the scenario builders in this
module drive the mutant cluster into the exact situation the removed
rule exists to prevent.  A healthy checker must raise
:class:`~raftlab.invariants.InvariantViolation` for every mutant, and
must *not* raise it for the unmutated control run of the same scenario.

Mutants are for testing only; nothing in the simulator imports them by
default.
"""

from __future__ import annotations

from .raft import RaftNode, Role
from .raft_types import set_command
from .simulator import Simulator


class NoElectionRestrictionNode(RaftNode):
    """Mutant: voters grant votes to *any* candidate, however stale its
    log is (removes the election restriction, Raft §5.4.1).

    Consequence: a server missing committed entries can be elected, and
    its incomplete log becomes the cluster's future — Leader Completeness
    is violated the moment it takes office.
    """

    def _log_is_up_to_date(self, last_log_term: int, last_log_index: int) -> bool:
        return True


class PrematureCommitNode(RaftNode):
    """Mutant: the leader commits an entry once it sits on any two
    servers (itself + one follower), regardless of the configuration's
    quorum (breaks the commit rule, Raft §5.3/§5.4).

    Consequence: an entry "committed" by a partitioned minority leader
    can later be overwritten by the majority side, and two state machines
    apply different commands at the same index — State Machine Safety is
    violated.
    """

    def _advance_commit_index(self) -> bool:
        advanced = False
        for index in range(self.last_log_index, self.commit_index, -1):
            entry = self.entry_at(index)
            if entry is None or entry.term != self.current_term:
                continue
            replicas = 1 + sum(1 for m in self.match_index.values() if m >= index)
            if replicas >= 2:  # BUG: two copies are not a quorum.
                self.commit_index = index
                advanced = True
                break
        if advanced:
            self._apply_committed()
        return advanced


class ForgetfulVoterNode(RaftNode):
    """Mutant: a server may vote for several candidates in the same term
    (breaks the one-vote-per-term rule, Raft §5.2).

    Consequence: two candidates can each assemble a "majority" in the
    same term and both become leader — Election Safety is violated.
    """

    def _on_request_vote(self, msg, now):  # type: ignore[override]
        # Vote for everyone: pretend we never voted this term.
        self.voted_for = None
        return super()._on_request_vote(msg, now)


# --------------------------------------------------------------------------
# Scenario builders.  Each returns a Simulator that has been driven into
# the danger zone; callers run the same builder with RaftNode (control)
# and with a mutant class, then compare invariant verdicts.
# --------------------------------------------------------------------------


def stale_candidate_scenario(node_class: type[RaftNode], seed: int = 7) -> Simulator:
    """A committed entry exists on {L, F1, F2}; two stale servers and one
    up-to-date server are left alone to elect a leader among themselves.

    Correct Raft: the up-to-date server wins (the stale ones cannot
    collect its vote).  Mutant (no election restriction): a stale server
    can win with that vote, taking office without the committed entry.
    """
    # CheckQuorum is disabled in the mutant scenarios: the rules under
    # test are the election restriction / commit rule / vote rule, and a
    # quorum-aware leader stepping down early would mask them.
    sim = Simulator(cluster_size=5, seed=seed, node_class=node_class,
                    check_quorum_enabled=False)
    leader = sim.wait_for_leader()
    assert leader is not None
    result = sim.client_write(set_command("base", 1))
    assert result and sim.wait_committed(result[1])
    others = [n for n in sim.nodes if n.id != leader.id]
    stale_pair = others[:2]
    keepers = others[2:]
    # The stale pair misses the next write entirely.
    for node in stale_pair:
        sim.crash(node.id)
    result = sim.client_write(set_command("critical", "committed"))
    assert result and sim.wait_committed(result[1])
    critical_index = result[1]
    # Now retire everyone who holds the committed entry except one
    # keeper, and revive the stale pair: {stale, stale, keeper} must
    # sort out leadership among themselves.  Crash the senders *first*
    # and only then flush the network: while the leader lives it keeps
    # broadcasting, and an AppendEntries landing after the pair restarts
    # would legitimately heal the staleness this scenario depends on.
    sim.crash(leader.id)
    sim.crash(keepers[1].id)
    sim.run(20)  # in-flight messages land on the still-dead pair and drop
    for node in stale_pair:
        sim.restart(node.id)
    # Deterministic outcome: the stale candidate campaigns first, its
    # partner second, and the keeper's own timer is parked far away, so
    # the *only* question is whether the keeper's vote goes to a stale
    # log.  (Timers are node-local; this scenario runs without skew.)
    candidate, partner = stale_pair
    keeper = keepers[0]
    candidate._election_deadline = sim.now + 1
    partner._election_deadline = sim.now + 2
    keeper._election_deadline = sim.now + 100_000
    # Wait until (in the mutant cluster) a stale server takes office.
    # The completeness check below runs before that leader can replicate
    # its incomplete log anywhere, so the violation surfaces as an
    # InvariantViolation rather than a downstream consistency assert.
    sim.run_until(
        lambda s: any(n.role is Role.LEADER for n in (candidate, partner)),
        max_ticks=400,
    )
    sim.check_invariants()  # raises for the mutant
    assert sim.is_committed(critical_index)
    return sim


def premature_commit_scenario(node_class: type[RaftNode], seed: int = 7) -> Simulator:
    """A leader is partitioned with exactly one follower; it writes an
    entry only that pair can see.  The majority side elects its own
    leader and commits a different entry at the same index.

    Correct Raft: the minority entry never commits, so being overwritten
    is harmless.  Mutant (commit on 2 copies): the minority entry *does*
    commit and get applied — and is then overwritten anyway, so two
    state machines have applied different commands at one index.
    """
    sim = Simulator(cluster_size=5, seed=seed, node_class=node_class,
                    check_quorum_enabled=False)
    leader = sim.wait_for_leader()
    assert leader is not None
    result = sim.client_write(set_command("base", 1))
    assert result and sim.wait_committed(result[1])
    partner = next(n for n in sim.nodes if n.id != leader.id)
    majority = [n.id for n in sim.nodes if n.id not in (leader.id, partner.id)]
    sim.partition([[leader.id, partner.id], majority])
    sim.run(60)
    ghost = sim.client_write(set_command("ghost", "minority"), node_id=leader.id)
    assert ghost is not None
    sim.run(60)
    # Majority side progresses independently at the very same indexes.
    result = sim.client_write(set_command("real", "majority"))
    assert result and sim.wait_committed(result[1])
    sim.run(40)
    # Both sides have now *applied* something at the ghost entry's index.
    # For the mutant those differ (it applied the ghost; the majority
    # applied its own entry) and the checker must say so — checked here,
    # before healing lets replication overwrite the evidence.
    sim.check_invariants()  # raises for the mutant
    sim.heal()
    sim.run(300)
    result = sim.client_write(set_command("after", "heal"))
    if result:
        sim.wait_committed(result[1])
    sim.run(60)
    sim.check_invariants()  # raises for the mutant
    return sim


def double_vote_scenario(node_class: type[RaftNode], seed: int = 3) -> None:
    """Drive two same-term campaigns at one shared voter, by hand.

    Timing two independent election timers to fire inside the same
    message-delay window would be seed luck, so this scenario works at
    the protocol level: candidates A and B both campaign for term 2 and
    both ask voter V.  Correct Raft: V backs at most one of them, so at
    most one reaches the 2-of-3 quorum.  Mutant (forgetful voter): V
    backs both, both become leader in term 1, and Election Safety falls.
    """
    import random

    from .invariants import History, check_all
    from .raft import Message

    rng = random.Random(seed)
    # PreVote would (correctly) keep these hand-driven campaigns from
    # being a fair test of the *vote* rule, so disable it here: the
    # mutant under test is the voter's memory, not the prevote gate.
    nodes = [
        node_class(i, [j for j in range(3) if j != i], rng, prevote_enabled=False)
        for i in range(3)
    ]
    voter, cand_a, cand_b = nodes
    replies = []
    for candidate in (cand_a, cand_b):
        requests = candidate._start_election(now=10)  # both campaign in term 1
        for request in requests:
            if request.dst == voter.id:
                replies.extend(voter.receive(request, now=11))
    for reply in replies:
        target = cand_a if reply.dst == cand_a.id else cand_b
        target.receive(reply, now=12)
    history = History()
    history.observe(nodes, set())
    check_all(nodes, history)  # raises for the mutant: two leaders, one term


MUTANT_SCENARIOS = [
    ("NoElectionRestrictionNode", NoElectionRestrictionNode, stale_candidate_scenario),
    ("PrematureCommitNode", PrematureCommitNode, premature_commit_scenario),
    ("ForgetfulVoterNode", ForgetfulVoterNode, double_vote_scenario),
]
