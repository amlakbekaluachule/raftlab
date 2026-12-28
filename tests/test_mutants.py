"""Mutation testing for the invariant checker.

Each mutant removes one load-bearing safety rule from Raft.  The
scenario built for it must make the *checker* raise InvariantViolation
when the cluster runs the mutant code — and must pass cleanly with the
stock protocol (the control), proving both that the scenario really
reaches the dangerous state and that the checker is not just always
failing.
"""

import pytest

from raftlab.invariants import InvariantViolation
from raftlab.mutants import (
    MUTANT_SCENARIOS,
    ForgetfulVoterNode,
    NoElectionRestrictionNode,
    PrematureCommitNode,
    double_vote_scenario,
    premature_commit_scenario,
    stale_candidate_scenario,
)
from raftlab.raft import RaftNode


@pytest.mark.parametrize("name,mutant,scenario", MUTANT_SCENARIOS,
                         ids=[m[0] for m in MUTANT_SCENARIOS])
def test_mutant_is_caught(name, mutant, scenario):
    with pytest.raises(InvariantViolation):
        scenario(mutant)


@pytest.mark.parametrize("name,mutant,scenario", MUTANT_SCENARIOS,
                         ids=[m[0] for m in MUTANT_SCENARIOS])
def test_control_passes_same_scenario(name, mutant, scenario):
    scenario(RaftNode)  # must not raise


def test_no_election_restriction_breaks_leader_completeness():
    with pytest.raises(InvariantViolation, match="leader completeness"):
        stale_candidate_scenario(NoElectionRestrictionNode)


def test_premature_commit_breaks_committed_entry_stability():
    with pytest.raises(InvariantViolation, match="committed entry|state machine"):
        premature_commit_scenario(PrematureCommitNode)


def test_forgetful_voter_breaks_election_safety():
    with pytest.raises(InvariantViolation, match="multiple leaders"):
        double_vote_scenario(ForgetfulVoterNode)
