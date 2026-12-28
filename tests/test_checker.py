"""The Jepsen-style linearizability checker (raftlab.checker).

Two layers of tests.  The unit layer pins the checker's semantics on
hand-built histories: real-time order, stale reads, failed/crashed
operations that may or may not have taken effect, and the append model.
The integration layer is the point of the exercise: the *same*
partition scenario is recorded against correct Raft and against the
PrematureCommit mutant, and the checker must clear the control and
convict the mutant — a checker that cannot catch a real safety bug is
decoration.
"""

from __future__ import annotations

from raftlab.checker import HistoryRecorder, Op, check_linearizable, format_report
from raftlab.invariants import InvariantViolation
from raftlab.mutants import PrematureCommitNode
from raftlab.raft import RaftNode
from raftlab.raft_types import set_command
from raftlab.simulator import Simulator


def op(id, kind, key, value, invoke, complete, ok=True):
    return Op(id=id, client="c", kind=kind, key=key, value=value,
              invoke=invoke, complete=complete, ok=ok)


# --------------------------------------------------------------------- unit
def test_sequential_history_is_linearizable():
    history = [
        op(0, "write", "k", 1, invoke=1, complete=2),
        op(1, "read", "k", 1, invoke=3, complete=4),
    ]
    result = check_linearizable(history)
    assert result.linearizable
    assert result.witness["k"] == [0, 1]


def test_stale_read_is_not_linearizable():
    history = [
        op(0, "write", "k", 1, invoke=1, complete=2),
        op(1, "read", "k", None, invoke=3, complete=4),  # read the past
    ]
    result = check_linearizable(history)
    assert not result.linearizable
    assert "k" in result.detail


def test_concurrent_writes_may_linearize_in_either_order():
    history = [
        op(0, "write", "k", 1, invoke=1, complete=10),
        op(1, "write", "k", 2, invoke=2, complete=3),
        op(2, "read", "k", 1, invoke=11, complete=12),
    ]
    assert check_linearizable(history).linearizable


def test_read_concurrent_with_write_may_see_the_new_value():
    history = [
        op(0, "write", "k", 1, invoke=5, complete=10),
        op(1, "read", "k", 1, invoke=6, complete=7),
    ]
    assert check_linearizable(history).linearizable


def test_failed_write_may_or_may_not_have_taken_effect():
    took_effect = [
        op(0, "write", "k", 1, invoke=1, complete=2, ok=False),
        op(1, "read", "k", 1, invoke=3, complete=4),
    ]
    assert check_linearizable(took_effect).linearizable
    did_not = [
        op(0, "write", "k", 1, invoke=1, complete=2, ok=False),
        op(1, "read", "k", None, invoke=3, complete=4),
    ]
    assert check_linearizable(did_not).linearizable


def test_crashed_write_may_have_taken_effect():
    history = [
        op(0, "write", "k", 1, invoke=1, complete=None, ok=False),
        op(1, "read", "k", 1, invoke=3, complete=4),
    ]
    assert check_linearizable(history).linearizable


def test_append_histories_check_the_whole_list():
    good = [
        op(0, "append", "xs", "a", invoke=1, complete=2),
        op(1, "append", "xs", "b", invoke=3, complete=4),
        op(2, "read", "xs", ["a", "b"], invoke=5, complete=6),
    ]
    assert check_linearizable(good).linearizable
    # "a" completed before the read began, so a read of ["b"] claims an
    # execution where a's append vanished: no legal order exists.
    vanished = [
        op(0, "append", "xs", "a", invoke=1, complete=2),
        op(1, "append", "xs", "b", invoke=3, complete=4),
        op(2, "read", "xs", ["b"], invoke=5, complete=6),
    ]
    assert not check_linearizable(vanished).linearizable


def test_violation_is_reported_per_key():
    history = [
        op(0, "write", "good", 1, invoke=1, complete=2),
        op(1, "read", "good", 1, invoke=3, complete=4),
        op(2, "write", "bad", 1, invoke=1, complete=2),
        op(3, "read", "bad", None, invoke=3, complete=4),
    ]
    result = check_linearizable(history)
    assert not result.linearizable
    assert "'bad'" in result.detail


def test_report_format_states_the_verdict():
    history = [op(0, "write", "k", 1, invoke=1, complete=2)]
    report = format_report(check_linearizable(history), history)
    assert "LINEARIZABLE" in report


# -------------------------------------------------------------- integration
def _recorded_partition_history(node_class: type[RaftNode]):
    """One partition, two writers, one reader — recorded as a history.

    A leader is partitioned with a single follower.  Client A writes
    ``k=ghost`` through that minority leader; client B writes
    ``k=real`` through the majority side, which truly commits it;
    client C then reads ``k`` from the minority leader.  Whether A's
    write "committed" — and what C observes — depends entirely on
    whether the commit rule is intact.
    """
    recorder = HistoryRecorder()
    sim = Simulator(cluster_size=5, seed=7, node_class=node_class,
                    check_quorum_enabled=False)
    leader = sim.wait_for_leader()
    assert leader is not None
    base = sim.client_write(set_command("base", 1))
    assert base and sim.wait_committed(base[1])
    partner = next(n for n in sim.nodes if n.id != leader.id)
    majority = [n.id for n in sim.nodes if n.id not in (leader.id, partner.id)]
    sim.partition([[leader.id, partner.id], majority])

    def drive(fn) -> None:
        """Step the simulator, tolerating the invariant observer.

        Once the mutant has "committed" the ghost entry, the majority's
        own committed entry at the same index makes the simulator's
        History.observe raise on every subsequent step — that conflict
        *is* the bug, surfacing in the server-side checker.  Each step
        still makes its progress before the observer runs, so catching
        the raise and driving on records the client-visible story,
        which is what this history is for.  The control run never
        raises.
        """
        try:
            fn()
        except InvariantViolation:
            pass

    def drive_until(predicate, attempts: int = 60) -> None:
        for _ in range(attempts):
            if predicate():
                return
            drive(lambda: sim.run(25))

    drive(lambda: sim.run(60))

    write_a = recorder.invoke("A", "write", "k", "ghost")
    ghost = sim.client_write(set_command("k", "ghost"), node_id=leader.id)
    assert ghost is not None
    drive_until(lambda: leader.commit_index >= ghost[1])
    if leader.commit_index >= ghost[1]:
        recorder.complete(write_a)
    else:
        recorder.fail(write_a)

    write_b = recorder.invoke("B", "write", "k", "real")
    real = sim.client_write(set_command("k", "real"))
    assert real is not None
    drive_until(
        lambda: sim.leader() is not None and sim.leader().kv.get("k") == "real"
    )
    majority_leader = sim.leader()
    assert majority_leader is not None
    assert majority_leader.kv.get("k") == "real"
    recorder.complete(write_b)

    read_c = recorder.invoke("C", "read", "k")
    if leader.last_applied >= ghost[1]:
        # The minority leader believes the ghost write committed and
        # serves reads from its state machine: C sees the ghost.
        recorder.complete(read_c, leader.kv.get("k"))
    else:
        served = sim.client_read("k")
        assert served.ok
        recorder.complete(read_c, served.value)
    return recorder.history()


def test_checker_clears_the_control_run():
    history = _recorded_partition_history(RaftNode)
    result = check_linearizable(history)
    assert result.linearizable, format_report(result, history)


def test_checker_convicts_the_premature_commit_mutant():
    # The mutant "commits" the ghost write on two copies.  A's write
    # therefore completes *before* B's in real time, B's write truly
    # commits — and C still reads the ghost.  No sequential order
    # explains that: the ghost was overwritten by a later completed
    # write, yet it is what a later read observes.
    history = _recorded_partition_history(PrematureCommitNode)
    result = check_linearizable(history)
    assert not result.linearizable, format_report(result, history)
