"""Jepsen-style linearizability checker for recorded client histories.

The invariant checker in :mod:`raftlab.invariants` watches the servers.
This module watches the *clients*: it takes a recorded history of
client operations — each with an invoke time, a completion time, and
the result the client observed — and decides whether there exists a
sequential ordering of those operations that (a) respects real-time
order (an operation that finished before another started must come
first) and (b) is legal for a key-value register with list appends.
If no such ordering exists, the history is **not linearizable**: some
client observed a state of the world no correct implementation could
have produced — the signature of a lost write, a stale read, or a
"committed" value that later vanished.

The check is per key, which is sound because linearizability is a
*local* property (Herlihy & Wing, 1990): a multi-key history is
linearizable iff every per-key projection is.  Within a key the search
is a Knossos-style backtracking over linear extensions of the real-time
order, memoized on ``(linearized set, model state)``; histories of a
few dozen operations per key check in milliseconds, and a state budget
guards against pathological blow-ups (reported as ``exhausted`` rather
than guessed).

Operation semantics:

* ``write`` — set the key to ``value``; a completed write must appear
  in the linearization.
* ``append`` — append ``value`` to the key's list; reads observe the
  whole list, so an append's effect is visible in every later read.
* ``read`` — must observe exactly the model state at its linearization
  point (the written value, or the list built so far; ``None`` for a
  key never written).
* Failed operations (``ok=False``) and crashed ones (no completion)
  *may* have taken effect: the search tries them both ways, which is
  the standard treatment — a client that never heard back cannot
  distinguish "never happened" from "happened, reply lost".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Op:
    """One recorded client operation."""

    id: int
    client: str
    kind: str  # "write" | "read" | "append"
    key: str
    value: Any = None  # write/append: the argument; read: the observed value
    invoke: int = 0
    complete: Optional[int] = None  # None = crashed / never returned
    ok: bool = True  # False = returned with an error

    @property
    def must_linearize(self) -> bool:
        """Completed, successful operations definitely took effect."""
        return self.complete is not None and self.ok


@dataclass
class CheckResult:
    linearizable: bool
    exhausted: bool = False
    # Per-key witness: a legal sequential order of op ids, when one
    # exists for every key.
    witness: dict[str, list[int]] = field(default_factory=dict)
    # Per-key explanation when the check fails (first failing key).
    detail: str = ""


class HistoryRecorder:
    """Builds a history from a sequential test driver.

    Times come from a logical counter bumped on every event, which —
    because the driver is sequential — preserves the true real-time
    order of the operations it brackets: call :meth:`invoke` just
    before performing an operation and :meth:`complete` /
    :meth:`fail` / :meth:`crash` just after learning its outcome.
    """

    def __init__(self) -> None:
        self._clock = 0
        self._next_id = 0
        self.ops: list[Op] = []

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def invoke(self, client: str, kind: str, key: str, value: Any = None) -> Op:
        op = Op(
            id=self._next_id,
            client=client,
            kind=kind,
            key=key,
            value=value,
            invoke=self._tick(),
        )
        self._next_id += 1
        self.ops.append(op)
        return op

    def complete(self, op: Op, value: Any = None) -> Op:
        if op.kind == "read":
            op.value = value
        op.complete = self._tick()
        op.ok = True
        return op

    def fail(self, op: Op) -> Op:
        op.complete = self._tick()
        op.ok = False
        return op

    def crash(self, op: Op) -> Op:
        op.complete = None
        op.ok = False
        return op

    def history(self) -> list[Op]:
        return list(self.ops)


def _predecessors(ops: list[Op]) -> dict[int, frozenset[int]]:
    """Real-time order: p precedes o iff p completed before o invoked."""
    preds: dict[int, set[int]] = {op.id: set() for op in ops}
    for p in ops:
        if p.complete is None:
            continue
        for o in ops:
            if p.id != o.id and p.complete < o.invoke:
                preds[o.id].add(p.id)
    return {op_id: frozenset(ps) for op_id, ps in preds.items()}


def _apply(state: Any, op: Op) -> tuple[bool, Any]:
    """Try to linearize ``op`` at the current model state.

    Returns ``(legal, new_state)``.  Reads are legal only when the
    observed value equals the state; writes/appends always are.
    """
    if op.kind == "read":
        observed = tuple(op.value) if isinstance(op.value, list) else op.value
        if state is None and observed == ():
            return True, state  # an untouched list key reads as empty
        return (observed == state), state
    if op.kind == "write":
        return True, op.value
    if op.kind == "append":
        current = state if isinstance(state, tuple) else ()
        return True, current + (op.value,)
    raise ValueError(f"unknown op kind {op.kind!r}")


def _check_key(
    ops: list[Op], initial: Any, max_states: int
) -> tuple[bool, bool, Optional[list[int]]]:
    """Backtracking search for one key.  Returns (linearizable,
    exhausted, witness op-id order)."""
    preds = _predecessors(ops)
    required = frozenset(op.id for op in ops if op.must_linearize)
    optional = frozenset(op.id for op in ops if not op.must_linearize)
    start_state = tuple(initial) if isinstance(initial, list) else initial
    failed: set[tuple[frozenset[int], frozenset[int], Any]] = set()
    budget = [max_states]

    def search(
        linearized: frozenset[int], dropped: frozenset[int], state: Any
    ) -> Optional[list[int]]:
        # "Decided" = linearized or dropped.  A failed/crashed op is a
        # real-time predecessor of later ops, but unlike a successful op
        # it does not *have* to linearize before them: it may simply
        # never have taken effect.  The search therefore decides each
        # optional op both ways — linearize it (it took effect, in which
        # case its successors are constrained by it) or drop it (it did
        # not, and constrains nothing).
        if required <= linearized:
            return []
        if budget[0] <= 0:
            return None
        memo_key = (linearized, dropped, state)
        if memo_key in failed:
            return None
        budget[0] -= 1
        decided = linearized | dropped
        for op in ops:
            if op.id in decided:
                continue
            if not preds[op.id] <= decided:
                continue  # a real-time predecessor is not decided yet
            legal, new_state = _apply(state, op)
            if legal:
                rest = search(linearized | {op.id}, dropped, new_state)
                if rest is not None:
                    return [op.id] + rest
            if op.id in optional:
                rest = search(linearized, dropped | {op.id}, state)
                if rest is not None:
                    return rest
        failed.add(memo_key)
        return None

    witness = search(frozenset(), frozenset(), start_state)
    if witness is not None:
        # Optional (failed/crashed) ops that the witness used are in it;
        # unused ones simply never took effect.
        return True, False, witness
    return False, budget[0] <= 0, None


def check_linearizable(
    ops: list[Op],
    initial: Any = None,
    max_states: int = 200_000,
) -> CheckResult:
    """Decide whether the recorded history is linearizable.

    ``initial`` is the model state of every key before the history
    starts (``None`` = unset; a list is read as the initial list for
    append histories).  Per-key witnesses are returned on success; on
    failure, ``detail`` names the first key with no legal ordering.
    """
    by_key: dict[str, list[Op]] = {}
    for op in ops:
        by_key.setdefault(op.key, []).append(op)
    witness: dict[str, list[int]] = {}
    for key in sorted(by_key):
        ok, exhausted, order = _check_key(by_key[key], initial, max_states)
        if exhausted:
            return CheckResult(
                linearizable=False,
                exhausted=True,
                detail=f"search budget exhausted on key {key!r}; verdict unknown",
            )
        if not ok:
            ids = [op.id for op in by_key[key]]
            return CheckResult(
                linearizable=False,
                detail=(
                    f"key {key!r}: no sequential order of ops {ids} respects "
                    "real-time order and the observed results"
                ),
            )
        witness[key] = order if order is not None else []
    return CheckResult(linearizable=True, witness=witness)


def format_report(result: CheckResult, ops: list[Op]) -> str:
    """A short Jepsen-style verdict block for a checked history."""
    lines = [
        "Linearizability check",
        f"  operations: {len(ops)} "
        f"({sum(1 for o in ops if o.must_linearize)} completed ok, "
        f"{sum(1 for o in ops if not o.must_linearize)} failed/crashed)",
    ]
    if result.exhausted:
        lines.append("  verdict: UNKNOWN (search budget exhausted)")
    elif result.linearizable:
        lines.append("  verdict: LINEARIZABLE")
        for key, order in sorted(result.witness.items()):
            lines.append(f"  witness[{key}]: ops {order}")
    else:
        lines.append("  verdict: NOT LINEARIZABLE")
        lines.append(f"  {result.detail}")
    return "\n".join(lines)
