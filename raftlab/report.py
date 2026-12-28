"""Results report generator.

Runs the chaos suite over a range of seeds, runs the mutant demos, and
renders a Markdown summary: how many seeds ran, how many invariant
violations were found (zero, if the build is healthy), and whether each
deliberately-broken mutant was caught by the checker.

The report is explicit about what this evidence is: a large number of
deterministic test runs that *found no violation*, plus proof that the
checks fire when the protocol is broken.  That is strong testing
evidence — it is not a proof of correctness, and the report says so.

Usage::

    python -m raftlab.cli report --seeds 150 --out RESULTS.md
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .invariants import InvariantViolation
from .mutants import MUTANT_SCENARIOS
from .raft import RaftNode
from .simulator import Simulator, chaos_run

SAFETY_CHECKS = (
    "election_safety",
    "leader_append_only",
    "log_matching",
    "state_machine_safety",
    "leader_completeness",
)


@dataclass
class SeedResult:
    seed: int
    ok: bool
    checks: dict[str, bool] = field(default_factory=dict)
    error: Optional[str] = None
    elections: int = 0
    writes: int = 0


@dataclass
class MutantResult:
    name: str
    caught: bool
    control_ok: bool
    detail: str = ""


@dataclass
class SweepReport:
    seed_results: list[SeedResult]
    mutant_results: list[MutantResult]
    cluster_size: int
    snapshot_threshold: Optional[int]
    elapsed_seconds: float

    @property
    def violations(self) -> int:
        return sum(1 for r in self.seed_results if not r.ok)

    @property
    def all_caught(self) -> bool:
        return all(m.caught and m.control_ok for m in self.mutant_results)


def run_chaos_sweep(
    seeds: Iterable[int],
    cluster_size: int = 5,
    *,
    snapshot_threshold: Optional[int] = None,
    duration: int = 1500,
) -> list[SeedResult]:
    """Run one chaos simulation per seed, recording the invariant verdict.

    A seed "passes" when the run converges, every safety check holds, and
    the final write is visible on every voter — the same bar as the
    pytest chaos suite.
    """
    results: list[SeedResult] = []
    for seed in seeds:
        try:
            sim = chaos_run(
                seed=seed,
                cluster_size=cluster_size,
                duration=duration,
                snapshot_threshold=snapshot_threshold,
            )
            checks = sim.check_invariants()
            ok = all(checks.values()) and sim.converged()
            results.append(
                SeedResult(
                    seed=seed,
                    ok=ok,
                    checks=checks,
                    elections=sim.metrics.elections,
                    writes=sim.metrics.client_writes,
                )
            )
        except InvariantViolation as exc:
            results.append(SeedResult(seed=seed, ok=False, error=str(exc)))
        except AssertionError as exc:  # protocol-internal consistency assert
            results.append(SeedResult(seed=seed, ok=False, error=f"assert: {exc}"))
    return results


def run_mutant_demos() -> list[MutantResult]:
    """Run each mutant scenario twice: once with the mutant node class
    (the checker must raise) and once with stock RaftNode (it must not).
    """
    results: list[MutantResult] = []
    for name, mutant_class, scenario in MUTANT_SCENARIOS:
        caught = False
        detail = ""
        try:
            scenario(mutant_class)
        except InvariantViolation as exc:
            caught = True
            detail = str(exc)
        except AssertionError as exc:
            detail = f"uncaught assert: {exc}"
        control_ok = True
        control_detail = ""
        try:
            scenario(RaftNode)
        except AssertionError as exc:
            control_ok = False
            control_detail = str(exc)
        results.append(
            MutantResult(
                name=name,
                caught=caught,
                control_ok=control_ok,
                detail=detail or control_detail,
            )
        )
    return results


def run_sweep(
    seeds: Iterable[int],
    cluster_size: int = 5,
    *,
    snapshot_threshold: Optional[int] = None,
    include_mutants: bool = True,
    duration: int = 1500,
) -> SweepReport:
    started = time.perf_counter()
    seed_results = run_chaos_sweep(
        seeds,
        cluster_size=cluster_size,
        snapshot_threshold=snapshot_threshold,
        duration=duration,
    )
    mutant_results = run_mutant_demos() if include_mutants else []
    return SweepReport(
        seed_results=seed_results,
        mutant_results=mutant_results,
        cluster_size=cluster_size,
        snapshot_threshold=snapshot_threshold,
        elapsed_seconds=time.perf_counter() - started,
    )


def render_markdown(report: SweepReport) -> str:
    total = len(report.seed_results)
    passed = sum(1 for r in report.seed_results if r.ok)
    total_elections = sum(r.elections for r in report.seed_results)
    total_writes = sum(r.writes for r in report.seed_results)
    lines = [
        "# RaftLab — chaos & mutation results",
        "",
        "Generated by `python -m raftlab.cli report`. Every run is "
        "deterministic: the same seed replays bit-for-bit.",
        "",
        "## Chaos sweep",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cluster size | {report.cluster_size} |",
        f"| Snapshotting | {'threshold ' + str(report.snapshot_threshold) if report.snapshot_threshold else 'off'} |",
        f"| Seeds run | {total} |",
        f"| Seeds passed | {passed} |",
        f"| **Invariant violations found** | **{report.violations}** |",
        f"| Leader elections across sweep | {total_elections} |",
        f"| Client writes across sweep | {total_writes} |",
        f"| Wall time | {report.elapsed_seconds:.1f}s |",
        "",
        "Safety checks verified after every seed: "
        + ", ".join(f"`{name}`" for name in SAFETY_CHECKS)
        + ".",
        "",
    ]
    failures = [r for r in report.seed_results if not r.ok]
    if failures:
        lines += ["### Failing seeds", "", "| Seed | Error |", "|---|---|"]
        for failure in failures:
            lines.append(f"| {failure.seed} | {failure.error} |")
        lines.append("")
    if report.mutant_results:
        lines += [
            "## Mutation demos (does the checker have teeth?)",
            "",
            "Each mutant removes one safety rule from the protocol. The "
            "scenario drives the mutant cluster into the failure the rule "
            "exists to prevent; the same scenario is then run against the "
            "unmodified protocol as a control.",
            "",
            "| Mutant | Broken rule caught? | Control (stock Raft) passes? |",
            "|---|---|---|",
        ]
        rule_names = {
            "NoElectionRestrictionNode": "election restriction (§5.4.1)",
            "PrematureCommitNode": "quorum commit rule (§5.3)",
            "ForgetfulVoterNode": "one vote per term (§5.2)",
        }
        for mutant in report.mutant_results:
            lines.append(
                f"| {mutant.name} ({rule_names.get(mutant.name, '')}) "
                f"| {'YES' if mutant.caught else '**NO**'} "
                f"| {'yes' if mutant.control_ok else '**NO**'} |"
            )
        lines.append("")
    lines += [
        "## What this is — and is not",
        "",
        "This is *testing evidence*: many deterministic fault-injection "
        "runs in which the safety checks held, plus demonstrations that "
        "the checks detect real violations when the protocol is "
        "deliberately broken. It is **not a proof** of correctness — "
        "unexecuted schedules may still hide bugs, which is exactly why "
        "the suite keeps growing.",
        "",
    ]
    return "\n".join(lines)


def generate_report(
    seeds: Iterable[int] = range(150),
    cluster_size: int = 5,
    *,
    snapshot_threshold: Optional[int] = None,
    include_mutants: bool = True,
    duration: int = 1500,
) -> str:
    """Run the sweep and return the Markdown report."""
    report = run_sweep(
        seeds,
        cluster_size=cluster_size,
        snapshot_threshold=snapshot_threshold,
        include_mutants=include_mutants,
        duration=duration,
    )
    return render_markdown(report)
