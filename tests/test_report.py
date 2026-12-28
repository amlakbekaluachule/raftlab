"""The results report generator: chaos sweep + mutant demos -> Markdown."""

from raftlab.report import (
    generate_report,
    render_markdown,
    run_chaos_sweep,
    run_mutant_demos,
    run_sweep,
)


def test_chaos_sweep_small_range_all_pass():
    results = run_chaos_sweep(range(4), duration=800)
    assert len(results) == 4
    assert all(r.ok for r in results)
    assert all(r.checks["election_safety"] for r in results)
    assert all(r.checks["state_machine_safety"] for r in results)


def test_mutant_demos_all_caught_with_clean_controls():
    results = run_mutant_demos()
    assert len(results) >= 2
    for result in results:
        assert result.caught, f"{result.name} was not caught"
        assert result.control_ok, f"control for {result.name} failed"


def test_rendered_report_has_summary_table_and_honesty_note():
    report = run_sweep(range(3), include_mutants=True, duration=800)
    text = render_markdown(report)
    assert "| Seeds run | 3 |" in text
    assert "**Invariant violations found** | **0**" in text
    assert "Mutation demos" in text
    # The report must never overclaim: testing evidence, not a proof.
    assert "not a proof" in text.lower()
    for name in ("election_safety", "leader_append_only", "log_matching",
                 "state_machine_safety", "leader_completeness"):
        assert name in text


def test_generate_report_end_to_end_small():
    text = generate_report(seeds=range(2), duration=800)
    assert text.startswith("# RaftLab")
    assert "NoElectionRestrictionNode" in text
