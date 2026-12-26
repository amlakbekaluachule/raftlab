import pytest

from raftlab.cli import SCENARIOS, main


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_cli_scenario(scenario, capsys):
    assert main([scenario, "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "INVARIANTS:" in out
    assert "converged=True" in out


def test_cli_nodes_flag(capsys):
    assert main(["election", "--nodes", "3", "--seed", "3"]) == 0
    assert "nodes=3" in capsys.readouterr().out
