"""Unit tests for the configuration / joint-consensus arithmetic.

The integration tests in test_membership.py exercise reconfiguration end
to end; these tests pin the pure quorum arithmetic underneath it —
including the joint-consensus intersection property (no two disjoint
majorities) enumerated exhaustively for small configurations.
"""

import itertools

import pytest

from raftlab.config import (
    Config,
    JointConfig,
    config_command,
    describe,
    is_member,
    is_quorum,
    joint_config,
    joint_config_command,
    parse_config_command,
    plain_config,
    quorum_count_ok,
    voter_union,
)


# ------------------------------------------------------------------ basics
def test_empty_configurations_are_rejected():
    with pytest.raises(ValueError):
        Config(frozenset())
    with pytest.raises(ValueError):
        JointConfig(frozenset(), frozenset({1}))
    with pytest.raises(ValueError):
        JointConfig(frozenset({1}), frozenset())


def test_plain_config_membership_and_union():
    cfg = plain_config([0, 1, 2])
    assert cfg.union() == frozenset({0, 1, 2})
    assert is_member(cfg, 1)
    assert not is_member(cfg, 7)
    assert voter_union(cfg) == frozenset({0, 1, 2})


def test_joint_config_union_spans_both_sides():
    cfg = joint_config([0, 1, 2], [2, 3, 4])
    assert cfg.union() == frozenset({0, 1, 2, 3, 4})
    assert is_member(cfg, 0) and is_member(cfg, 4)
    assert not is_member(cfg, 9)
    assert voter_union(cfg) == cfg.union()


def test_describe_renders_both_forms():
    assert describe(plain_config([2, 0, 1])) == "C[0, 1, 2]"
    text = describe(joint_config([0, 1], [1, 2]))
    assert text.startswith("C[0, 1],C[1, 2]")
    assert "joint" in text


# ------------------------------------------------------- plain quorum rules
@pytest.mark.parametrize(
    "voters,votes,expected",
    [
        ({0}, {0}, True),
        ({0}, set(), False),
        ({0, 1, 2}, {0, 1}, True),
        ({0, 1, 2}, {0}, False),
        ({0, 1, 2}, {0, 1, 2}, True),
        ({0, 1, 2}, {0, 9}, False),          # non-voter votes do not count
        ({0, 1, 2, 3}, {0, 1}, False),       # exactly half is not a majority
        ({0, 1, 2, 3}, {0, 1, 2}, True),
        ({0, 1, 2, 3, 4}, {2, 3, 4}, True),
        ({0, 1, 2, 3, 4}, {2, 3}, False),
    ],
)
def test_plain_quorum_table(voters, votes, expected):
    assert is_quorum(plain_config(voters), votes) is expected


# ------------------------------------------------------- joint quorum rules
def test_joint_quorum_needs_a_majority_of_each_side():
    cfg = joint_config([0, 1, 2], [2, 3, 4])
    assert is_quorum(cfg, {0, 1, 3, 4})        # 2/3 old and 2/3 new
    assert is_quorum(cfg, {0, 1, 2, 3, 4})
    assert not is_quorum(cfg, {0, 1, 2})       # old majority only
    assert not is_quorum(cfg, {2, 3, 4})       # new majority only
    assert not is_quorum(cfg, {0, 3, 4})       # 1/3 old
    assert not is_quorum(cfg, {0, 1, 3})       # 1/3 new


def test_joint_quorum_with_disjoint_sides():
    cfg = joint_config([0, 1], [2, 3])
    assert is_quorum(cfg, {0, 1, 2, 3})
    assert is_quorum(cfg, {0, 2}) is False     # 1/2 is not a majority
    assert is_quorum(cfg, {0, 1, 2}) is False
    assert is_quorum(cfg, {1, 2, 3}) is False


def test_joint_quorums_always_intersect_in_a_voter():
    """The safety core of joint consensus: any two joint quorums share at
    least one server, so two leaders/commits cannot be decided by disjoint
    majorities during a reconfiguration.  Enumerated exhaustively."""
    universes = [
        joint_config([0, 1, 2], [2, 3, 4]),
        joint_config([0, 1, 2], [0, 1, 2, 3, 4]),
        joint_config([0, 1], [1, 2]),
        joint_config([0, 1, 2, 3, 4], [3, 4, 5]),
    ]
    for cfg in universes:
        universe = sorted(cfg.union())
        quorums = [
            set(combo)
            for size in range(len(universe) + 1)
            for combo in itertools.combinations(universe, size)
            if is_quorum(cfg, combo)
        ]
        assert quorums, "a joint configuration must admit some quorum"
        for a, b in itertools.combinations(quorums, 2):
            assert a & b, f"disjoint quorums {a} and {b} under {describe(cfg)}"


def test_single_server_joint_config():
    cfg = joint_config([0], [0])
    assert is_quorum(cfg, {0})
    assert not is_quorum(cfg, set())


# ------------------------------------------------- quorum over match counts
def test_quorum_count_ok_plain():
    cfg = plain_config([0, 1, 2])
    counts = {0: 10, 1: 10, 2: 3}
    assert quorum_count_ok(cfg, counts, 10)
    assert quorum_count_ok(cfg, counts, 3)
    assert not quorum_count_ok(cfg, counts, 11)
    # Missing voters count as -1 (never reached any threshold >= 0).
    assert not quorum_count_ok(cfg, {0: 10}, 10)
    assert not quorum_count_ok(cfg, {}, 0)


def test_quorum_count_ok_joint_needs_both_sides():
    cfg = joint_config([0, 1, 2], [2, 3, 4])
    counts = {0: 8, 1: 8, 2: 8, 3: 1, 4: 1}
    assert not quorum_count_ok(cfg, counts, 8)   # new side short
    counts[3] = 8
    assert quorum_count_ok(cfg, counts, 8)       # both sides satisfied
    counts[0] = 0
    assert quorum_count_ok(cfg, counts, 8)       # old side still has 2/3
    counts[1] = 0
    assert not quorum_count_ok(cfg, counts, 8)   # old side now short (1/3)


def test_quorum_count_ok_matches_is_quorum_on_indicators():
    """quorum_count_ok at a threshold equals is_quorum over the set of
    voters whose count reached the threshold — the two APIs must agree."""
    configs = [plain_config([0, 1, 2, 3, 4]), joint_config([0, 1, 2], [2, 3, 4])]
    counts = {0: 5, 1: 2, 2: 9, 3: 5, 4: 0}
    for cfg in configs:
        for threshold in range(0, 11):
            reached = {v for v, c in counts.items() if c >= threshold}
            assert quorum_count_ok(cfg, counts, threshold) == is_quorum(cfg, reached)


# ------------------------------------------------------- log command coding
def test_config_commands_round_trip_through_parse():
    plain = parse_config_command(config_command([3, 1, 2]))
    assert plain == Config(frozenset({1, 2, 3}))
    joint = parse_config_command(joint_config_command([0, 1, 2], [2, 3]))
    assert joint == JointConfig(frozenset({0, 1, 2}), frozenset({2, 3}))


def test_config_commands_are_sorted_and_json_friendly():
    cmd = config_command([5, 3, 4])
    assert cmd == {"op": "config", "voters": [3, 4, 5]}
    jcmd = joint_config_command([2, 0], [9, 7])
    assert jcmd == {"op": "config_joint", "old": [0, 2], "new": [7, 9]}


@pytest.mark.parametrize(
    "command",
    [
        {"op": "set", "key": "x", "value": 1},
        {"op": "delete", "key": "x"},
        {"op": "noop"},
        {},
    ],
)
def test_parse_config_command_ignores_data_commands(command):
    assert parse_config_command(command) is None


def test_parsed_config_drives_quorum_decisions():
    """A configuration recovered from a log command must behave exactly
    like the same configuration built directly."""
    recovered = parse_config_command(joint_config_command([0, 1, 2], [2, 3, 4]))
    direct = joint_config([0, 1, 2], [2, 3, 4])
    universe = range(6)
    for size in range(7):
        for combo in itertools.combinations(universe, size):
            assert is_quorum(recovered, combo) == is_quorum(direct, combo)
