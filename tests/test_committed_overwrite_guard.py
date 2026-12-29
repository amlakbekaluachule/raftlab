"""Regression tests: the committed-entry overwrite guard.

AppendEntries merging used to protect committed entries with an
``assert`` inside the merge loop (gone under ``python -O``, and late
even when live).  The batch is now pre-scanned: any entry conflicting
with a committed entry rejects the whole batch, log untouched, while
legitimate overwrites of the *uncommitted* suffix still work.
"""

from __future__ import annotations

import random

from raftlab import LogEntry, Message, RaftNode, set_command

# ------------------------------------------------------- overwrite guard
def make_follower():
    node = RaftNode(0, [1, 2], random.Random(0))
    node.current_term = 1
    node.log = [
        LogEntry(1, set_command("a", 1)),
        LogEntry(1, set_command("b", 2)),
        LogEntry(1, set_command("c", 3)),  # uncommitted suffix
    ]
    node.commit_index = 1  # indexes 0..1 are committed
    return node


def test_batch_conflicting_with_committed_entry_is_rejected_untouched():
    follower = make_follower()
    before = list(follower.log)
    crafted = Message(
        kind="append_entries", src=1, dst=0, term=2,
        prev_log_index=-1, prev_log_term=0,
        entries=(
            LogEntry(1, set_command("a", 1)),    # matches committed
            LogEntry(2, set_command("b", 999)),  # conflicts with committed
            LogEntry(2, set_command("d", 4)),
        ),
        leader_commit=-1,
    )
    replies = follower.receive(crafted, now=10)
    assert replies[0].success is False
    assert follower.log == before  # no partial mutation of the batch


def test_batch_conflicting_at_first_committed_index_is_rejected():
    follower = make_follower()
    before = list(follower.log)
    crafted = Message(
        kind="append_entries", src=1, dst=0, term=2,
        prev_log_index=-1, prev_log_term=0,
        entries=(LogEntry(2, set_command("a", 999)),),
        leader_commit=-1,
    )
    replies = follower.receive(crafted, now=10)
    assert replies[0].success is False
    assert follower.log == before


def test_uncommitted_suffix_overwrite_still_works():
    follower = make_follower()
    legit = Message(
        kind="append_entries", src=1, dst=0, term=2,
        prev_log_index=1, prev_log_term=1,
        entries=(LogEntry(2, set_command("c", 33)),),
        leader_commit=1,
    )
    replies = follower.receive(legit, now=10)
    assert replies[0].success is True
    assert follower.log[2] == LogEntry(2, set_command("c", 33))
    assert follower.log[:2] == make_follower().log[:2]  # committed prefix intact
