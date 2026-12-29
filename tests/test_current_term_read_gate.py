"""Regression tests: the current-term read gate (dissertation §6.4).

A node whose log holds an entry that a previous leader committed —
but which this node never learned was committed (its commit index
lags) — can win an election.  Before it commits an entry in its *own*
term, it must not serve linearizable reads: its state machine has not
applied the committed entry, yet its commit index looks "caught up"
with itself, so both lease reads and ReadIndex could serve stale
state.  The traced path also counted *failed* AppendEntries replies
as lease acknowledgements; only successful replies may refresh
``_last_ack``.
"""

from __future__ import annotations

import random
from collections import deque

from raftlab import LogEntry, Message, RaftNode, Role, set_command


def make_nodes(n=3):
    return [RaftNode(i, [j for j in range(n) if j != i], random.Random(i))
            for i in range(n)]


def deliver(nodes, messages, now):
    """Deliver messages (and any they generate) until quiescence."""
    queue = deque(messages)
    while queue:
        msg = queue.popleft()
        queue.extend(nodes[msg.dst].receive(msg, now))

# ------------------------------------------------------------- read gate
def elect_with_unlearned_commit():
    """Node 0 wins term 2 holding a term-1 entry that was committed by
    the old leader but whose commit node 0 never learned about."""
    nodes = make_nodes()
    committed = LogEntry(1, set_command("k", "committed-value"))
    for node in nodes:
        node.current_term = 1
        node.log = [committed]
        node.commit_index = -1  # commit was never learned on any node here
        node.last_applied = -1
    leader = nodes[0]
    votes = leader._start_election(now=100)
    # Deliver only the vote round: the AppendEntries broadcast that
    # _become_leader returns is deliberately left undelivered, so the
    # new leader's no-op is still uncommitted at this point.
    for vote in votes:
        for reply in nodes[vote.dst].receive(vote, now=100):
            leader.receive(reply, now=100)
    assert leader.role is Role.LEADER and leader.current_term == 2
    # The leader's own no-op (index 1, term 2) is appended but NOT yet
    # committed or applied, and the term-1 entry is not applied either.
    assert leader.commit_index == -1 and leader.kv == {}
    return nodes, leader


def test_lease_read_refused_until_current_term_entry_commits():
    nodes, leader = elect_with_unlearned_commit()
    # The lease looks fresh (leader just elected, acks stamped at
    # election time) — without the §6.4 gate this serves None, a stale
    # read missing the committed value.
    assert leader.lease_valid(now=100)
    assert leader.lease_read("k", now=100) == (False, None)


def test_readindex_refused_until_current_term_entry_commits():
    nodes, leader = elect_with_unlearned_commit()
    read_id = leader.begin_read(now=100)
    assert read_id is not None
    assert leader.read_value(read_id, "k") == (False, None)
    # A heartbeat ack that confirms *leadership* but carries no new
    # match (so it cannot advance the commit index): without the §6.4
    # gate this confirms the read, which then serves the state machine
    # at the leader's stale commit index (-1) — missing the committed
    # term-1 entry entirely.
    ack = Message(
        kind="append_entries_reply", src=1, dst=0, term=leader.current_term,
        success=True, match_index=-1, read_id=read_id,
    )
    leader.receive(ack, now=100)
    assert leader.read_status(read_id) == "pending"
    assert leader.read_value(read_id, "k") == (False, None)
    # Drive the leader's replication round: followers ack the no-op,
    # the commit index advances past the term-1 entry and applies it.
    deliver(nodes, leader._broadcast_append_entries(), now=101)
    assert leader.commit_index >= 1 and leader.kv["k"] == "committed-value"
    # The read begun before the gate opened now confirms through its
    # own heartbeat round and serves the committed value; the lease
    # path opens too.
    deliver(nodes, leader.read_heartbeat(read_id), now=102)
    assert leader.read_status(read_id) == "confirmed"
    assert leader.read_value(read_id, "k") == (True, "committed-value")
    assert leader.lease_read("k", now=102) == (True, "committed-value")


def test_failed_append_reply_does_not_refresh_lease_ack():
    nodes, leader = elect_with_unlearned_commit()
    leader._last_ack[1] = 0  # last genuine contact long ago
    reply = Message(
        kind="append_entries_reply", src=1, dst=0, term=leader.current_term,
        success=False, conflict_index=0, conflict_term=1,
    )
    leader.receive(reply, now=100)
    assert leader._last_ack[1] == 0


