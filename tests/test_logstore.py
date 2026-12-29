"""Segmented on-disk log storage (raftlab.logstore).

The failures these tests exist to exclude are the durable-storage
classics: a crash mid-append leaving a torn record that a restart then
trusts, compaction that loses or resurrects entries across a reopen,
and suffix truncation that leaves the overwritten entries on disk to
reappear after recovery.
"""

from __future__ import annotations

import pytest

from raftlab import LogEntry, Simulator, set_command
from raftlab.logstore import SegmentedLogStore
from raftlab.raft_types import append_command, session_command


def entries(n: int, term: int = 1) -> list[LogEntry]:
    return [LogEntry(term, set_command(f"k{i}", i)) for i in range(n)]


def test_append_and_random_access(tmp_path):
    store = SegmentedLogStore(tmp_path)
    made = entries(10)
    made[3] = LogEntry(2, session_command("c1", 0, append_command("xs", "a")))
    for i, entry in enumerate(made):
        assert store.append(entry) == i
    assert len(store) == 10 and store.base_index == 0 and store.last_index == 9
    for i, entry in enumerate(made):
        got = store.entry_at(i)
        assert got.term == entry.term and got.command == entry.command
    assert store.entries_from(7) == made[7:]
    with pytest.raises(IndexError):
        store.entry_at(10)
    with pytest.raises(IndexError):
        store.entry_at(-1)


def test_rotation_across_segments(tmp_path):
    store = SegmentedLogStore(tmp_path, max_segment_bytes=200)
    store.extend(entries(30))
    assert store.segment_count > 1
    assert [store.entry_at(i).command["value"] for i in range(30)] == list(range(30))


def test_reopen_recovers_exactly(tmp_path):
    store = SegmentedLogStore(tmp_path, max_segment_bytes=300)
    store.extend(entries(25, term=3))
    del store
    reopened = SegmentedLogStore(tmp_path, max_segment_bytes=300)
    assert len(reopened) == 25 and reopened.last_index == 24
    assert [reopened.entry_at(i).command["value"] for i in range(25)] == list(range(25))
    # Appends continue at the right absolute index after recovery.
    assert reopened.append(LogEntry(4, set_command("next", 1))) == 25


def test_torn_tail_is_truncated_on_recovery(tmp_path):
    store = SegmentedLogStore(tmp_path)
    store.extend(entries(5))
    seg = next(tmp_path.glob("seg-*.log"))
    with open(seg, "ab") as fh:  # crash mid-append: partial record
        fh.write(b"\x00\x00\x00\x40half-a-payload")
    del store
    reopened = SegmentedLogStore(tmp_path)
    assert len(reopened) == 5 and reopened.last_index == 4
    assert reopened.append(LogEntry(1, set_command("after", "crash"))) == 5
    assert SegmentedLogStore(tmp_path).entry_at(5).command["key"] == "after"


def test_corrupt_record_ends_the_log_there(tmp_path):
    store = SegmentedLogStore(tmp_path)
    store.extend(entries(6))
    seg = next(tmp_path.glob("seg-*.log"))
    data = bytearray(seg.read_bytes())
    data[-1] ^= 0xFF  # break the last record's CRC
    seg.write_bytes(bytes(data))
    del store
    reopened = SegmentedLogStore(tmp_path)
    assert len(reopened) == 5  # the corrupt record and beyond are gone


def test_truncate_suffix_replaces_conflicting_entries(tmp_path):
    store = SegmentedLogStore(tmp_path, max_segment_bytes=250)
    store.extend(entries(10, term=1))
    store.truncate_suffix(6)
    assert len(store) == 6 and store.last_index == 5
    # A new leader's conflicting suffix overwrites from index 6.
    for i in range(6, 9):
        assert store.append(LogEntry(2, set_command(f"n{i}", i))) == i
    del store
    reopened = SegmentedLogStore(tmp_path, max_segment_bytes=250)
    assert reopened.last_index == 8
    assert [reopened.entry_at(i).term for i in range(9)] == [1] * 6 + [2] * 3
    assert reopened.entry_at(8).command["key"] == "n8"


def test_truncate_prefix_compacts_and_survives_reopen(tmp_path):
    store = SegmentedLogStore(tmp_path, max_segment_bytes=250)
    store.extend(entries(20))
    store.truncate_prefix(11)  # snapshot subsumes indexes 0..11
    assert store.base_index == 12 and len(store) == 8
    with pytest.raises(IndexError):
        store.entry_at(11)
    assert store.entry_at(12).command["value"] == 12
    del store
    reopened = SegmentedLogStore(tmp_path, max_segment_bytes=250)
    assert reopened.base_index == 12 and len(reopened) == 8
    assert reopened.entry_at(19).command["value"] == 19
    assert reopened.append(LogEntry(1, set_command("k20", 20))) == 20


def test_store_mirrors_a_live_nodes_log(tmp_path):
    sim = Simulator(cluster_size=3, seed=31)
    assert sim.wait_for_leader() is not None
    for i in range(5):
        result = sim.client_write(set_command(f"m{i}", i))
        assert result is not None and sim.wait_committed(result[1])
    sim.run_until(lambda s: s.converged(), max_ticks=2000)
    node = sim.nodes[0]
    store = SegmentedLogStore(tmp_path)
    expected = [node.entry_at(i) for i in range(node.last_log_index + 1)
                if i > node.last_included_index]
    store.extend(expected)
    del store
    reopened = SegmentedLogStore(tmp_path)
    got = reopened.entries_from(0)
    assert [(e.term, e.command) for e in got] == [(e.term, e.command) for e in expected]
