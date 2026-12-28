"""Unit tests for snapshot serialization and chunk-receiver edge cases.

test_snapshots.py covers the happy paths (reassembly, retransmission,
gap rejection) and the end-to-end InstallSnapshot flow.  These tests pin
the serialization contract itself — round-trip fidelity, the format
version guard, deep-copy isolation — and the receiver behaviors the
integration suite cannot easily force: mid-transfer restarts onto a
newer snapshot, and term mismatches.
"""

import pytest

from raftlab.config import Config, JointConfig
from raftlab.snapshot import Snapshot, SnapshotReceiver, chunk_bytes


def make_snapshot(**overrides):
    kwargs = dict(
        state={"x": 1, "nested": {"list": [1, 2, 3]}},
        last_included_index=41,
        last_included_term=6,
        config=Config(frozenset({0, 1, 2})),
        history={40: ("entry", 40), 41: ("entry", 41)},
    )
    kwargs.update(overrides)
    return Snapshot(**kwargs)


# ------------------------------------------------------------- serde
def test_snapshot_round_trip_preserves_everything():
    snap = make_snapshot()
    restored = Snapshot.from_bytes(snap.to_bytes())
    assert restored.state == snap.state
    assert restored.last_included_index == 41
    assert restored.last_included_term == 6
    assert restored.config == snap.config
    assert restored.history == snap.history


def test_snapshot_round_trip_with_joint_config():
    snap = make_snapshot(config=JointConfig(frozenset({0, 1, 2}), frozenset({2, 3, 4})))
    restored = Snapshot.from_bytes(snap.to_bytes())
    assert restored.config == snap.config
    assert isinstance(restored.config, JointConfig)


def test_snapshot_round_trip_with_empty_history_and_state():
    snap = make_snapshot(state={}, history={})
    restored = Snapshot.from_bytes(snap.to_bytes())
    assert restored.state == {}
    assert restored.history == {}


def test_snapshot_rejects_unknown_format_version():
    import pickle

    payload = {
        "version": 999,
        "state": {},
        "last_included_index": 0,
        "last_included_term": 0,
        "config": Config(frozenset({0})),
        "history": {},
    }
    with pytest.raises(ValueError, match="unsupported snapshot format"):
        Snapshot.from_bytes(pickle.dumps(payload))


def test_deserialized_snapshot_is_independent_of_the_original():
    snap = make_snapshot()
    restored = Snapshot.from_bytes(snap.to_bytes())
    restored.state["nested"]["list"].append(99)
    assert snap.state["nested"]["list"] == [1, 2, 3]


def test_state_copy_is_a_deep_copy():
    snap = make_snapshot()
    copied = snap.state_copy()
    copied["nested"]["list"].append(7)
    copied["new"] = True
    assert snap.state == {"x": 1, "nested": {"list": [1, 2, 3]}}


def test_entry_at_reports_only_covered_indexes():
    snap = make_snapshot()
    assert snap.entry_at(41) == ("entry", 41)
    assert snap.entry_at(40) == ("entry", 40)
    assert snap.entry_at(39) is None
    assert snap.entry_at(42) is None


# ------------------------------------------------------------- chunking
def test_chunk_bytes_exact_multiple_and_remainder():
    data = bytes(range(256)) * 2  # 512 bytes
    assert [len(c) for c in chunk_bytes(data, 128)] == [128, 128, 128, 128]
    assert [len(c) for c in chunk_bytes(data, 200)] == [200, 200, 112]
    assert b"".join(chunk_bytes(data, 37)) == data


def test_chunk_bytes_empty_payload_yields_one_empty_chunk():
    assert chunk_bytes(b"", 16) == [b""]


def test_chunk_bytes_rejects_nonpositive_size():
    with pytest.raises(ValueError):
        chunk_bytes(b"abc", 0)
    with pytest.raises(ValueError):
        chunk_bytes(b"abc", -3)


# ------------------------------------------------------------- receiver
def feed(receiver, snap, *, index, term, chunk_size=16):
    """Feed a whole snapshot; returns the final (accepted, snapshot)."""
    payload = snap.to_bytes()
    chunks = chunk_bytes(payload, chunk_size)
    result = (True, None)
    for i, chunk in enumerate(chunks):
        result = receiver.offer(
            snapshot_index=index,
            snapshot_term=term,
            offset=i * chunk_size,
            data=chunk,
            done=(i == len(chunks) - 1),
        )
        assert result[0], f"chunk {i} rejected"
    return result


def test_receiver_restarts_when_a_newer_snapshot_begins():
    """The leader may compact again mid-transfer and start sending a
    newer snapshot: an offset-0 chunk for a different index must abandon
    the stale partial buffer, not corrupt it."""
    old = make_snapshot(last_included_index=41, last_included_term=6)
    new = make_snapshot(
        state={"x": 2}, last_included_index=57, last_included_term=7
    )
    receiver = SnapshotReceiver()
    payload = old.to_bytes()
    first = chunk_bytes(payload, 16)[0]
    accepted, _ = receiver.offer(
        snapshot_index=41, snapshot_term=6, offset=0, data=first, done=False
    )
    assert accepted and receiver.active and receiver.snapshot_index == 41

    accepted, result = feed(receiver, new, index=57, term=7)
    assert accepted
    assert result is not None
    assert result.last_included_index == 57
    assert result.state == {"x": 2}
    assert not receiver.active  # transfer closed after completion


def test_receiver_rejects_chunks_for_the_wrong_term():
    snap = make_snapshot()
    receiver = SnapshotReceiver()
    payload = snap.to_bytes()
    chunk = chunk_bytes(payload, 16)[0]
    accepted, _ = receiver.offer(
        snapshot_index=41, snapshot_term=6, offset=0, data=chunk, done=False
    )
    assert accepted
    # Same snapshot index, different term: not our transfer.
    accepted, result = receiver.offer(
        snapshot_index=41, snapshot_term=5, offset=16, data=chunk, done=False
    )
    assert not accepted and result is None


def test_receiver_rejects_a_snapshot_whose_metadata_disagrees():
    """If the reassembled payload's own index/term do not match the
    transfer's, the receiver must refuse it rather than install a
    snapshot under the wrong boundary."""
    snap = make_snapshot()  # index 41, term 6 inside the payload
    receiver = SnapshotReceiver()
    payload = snap.to_bytes()
    chunks = chunk_bytes(payload, 16)
    accepted, result = True, None
    for i, chunk in enumerate(chunks):
        accepted, result = receiver.offer(
            snapshot_index=42,  # transfer claims 42; payload says 41
            snapshot_term=6,
            offset=i * 16,
            data=chunk,
            done=(i == len(chunks) - 1),
        )
    assert not accepted and result is None
    assert not receiver.active


def test_receiver_reports_received_offset_for_resync():
    snap = make_snapshot()
    receiver = SnapshotReceiver()
    payload = snap.to_bytes()
    chunks = chunk_bytes(payload, 16)
    accepted, _ = receiver.offer(
        snapshot_index=41, snapshot_term=6, offset=0, data=chunks[0], done=False
    )
    assert accepted and receiver.received == 16
    # A gap chunk is refused and the buffered prefix is untouched.
    accepted, _ = receiver.offer(
        snapshot_index=41, snapshot_term=6, offset=48, data=chunks[3], done=False
    )
    assert not accepted and receiver.received == 16


def test_receiver_reset_clears_partial_transfer():
    receiver = SnapshotReceiver()
    snap = make_snapshot()
    chunk = chunk_bytes(snap.to_bytes(), 16)[0]
    receiver.offer(snapshot_index=41, snapshot_term=6, offset=0, data=chunk, done=False)
    receiver.reset()
    assert not receiver.active and receiver.received == 0 and receiver.snapshot_index == -1
    # After a reset, the same transfer can start cleanly from offset 0.
    accepted, result = feed(receiver, snap, index=41, term=6)
    assert accepted and result is not None and result.state == snap.state
