"""Snapshot / log-store serialization security.

Snapshot bytes are reassembled from InstallSnapshot RPC chunks — they
are network input.  The pre-v2 format used pickle.loads on those bytes,
which is arbitrary code execution for anyone who can craft a chunk
stream.  These tests pin the replacement contract: a deterministic
tagged-JSON codec (format v2) that rejects pickle payloads, malformed
payloads, and wrong versions with ValueError and no side effects, and
round-trips every value shape RaftLab stores.
"""

from __future__ import annotations

import os
import pickle

import pytest

from raftlab import LogEntry, set_command
from raftlab.config import Config, JointConfig
from raftlab.logstore import SegmentedLogStore
from raftlab.snapshot import Snapshot


class _Exploit:
    """Pickle payload whose unpickling would create a marker file."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


def test_pickle_exploit_payload_is_rejected_without_side_effect(tmp_path):
    marker = tmp_path / "pwned"
    payload = pickle.dumps(_Exploit(str(marker)))
    with pytest.raises(ValueError):
        Snapshot.from_bytes(payload)
    assert not marker.exists()


def test_plain_pickle_payload_is_rejected():
    payload = pickle.dumps({"version": 2, "state": {}})
    with pytest.raises(ValueError):
        Snapshot.from_bytes(payload)


@pytest.mark.parametrize("bad", [
    b"",
    b"not json at all",
    b'{"version": 2, "state": ',          # truncated JSON
    b'{"version": 1}',                     # legacy pickle-era version tag
    b'{"version": 999}',                   # future version
    b'[1, 2, 3]',                          # not an object
    b'{"version": 2}',                     # missing fields
])
def test_malformed_and_wrong_version_payloads_raise_value_error(bad):
    with pytest.raises(ValueError):
        Snapshot.from_bytes(bad)


def rich_snapshot() -> Snapshot:
    return Snapshot(
        state={"k": "v", "n": 3, "items": [1, "two", (3, 4)], "flag": True},
        last_included_index=5,
        last_included_term=2,
        config=JointConfig(frozenset({0, 1, 2}), frozenset({2, 3, 4}),
                           frozenset({5})),
        history={
            4: LogEntry(1, set_command("a", 1)),
            5: LogEntry(2, set_command("b", (1, 2))),
        },
        session_table={"c1": {"seq": 7, "result": "ok"}},
        session_results={("c1", 7): "ok", ("c2", 0): [1, 2]},
    )


def test_round_trip_all_value_shapes():
    snap = rich_snapshot()
    restored = Snapshot.from_bytes(snap.to_bytes())
    assert restored == snap
    assert restored.history[5].command["value"] == (1, 2)  # tuple survives
    assert restored.session_results[("c1", 7)] == "ok"     # tuple key survives
    assert isinstance(restored.config, JointConfig)
    assert restored.config.learners == frozenset({5})


def test_serialization_is_deterministic():
    snap = rich_snapshot()
    assert snap.to_bytes() == snap.to_bytes()
    # An independently built but equal snapshot encodes identically,
    # even with different dict insertion order.
    twin = rich_snapshot()
    twin.state = dict(reversed(list(twin.state.items())))
    assert twin.to_bytes() == snap.to_bytes()


def test_logstore_rejects_pickle_framed_records(tmp_path):
    # A segment file framed exactly like the store's own records
    # (length | payload | crc32) but with a pickle payload must not be
    # unpickled on recovery: the store treats it as corruption and the
    # log ends before it (here: empty).
    import struct
    import zlib

    payload = pickle.dumps({"term": 1, "command": set_command("x", 1)})
    record = struct.pack(">I", len(payload)) + payload + struct.pack(
        ">I", zlib.crc32(payload)
    )
    (tmp_path / "seg-00000000.log").write_bytes(record)
    store = SegmentedLogStore(tmp_path)
    assert len(store) == 0


def test_logstore_round_trip_uses_json_codec(tmp_path):
    store = SegmentedLogStore(tmp_path)
    entry = LogEntry(3, set_command("k", ("tuple", 1)))
    store.append(entry)
    del store
    reopened = SegmentedLogStore(tmp_path)
    assert reopened.entry_at(0) == entry
    # The on-disk payload is JSON text, not a pickle stream.
    raw = next(tmp_path.glob("seg-*.log")).read_bytes()
    assert b"RLJ1:" in raw and b'"op"' in raw
