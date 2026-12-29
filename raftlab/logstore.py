"""Segmented on-disk storage for the Raft log.

RaftLab's nodes keep the log in memory (with snapshots for compaction);
this module is the durable counterpart: the same entries, written to a
directory of segment files so a node's log can survive a process crash
and be replayed on restart.

Design:

* **Framing** — each record is ``length | payload | crc32`` where the
  payload carries a format marker plus the entry encoded with the
  deterministic tagged-JSON codec (:mod:`raftlab.raft_types`) that the
  snapshot module uses.  Pickle is used nowhere: snapshot bytes cross
  the network, so their codec must be safe on untrusted input, and the
  on-disk store shares that codec rather than keeping a second,
  unsafe one alive for local files.
* **Segments** — records append to the current segment; once it would
  exceed ``max_segment_bytes`` a new segment file starts.  Segment
  files are named by the absolute index of their first entry, so the
  directory listing alone shows the log's shape.
* **Crash recovery** — opening a store rescans its segments.  A torn
  final record (a crash mid-append: short length, short payload, or a
  CRC mismatch) truncates the log at the last good record, exactly the
  semantics a Raft restart needs — the entry was never acknowledged.
  Corruption *before* the tail likewise ends the log there; entries
  after a corrupt record are never trusted.
* **Compaction** — :meth:`SegmentedLogStore.truncate_prefix` drops the
  entries a snapshot has subsumed and deletes segment files they fully
  cover.  A partially covered segment keeps its file (its dead prefix
  is skipped by the index) — reclamation is coarse by design.

The index is an in-memory list of ``(segment, offset, length)`` per
entry, rebuilt on open: random access is O(1) and the memory cost is
linear in the number of *stored* entries, which compaction bounds.
"""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path
from typing import Optional

from .raft_types import LogEntry, dumps_value, loads_value

_HEADER = struct.Struct(">I")
_CRC = struct.Struct(">I")
# Format marker at the start of every record payload: records without
# it (e.g. the pre-v2 pickle framing) are rejected, never unpickled.
_FORMAT_MARKER = b"RLJ1:"


def _encode_payload(entry: LogEntry) -> bytes:
    return _FORMAT_MARKER + dumps_value(
        {"term": entry.term, "command": entry.command}
    )


def _decode_payload(payload: bytes) -> LogEntry:
    if not payload.startswith(_FORMAT_MARKER):
        raise ValueError("log record has no RaftLab JSON format marker")
    record = loads_value(payload[len(_FORMAT_MARKER):])
    if not isinstance(record, dict):
        raise ValueError("log record is not an object")
    return LogEntry(term=int(record["term"]), command=record["command"])


def _encode(entry: LogEntry) -> bytes:
    payload = _encode_payload(entry)
    return _HEADER.pack(len(payload)) + payload + _CRC.pack(zlib.crc32(payload))


class _Segment:
    __slots__ = ("path", "first_index", "count", "size")

    def __init__(self, path: Path, first_index: int) -> None:
        self.path = path
        self.first_index = first_index
        self.count = 0
        self.size = 0


class SegmentedLogStore:
    """A Raft log persisted as a directory of segment files.

    Absolute indexes match RaftLab's log indexing: the first entry
    ever appended has index 0, and :meth:`entry_at` takes the same
    absolute index a node would use.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        max_segment_bytes: int = 1 << 20,
        fsync: bool = False,
    ) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._max_segment_bytes = max_segment_bytes
        self._fsync = fsync
        self._segments: list[_Segment] = []
        self._index: list[tuple[int, int, int]] = []  # (segment, offset, length)
        self._base_index = 0
        self._recover()

    # ------------------------------------------------------------ recovery
    def _recover(self) -> None:
        files = sorted(self._dir.glob("seg-*.log"))
        expected_first: Optional[int] = None
        for path in files:
            first = int(path.name[4:-4])
            if expected_first is not None and first != expected_first:
                break  # a gap: trust nothing past it
            seg = _Segment(path, first)
            good_end = self._scan_segment(seg)
            if seg.count == 0 and not self._segments:
                self._base_index = first
            if good_end < path.stat().st_size:
                # Torn/corrupt tail: cut the file back to the last
                # good record and stop — later segments (there should
                # be none) are unreachable history.
                with open(path, "r+b") as fh:
                    fh.truncate(good_end)
                seg.size = good_end
                self._segments.append(seg)
                break
            seg.size = good_end
            self._segments.append(seg)
            expected_first = first + seg.count
        if self._segments:
            self._base_index = self._segments[0].first_index
            # Entries dropped by truncate_prefix before a crash are
            # still framed in the first segment; the index skip below
            # is handled by _scan_segment via the persisted sidecar.
            self._load_base()
        elif self._base_path().exists():
            # Everything was truncated away before the crash; the
            # sidecar alone remembers where the log resumes.
            self._base_index = int(self._base_path().read_text().strip())
        self._next_index = self._base_index + len(self._index)

    def _scan_segment(self, seg: _Segment) -> int:
        """Index every good record in ``seg``; return the good length."""
        data = seg.path.read_bytes() if seg.path.exists() else b""
        offset = 0
        local = 0
        while offset < len(data):
            if offset + _HEADER.size + _CRC.size > len(data):
                break
            (length,) = _HEADER.unpack_from(data, offset)
            end = offset + _HEADER.size + length + _CRC.size
            if end > len(data):
                break
            payload = data[offset + _HEADER.size : offset + _HEADER.size + length]
            (crc,) = _CRC.unpack_from(data, offset + _HEADER.size + length)
            if zlib.crc32(payload) != crc:
                break
            try:
                _decode_payload(payload)
            except Exception:
                break  # undecodable record: treat like corruption, end log here
            self._index.append((len(self._segments), offset, end - offset))
            seg.count += 1
            local += 1
            offset = end
        return offset

    # The base index after truncate_prefix is not derivable from the
    # segment files alone (the first segment still frames the dropped
    # entries), so it is persisted in a tiny sidecar file.
    def _base_path(self) -> Path:
        return self._dir / "BASE"

    def _load_base(self) -> None:
        path = self._base_path()
        if not path.exists():
            return
        base = int(path.read_text().strip())
        drop = base - self._segments[0].first_index
        if drop > 0:
            del self._index[:drop]
            self._base_index = base

    def _save_base(self) -> None:
        self._base_path().write_text(str(self._base_index))

    # ------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self._index)

    @property
    def base_index(self) -> int:
        """Absolute index of the first stored entry."""
        return self._base_index

    @property
    def last_index(self) -> int:
        """Absolute index of the last stored entry (-1 when empty)."""
        return self._base_index + len(self._index) - 1

    @property
    def segment_count(self) -> int:
        return len(self._segments)

    def entry_at(self, index: int) -> LogEntry:
        if index < self._base_index or index > self.last_index:
            raise IndexError(
                f"log index {index} outside [{self._base_index}, {self.last_index}]"
            )
        seg_no, offset, length = self._index[index - self._base_index]
        seg = self._segments[seg_no]
        with open(seg.path, "rb") as fh:
            fh.seek(offset)
            raw = fh.read(length)
        payload = raw[_HEADER.size : _HEADER.size + _HEADER.unpack_from(raw, 0)[0]]
        return _decode_payload(payload)

    def entries_from(self, index: int) -> list[LogEntry]:
        return [self.entry_at(i) for i in range(max(index, self._base_index), self.last_index + 1)]

    # ------------------------------------------------------------ mutation
    def _open_segment(self, first_index: int) -> _Segment:
        seg = _Segment(self._dir / f"seg-{first_index:08d}.log", first_index)
        seg.path.touch()
        self._segments.append(seg)
        return seg

    def append(self, entry: LogEntry) -> int:
        """Append ``entry``; returns its absolute index."""
        record = _encode(entry)
        if not self._segments:
            seg = self._open_segment(self._base_index)
        else:
            seg = self._segments[-1]
            if seg.count > 0 and seg.size + len(record) > self._max_segment_bytes:
                seg = self._open_segment(self._next_index)
        offset = seg.size
        with open(seg.path, "ab") as fh:
            fh.write(record)
            if self._fsync:
                fh.flush()
                os.fsync(fh.fileno())
        seg.size += len(record)
        seg.count += 1
        self._index.append((len(self._segments) - 1, offset, len(record)))
        index = self._next_index
        self._next_index += 1
        return index

    def extend(self, entries: list[LogEntry]) -> None:
        for entry in entries:
            self.append(entry)

    def truncate_suffix(self, from_index: int) -> None:
        """Drop every entry at ``from_index`` or later (Raft §5.3).

        Used when a follower's log conflicts with the leader's: the
        uncommitted suffix is replaced by the leader's entries.
        """
        if from_index > self.last_index + 1:
            raise IndexError("truncate_suffix beyond end of log")
        if from_index <= self._base_index:
            # Everything goes; the base moves to the truncation point.
            for seg in self._segments:
                seg.path.unlink(missing_ok=True)
            self._segments = []
            self._index = []
            self._base_index = from_index
            self._next_index = from_index
            self._save_base()
            return
        keep = from_index - self._base_index
        dropped = self._index[keep:]
        del self._index[keep:]
        self._next_index = from_index
        if not dropped:
            return
        # The first dropped entry's segment is the boundary: cut its
        # file at that entry's offset.  Every later segment is dropped
        # whole.
        boundary_no, boundary_offset, _ = dropped[0]
        boundary = self._segments[boundary_no]
        with open(boundary.path, "r+b") as fh:
            fh.truncate(boundary_offset)
        boundary.size = boundary_offset
        boundary.count = sum(1 for s, _, _ in self._index if s == boundary_no)
        for seg in self._segments[boundary_no + 1 :]:
            seg.path.unlink(missing_ok=True)
        del self._segments[boundary_no + 1 :]
        if boundary.count == 0:
            boundary.path.unlink(missing_ok=True)
            del self._segments[boundary_no]

    def truncate_prefix(self, upto_index: int) -> None:
        """Drop every entry at ``upto_index`` or earlier (compaction).

        Mirrors snapshotting: the entries are subsumed by a snapshot at
        ``upto_index`` and will never be read again.
        """
        if upto_index < self._base_index:
            return
        if upto_index > self.last_index:
            raise IndexError("truncate_prefix beyond end of log")
        drop = upto_index - self._base_index + 1
        del self._index[:drop]
        self._base_index = upto_index + 1
        self._save_base()
        # Re-anchor the index on the surviving segments and delete the
        # files that are now fully covered.
        surviving: list[_Segment] = []
        remap: dict[int, int] = {}
        for old_no, seg in enumerate(self._segments):
            seg_last = seg.first_index + seg.count - 1
            if seg_last < self._base_index:
                seg.path.unlink(missing_ok=True)
            else:
                remap[old_no] = len(surviving)
                surviving.append(seg)
        self._segments = surviving
        self._index = [(remap[s], off, ln) for s, off, ln in self._index]
        if self._segments:
            self._segments[0].first_index = min(
                self._segments[0].first_index, self._base_index
            )
