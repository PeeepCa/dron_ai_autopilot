"""Camera frames as JPEG chunks over UDP."""

import struct
from typing import NamedTuple

HEADER = struct.Struct("<IHHIIQ")
MAX_PAYLOAD = 1400
MAX_PENDING = 8


class Frame(NamedTuple):
    frame_id: int
    sim_time_ns: int
    jpeg: bytes


def split_frame(jpeg, frame_id, sim_time_ns):
    """Return the packets that carry one JPEG."""
    parts = [jpeg[i : i + MAX_PAYLOAD] for i in range(0, len(jpeg), MAX_PAYLOAD)]
    return [
        HEADER.pack(frame_id, i, len(parts), len(jpeg), len(part), sim_time_ns) + part
        for i, part in enumerate(parts)
    ]


class Reassembler:
    """Join packets into frames and count received, lost and malformed."""

    def __init__(self):
        self.received = self.lost = self.malformed = 0
        self._pending = {}  # frame_id -> (total_chunks, jpeg_size, {chunk_id: payload})
        self._first = None
        self._newest = None

    def add(self, packet):
        """Take one packet; return the Frame it completes, else None."""
        if len(packet) < HEADER.size:
            self.malformed += 1
            return None
        frame_id, chunk_id, total, jpeg_size, size, sim_time_ns = HEADER.unpack_from(packet)
        payload = packet[HEADER.size :]
        if size != len(payload) or chunk_id >= total or size > jpeg_size:
            self.malformed += 1
            return None
        if self._newest is not None and frame_id <= self._newest:
            return None
        entry = self._pending.setdefault(frame_id, (total, jpeg_size, {}))
        if entry[:2] != (total, jpeg_size):
            self.malformed += 1
            return None
        self._first = frame_id if self._first is None else min(self._first, frame_id)
        chunks = entry[2]
        chunks[chunk_id] = payload
        if len(chunks) < total:
            if len(self._pending) > MAX_PENDING:
                del self._pending[min(self._pending)]
            return None
        del self._pending[frame_id]
        jpeg = b"".join(chunks[i] for i in range(total))
        if len(jpeg) != jpeg_size:
            self.malformed += 1
            return None
        previous = self._first - 1 if self._newest is None else self._newest
        self.lost += frame_id - previous - 1
        self.received += 1
        self._newest = frame_id
        self._pending = {k: v for k, v in self._pending.items() if k > frame_id}
        return Frame(frame_id, sim_time_ns, jpeg)
