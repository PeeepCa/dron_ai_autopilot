import random
import struct

import pytest

from autopilot.dcl.vision import Reassembler, split_frame

HEADER = struct.Struct("<IHHIIQ")


def jpeg(seed, size=3000):
    return random.Random(seed).randbytes(size)


def feed(reassembler, packets):
    """Add the packets and return the completed frames."""
    return [frame for p in packets if (frame := reassembler.add(p)) is not None]


def counts(reassembler):
    return reassembler.received, reassembler.lost, reassembler.malformed


@pytest.mark.parametrize("size", [1, 1400, 1401, 3000])
def test_split_header_and_payload(size):
    data = jpeg(0, size)
    packets = split_frame(data, 7, 123_456_789_012)
    payloads = []
    for i, packet in enumerate(packets):
        payload = packet[HEADER.size :]
        assert len(payload) <= 1400
        assert HEADER.unpack(packet[: HEADER.size]) == (
            7, i, len(packets), size, len(payload), 123_456_789_012
        )
        payloads.append(payload)
    assert b"".join(payloads) == data


def test_out_of_order_and_duplicate_chunks():
    data = jpeg(1)
    packets = split_frame(data, 4, 5000)
    r = Reassembler()
    frames = feed(r, [packets[-1], packets[-1], *packets[-2::-1], packets[0]])
    assert [(f.frame_id, f.sim_time_ns, f.jpeg) for f in frames] == [(4, 5000, data)]
    assert counts(r) == (1, 0, 0)


def test_one_dropped_chunk_is_one_lost_frame():
    r = Reassembler()
    first, second, third, fourth = (split_frame(jpeg(i), i, i) for i in range(1, 5))
    feed(r, first)
    feed(r, second[:1] + second[2:])
    assert r.lost == 0
    assert [f.frame_id for f in feed(r, third)] == [3]
    assert r.lost == 1
    assert feed(r, [second[1]]) == []
    feed(r, fourth)
    assert counts(r) == (3, 1, 0)


def test_frame_id_gaps_after_the_first_frame():
    r = Reassembler()
    feed(r, split_frame(jpeg(0), 100, 0))
    assert r.lost == 0
    feed(r, split_frame(jpeg(1), 103, 1))
    assert r.lost == 2
    assert feed(r, split_frame(jpeg(2), 101, 2)) == []
    assert counts(r) == (2, 2, 0)


def test_older_frame_completing_first_is_not_lost():
    r = Reassembler()
    old = split_frame(jpeg(1), 1, 1)
    new = split_frame(jpeg(2), 2, 2)
    frames = feed(r, old[:1] + new[:1] + old[1:] + new[1:])
    assert [f.frame_id for f in frames] == [1, 2]
    assert counts(r) == (2, 0, 0)


def test_malformed_packets_are_counted_and_rejected():
    data = jpeg(1, 100)
    (good,) = split_frame(data, 1, 1)
    payload = good[HEADER.size :]
    bad = [
        b"",
        good[: HEADER.size - 1],
        good[:-1],
        good + b"x",
        HEADER.pack(1, 0, 0, 100, 100, 1) + payload,
        HEADER.pack(1, 1, 1, 100, 100, 1) + payload,
        HEADER.pack(1, 0, 1, 99, 100, 1) + payload,
    ]
    r = Reassembler()
    assert feed(r, bad) == []
    assert counts(r) == (0, 0, len(bad))
    assert [f.jpeg for f in feed(r, [good])] == [data]
    assert counts(r) == (1, 0, len(bad))
