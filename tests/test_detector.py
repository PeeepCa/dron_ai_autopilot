import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from autopilot.vision import detector
from autopilot.vision.detector import Detector, decode, encode

# ONNX opset 12, input 1x3x384x640, output 1x20x96x160: 4x4 average pooling, then a 1x1
# convolution. With pixels scaled to 0..1 in B, G, R order, a bright blue block is a
# top-left corner, green top-right, red bottom-right and white bottom-left; the
# corner-to-centre vectors are those of a 64 px square.
STUB = base64.b64decode(
    "CAc6igQKPAoBeBIBcCILQXZlcmFnZVBvb2wqFQoMa2VybmVsX3NoYXBlQARABKABByoQCgdzdHJpZGVzQARABKABBwop"
    "CgFwCgF3CgFiEgF5IgRDb252KhUKDGtlcm5lbF9zaGFwZUABQAGgAQcSBHN0dWIqgAIIFAgDCAEIARABQgF3SvABAACg"
    "QQAAoMEAAKDBAACgwQAAoEEAAKDBAACgwQAAoMEAAKBBAACgQQAAoEEAAKBBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKlkIFBABQgFiSlAAACDBAAAgwQAAIMEAAEjCAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/AAAAPwAAAL8AAAA/AAAAvwAAAL8AAAA/AAAAv1odCgF4EhgKFggBEhIKAggB"
    "CgIIAwoDCIADCgMIgAViHAoBeRIXChUIARIRCgIIAQoCCBQKAghgCgMIoAFCBAoAEAw="
)

# Corner offsets of a unit square in label order: TL, TR, BR, BL.
SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])


def square(centre, side, roll=0.0):
    c, s = np.cos(roll), np.sin(roll)
    return centre + side * SQUARE @ np.array([[c, s], [-s, c]])


def labels(gates, visible=None):
    corners = np.array(gates, float).reshape(-1, 4, 2)
    if visible is None:
        visible = np.ones(corners.shape[:2], bool)
    return corners, visible, corners.mean(axis=1)


def raw(maps):
    """Network channels that stand for the training maps: heatmaps become logits."""
    out = np.array(maps, np.float32)
    p = np.clip(out[:4], 1e-4, 1 - 1e-4)
    out[:4] = np.log(p / (1 - p))
    return out


def round_trip(gates, visible=None):
    return decode(raw(encode(*labels(gates, visible))[0]))


def assert_gates(found, gates, tolerance=0.1):
    assert len(found) == len(gates)
    for detection in found:
        assert detection.corners.shape == (4, 2)
        assert 0 <= detection.score <= 1
    for gate in gates:
        errors = [np.abs(d.corners - gate).max() for d in found]
        assert min(errors) <= tolerance


def test_encode_maps_and_mask():
    corners = square((301.0, 170.0), 90.0, 0.2)
    centre = np.array([303.0, 168.0])
    visible = np.array([[True, True, True, False]])
    maps, mask = encode(corners[None], visible, centre[None])

    assert maps.shape == (20, 96, 160)
    assert mask.shape == (4, 96, 160)
    for k in range(3):
        u, v = corners[k]
        x, y = int(u // 4), int(v // 4)
        row, column = np.unravel_index(maps[k].argmax(), maps[k].shape)
        assert abs(column - x) <= 1 and abs(row - y) <= 1
        assert mask[k, y, x] == 1
        assert maps[12 + 2 * k:14 + 2 * k, y, x] == pytest.approx((centre - corners[k]) / 64, abs=1e-5)
    assert not maps[3].any() and not mask[3].any()


def test_random_gates_survive_encode_and_decode():
    rng = np.random.default_rng(0)
    cells = [(x, y) for x in (110, 320, 530) for y in (95, 265)]
    for _ in range(30):
        gates = [
            square(np.add(cells[i], rng.uniform(-8, 8, 2)), rng.uniform(14, 105), rng.uniform(-0.6, 0.6))
            + rng.uniform(-1.5, 1.5, (4, 2))
            for i in rng.choice(len(cells), rng.integers(1, 5), replace=False)
        ]
        assert_gates(round_trip(gates), gates)


def test_corners_next_to_the_image_edges():
    gates = [np.array([[2.0, 2.0], [637.0, 3.0], [636.0, 357.0], [3.0, 356.0]])]
    assert_gates(round_trip(gates), gates)


@pytest.mark.parametrize("near, far", [(5, 15), (10, 20)])
def test_far_gate_centred_inside_a_near_one(near, far):
    # A 1.5 m opening seen with a focal length of 320 px.
    gates = [square((322.0, 181.0), 320 * 1.5 / d) for d in (near, far)]
    assert_gates(round_trip(gates), gates)


def test_two_gates_side_by_side():
    gates = [square((250.0, 180.0), 96.0), square((390.0, 180.0), 96.0)]
    assert_gates(round_trip(gates), gates)


def test_three_visible_corners_give_nothing():
    gate = square((320.0, 180.0), 100.0)
    for hidden in range(4):
        visible = np.ones((1, 4), bool)
        visible[0, hidden] = False
        assert round_trip([gate], visible) == []


def test_invisible_corners_outside_the_image_are_left_out():
    whole = square((150.0, 180.0), 80.0)
    cut = square((630.0, 350.0), 120.0)
    visible = np.array([[True] * 4, [True, False, False, False]])
    assert_gates(round_trip([whole, cut], visible), [whole])


@pytest.mark.parametrize("corners", [
    square((320.0, 180.0), 100.0)[[1, 0, 2, 3]],  # crossed
    square((320.0, 180.0), 100.0)[[1, 0, 3, 2]],  # mirrored
    np.array([[270.0, 130.0], [370.0, 130.0], [310.0, 170.0], [270.0, 230.0]]),  # not convex
])
def test_wrong_shapes_give_nothing(corners):
    assert round_trip([corners]) == []


def test_no_gates_give_nothing():
    maps, mask = encode(np.zeros((0, 4, 2)), np.zeros((0, 4), bool), np.zeros((0, 2)))
    assert not maps.any() and not mask.any()
    assert decode(raw(maps)) == []


@pytest.fixture
def stub(tmp_path):
    path = tmp_path / "stub.onnx"
    path.write_bytes(STUB)
    return Detector(path)


def painted(gate, level):
    image = np.zeros((360, 640, 3), np.uint8)
    colours = ((level, 0, 0), (0, level, 0), (0, 0, level), (level, level, level))
    for (u, v), colour in zip(gate.astype(int), colours):
        cv2.rectangle(image, (u - 2, v - 2), (u + 1, v + 1), colour, -1)
    return image


def test_detector_runs_an_onnx_file_on_a_frame(stub):
    # Near the bottom, so the padding to 384 rows must not move the pixels.
    gate = square((134.0, 310.0), 64.0)
    assert_gates(stub(painted(gate, 255)), [gate], tolerance=2.5)


def test_detector_scales_pixels_and_finds_nothing_in_an_empty_image(stub):
    assert stub(np.zeros((360, 640, 3), np.uint8)) == []
    assert stub(painted(square((134.0, 310.0), 64.0), 60)) == []


def test_default_model_is_beside_the_package(monkeypatch):
    opened = []
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", opened.append)
    Detector()
    root = Path(detector.__file__).resolve().parents[2]
    assert [Path(p).resolve() for p in opened] == [root / "models" / "gates.onnx"]
