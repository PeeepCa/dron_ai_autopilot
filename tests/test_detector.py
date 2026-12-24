import base64
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot import camera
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


def scored(maps, gates, rng):
    """Raw channels with each corner's peak probability drawn from 0.90 to 0.99."""
    out = raw(maps)
    for gate in gates:
        for k, (x, y) in enumerate((gate // 4).astype(int)):
            p = rng.uniform(0.9, 0.99)
            out[k, y, x] = np.log(p / (1 - p))
    return out


@pytest.mark.parametrize("near, far", [(5, 15), (10, 20), (5, 10), (8, 13)])
def test_nested_gates_stay_unmixed_whatever_the_score_order(near, far):
    gates = [square((322.0, 181.0), 320 * 1.5 / d) for d in (near, far)]
    maps = encode(*labels(gates))[0]
    rng = np.random.default_rng(0)
    wrong = []
    for trial in range(200):
        found = decode(scored(maps, gates, rng))
        right = all(any(np.abs(d.corners - gate).max() <= 0.1 for d in found) for gate in gates)
        if len(found) != 2 or not right:
            wrong.append(trial)
    assert not wrong, f"{len(wrong)} of 200 score orders decoded wrongly"


def side_view(rng):
    """Corners and centre of a 1.5 m opening 3 to 10 m away, turned up to 57 degrees."""
    opening = 1.5 * np.array([[0, -0.5, -0.5], [0, 0.5, -0.5], [0, 0.5, 0.5], [0, -0.5, 0.5]])
    level = np.array([1.0, 0.0, 0.0, 0.0])
    while True:
        ray = np.array([1.0, rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.3)])
        centre = rng.uniform(3, 10) * ray / np.linalg.norm(ray)
        yaw = np.arctan2(centre[1], centre[0]) + np.radians(rng.uniform(-57, 57))
        points = np.vstack((centre + Rotation.from_euler("z", yaw).apply(opening), centre))
        pixels, depth = camera.project(points, np.zeros(3), level)
        inside = (pixels >= 0) & (pixels < [camera.WIDTH, camera.HEIGHT])
        if (depth > 0).all() and inside.all():
            return pixels[:4], pixels[4]


def test_gates_seen_from_the_side_are_found():
    rng = np.random.default_rng(0)
    missed = []
    for trial in range(500):
        corners, centre = side_view(rng)
        maps = encode(corners[None], np.ones((1, 4), bool), centre[None])[0]
        found = decode(scored(maps, [corners], rng))
        if len(found) != 1 or np.abs(found[0].corners - corners).max() > 0.1:
            missed.append(trial)
    assert not missed, f"{len(missed)} of 500 gates not found"


def test_flat_output_decodes_quickly():
    # Every cell is a peak here. A process of its own, so a slow decoder is cut off.
    code = (
        "import time, numpy as np\n"
        "from autopilot.vision.detector import decode\n"
        "raw = np.zeros((20, 96, 160), np.float32)\n"
        "start = time.perf_counter()\n"
        "decode(raw)\n"
        "print(time.perf_counter() - start)\n"
    )
    try:
        run = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=5, check=True,
            cwd=Path(__file__).resolve().parents[1],
        )
    except subprocess.TimeoutExpired:
        pytest.fail("decode of an all-zero output did not finish within 5 s")
    assert float(run.stdout) < 0.1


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


def fake_onnxruntime(monkeypatch, providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
    """A stand-in module whose session gives twice OpenCV's output, to tell the two apart."""
    module = ModuleType("onnxruntime")
    module.calls = []

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None):
            module.calls.append(("session", path, providers))
            self.net = cv2.dnn.readNetFromONNX(path)

        def get_providers(self):
            return list(providers_got)

        def get_inputs(self):
            return [SimpleNamespace(name="x")]

        def get_outputs(self):
            return [SimpleNamespace(name="y")]

        def run(self, output_names, input_feed, run_options=None):
            assert output_names in (None, ["y"]) and list(input_feed) == ["x"]
            blob = input_feed["x"]
            assert blob.dtype == np.float32 and blob.shape == (1, 3, 384, 640)
            self.net.setInput(blob)
            return [2 * self.net.forward()]

    providers_got = providers
    module.InferenceSession = InferenceSession
    module.preload_dlls = lambda: module.calls.append(("preload",))
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "stub.onnx"
    path.write_bytes(STUB)
    return path


def test_gpu_detector_runs_the_same_file_on_cuda(model, monkeypatch):
    image = painted(square((134.0, 310.0), 64.0), 255)
    expected = Detector(model).raw(image)
    fake = fake_onnxruntime(monkeypatch)
    found = Detector(model, gpu=True).raw(image)
    assert fake.calls == [("preload",), ("session", str(model), ["CUDAExecutionProvider"])]
    assert found.shape == (20, 96, 160)
    np.testing.assert_allclose(found, 2 * expected, atol=1e-5)


def test_gpu_without_the_package_names_the_extra(model, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # importing it now fails
    Detector(model)
    with pytest.raises(RuntimeError, match="--extra gpu"):
        Detector(model, gpu=True)


def test_gpu_session_without_cuda_is_refused(model, monkeypatch):
    fake_onnxruntime(monkeypatch, providers=("CPUExecutionProvider",))
    with pytest.raises(RuntimeError, match="--extra gpu"):
        Detector(model, gpu=True)
