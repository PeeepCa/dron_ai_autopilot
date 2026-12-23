import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, WIDTH, project
from autopilot.course import OPENING, Gate
from autopilot.vision.detector import MODEL, Detector, decode, encode
from autopilot.vision.partial import locate_partial, partial
from autopilot.vision.scenes import scene

ORIGIN = np.zeros(3)
TL, TR, BR, BL = range(4)
# Every set of two neighbouring corners and every set of three.
SETS = ((TL, TR), (TR, BR), (BR, BL), (TL, BL),
        (TL, TR, BR), (TL, TR, BL), (TL, BR, BL), (TR, BR, BL))
# Corner offsets of a unit square in label order.
SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])


def square(centre, side):
    return centre + side * SQUARE


def network_output(gates):
    """Raw channels for gates given as (corners (4, 2), centre (2,), found names)."""
    corners = np.array([g[0] for g in gates], float).reshape(-1, 4, 2)
    centres = np.array([g[1] for g in gates], float).reshape(-1, 2)
    visible = np.array([[k in g[2] for k in range(4)] for g in gates], bool).reshape(-1, 4)
    return logits(encode(corners, visible, centres)[0])


def logits(maps, peak=1.0):
    """Training maps as network channels whose heatmap peaks have probability `peak`."""
    out = np.array(maps, np.float32)
    p = np.clip(out[:4] * peak, 1e-4, 1 - 1e-4)
    out[:4] = np.log(p / (1 - p))
    return out


def assert_partials(found, gates):
    assert len(found) == len(gates)
    left = {tuple(sorted(int(k) for k in names)): (names, points, centre)
            for names, points, centre in found}
    for corners, centre, names in gates:
        matching = [
            f for f in found
            if sorted(int(k) for k in f[0]) == sorted(names)
            and np.abs(f[1] - corners[f[0]]).max() < 0.1
        ]
        assert len(matching) == 1, f"no gate {names} at {centre}: {left}"
        found_names, points, found_centre = matching[0]
        assert found_names.dtype.kind == "i"
        assert points.shape == (len(names), 2)
        assert np.abs(found_centre - centre).max() < 0.5


def views(seed, count):
    """Gates 1.5 to 14 m away with the corners of one of SETS in the image."""
    rng = np.random.default_rng(seed)
    found = []
    while len(found) < count:
        names = np.array(SETS[len(found) % len(SETS)])
        heading, pitch, roll = rng.uniform((-np.pi, -0.4, -0.5), (np.pi, 0.2, 0.5))
        attitude = np.roll(Rotation.from_euler("ZYX", (heading, pitch, roll)).as_quat(), 1)
        distance = rng.uniform(1.5, 14)
        bearing = heading + rng.uniform(-0.8, 0.8)
        rise = rng.uniform(-0.4, 0.4)
        center = distance * np.array([np.cos(rise) * np.cos(bearing),
                                      np.cos(rise) * np.sin(bearing), np.sin(rise)])
        gate = Gate(center, bearing + rng.uniform(-0.8, 0.8))
        pixels, depth = project(np.vstack((gate.corners(OPENING), center)), ORIGIN, attitude)
        inside = ((pixels >= 0) & (pixels < (WIDTH, HEIGHT))).all(axis=1)
        if (depth > 0.3).all() and inside[names].all():
            found.append((gate, attitude, names, pixels[:4], pixels[4]))
    return found


def assert_located(pose, gate):
    assert pose is not None
    offset, yaw = pose
    error = np.linalg.norm(offset - gate.center) / np.linalg.norm(gate.center)
    assert error < 0.05, f"{100 * error:.1f} % of the distance"
    assert np.isfinite(yaw)


def test_exact_corners_and_centre_locate_the_gate():
    yaw_errors = []
    for gate, attitude, names, pixels, centre in views(seed=1, count=400):
        pose = locate_partial(names, pixels[names], centre, attitude)
        assert_located(pose, gate)
        yaw_errors.append(abs((pose[1] - gate.yaw + np.pi) % (2 * np.pi) - np.pi))
    assert np.degrees(np.median(yaw_errors)) < 5


def test_partial_gates_of_the_network_output_are_located():
    for gate, attitude, names, pixels, centre in views(seed=2, count=160):
        raw = network_output([(pixels, centre, names)])
        full = decode(raw)
        assert full == []
        found = partial(raw, full)
        assert_partials(found, [(pixels, centre, names.tolist())])
        assert_located(locate_partial(*found[0], attitude), gate)


@pytest.mark.parametrize("corrupt", ["points", "centre"])
def test_no_finite_pose_gives_none(corrupt):
    _, attitude, names, pixels, centre = views(seed=3, count=1)[0]
    values = {"points": pixels[names].copy(), "centre": centre.copy()}
    values[corrupt][0] = np.nan
    assert locate_partial(names, values["points"], values["centre"], attitude) is None


@pytest.mark.parametrize("first, second", [
    # Side by side: only the predicted centres tell them apart.
    (((250.0, 180.0), 90.0, [TL, TR]), ((420.0, 180.0), 90.0, [BR, BL])),
    (((250.0, 180.0), 90.0, [TL, BL]), ((400.0, 185.0), 90.0, [TR, BR])),
    # One centre: only the predicted sizes tell them apart.
    (((320.0, 180.0), 200.0, [TL, TR]), ((320.0, 180.0), 60.0, [BR, BL])),
    # The same corner names twice.
    (((200.0, 180.0), 120.0, [TL, TR, BR]), ((440.0, 190.0), 70.0, [TL, TR, BR])),
])
def test_corners_of_two_gates_are_not_mixed(first, second):
    gates = [(square(c, side), np.array(c), names) for c, side, names in (first, second)]
    assert_partials(partial(network_output(gates), []), gates)


@pytest.mark.parametrize("names", [[TL], [TL, BR], [TR, BL]])
def test_one_corner_or_two_diagonal_ones_are_no_gate(names):
    gate = (square((320.0, 180.0), 100.0), (320.0, 180.0), names)
    assert partial(network_output([gate]), []) == []


@pytest.mark.parametrize("peak, count", [(0.55, 0), (0.65, 1)])
def test_only_peaks_of_at_least_0_6_are_used(peak, count):
    visible = np.array([[True, True, False, False]])
    maps = encode(square((320.0, 180.0), 100.0)[None], visible, np.array([[320.0, 180.0]]))[0]
    assert len(partial(logits(maps, peak), [])) == count


def test_corners_of_a_full_detection_are_not_reused():
    whole = (square((180.0, 180.0), 100.0), (180.0, 180.0), [TL, TR, BR, BL])
    cut = (square((450.0, 170.0), 140.0), (450.0, 170.0), [TL, BL])
    raw = network_output([whole])
    assert len(decode(raw)) == 1
    assert partial(raw, decode(raw)) == []
    raw = network_output([whole, cut])
    assert len(decode(raw)) == 1
    assert_partials(partial(raw, decode(raw)), [(cut[0], np.array(cut[1]), cut[2])])


@pytest.fixture(scope="module")
def committed():
    return Detector(MODEL)


def test_call_is_the_decoded_raw_output(committed):
    image = next(s for s in (scene(seed, test=True) for seed in range(100))
                 if committed(s.image)).image
    raw = committed.raw(image)
    assert raw.shape == (20, 96, 160)
    decoded, called = decode(raw), committed(image)
    assert len(decoded) == len(called)
    for a, b in zip(decoded, called):
        assert np.array_equal(a.corners, b.corners) and a.score == b.score


def test_committed_model_sees_few_partial_gates_on_empty_backgrounds(committed):
    count = images = seed = 0
    while images < 80:
        view = scene(seed, test=True)
        seed += 1
        if view.labels:
            continue
        images += 1
        raw = committed.raw(view.image)
        count += len(partial(raw, decode(raw)))
    assert count <= 2
