import hashlib

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, WIDTH, draw, project
from autopilot.course import OPENING, OUTER, Gate
from autopilot.vision.scenes import TEST_STYLES, TRAIN_STYLES, scene

ORIGIN = np.zeros(3)
SEEDS = range(200)


@pytest.fixture(scope="module")
def train():
    return [scene(seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def unseen():
    return [scene(seed, test=True) for seed in SEEDS]


def plane(label, attitude, half, t):
    """Pixels of points along the four sides of a square of half-size `half` on the gate."""
    right = np.array([-np.sin(label.yaw), np.cos(label.yaw), 0.0])
    down = np.array([0.0, 0.0, 1.0])
    s = half * np.ones_like(t)
    sides = ((t, -s), (s, t), (t, s), (-s, t))
    points = np.array([label.offset + r * right + d * down
                       for rs, ds in sides for r, d in zip(rs, ds)])
    return project(points, ORIGIN, attitude)[0]


def test_same_seed_gives_the_same_scene():
    for seed, test in ((3, False), (3, True), (11, False)):
        a, b = scene(seed, test=test), scene(seed, test=test)
        assert np.array_equal(a.image, b.image) and np.array_equal(a.attitude, b.attitude)
        assert a.style == b.style and len(a.labels) == len(b.labels)
        for x, y in zip(a.labels, b.labels):
            for name in ("corners", "visible", "center", "offset", "yaw"):
                assert np.array_equal(getattr(x, name), getattr(y, name))


def test_shapes_and_types(train):
    for s in train:
        assert s.image.shape == (HEIGHT, WIDTH, 3) and s.image.dtype == np.uint8
        assert s.attitude.shape == (4,)
        assert np.linalg.norm(s.attitude) == pytest.approx(1)
        for g in s.labels:
            assert g.corners.shape == (4, 2) and g.center.shape == (2,)
            assert g.visible.shape == (4,) and g.visible.dtype == bool
            assert g.offset.shape == (3,) and np.ndim(g.yaw) == 0


def test_training_and_test_scenes_differ(train, unseen):
    assert TRAIN_STYLES and TEST_STYLES and not set(TRAIN_STYLES) & set(TEST_STYLES)
    assert {s.style for s in train} == set(TRAIN_STYLES)
    assert {s.style for s in unseen} == set(TEST_STYLES)
    assert not any(np.allclose(a.attitude, b.attitude) for a, b in zip(train, unseen))


def test_attitudes_and_gates_stay_in_range(train, unseen):
    scenes = train + unseen
    quats = np.array([s.attitude for s in scenes])
    _, pitch, roll = Rotation.from_quat(np.roll(quats, -1, axis=1)).as_euler("ZYX").T
    assert np.abs(roll).max() <= 0.6 and np.abs(roll).max() > 0.5
    assert -0.6 <= pitch.min() < -0.5 and 0.3 < pitch.max() <= 0.4
    counts = [len(s.labels) for s in scenes]
    assert min(counts) == 0 and 3 <= max(counts) <= 4
    distances = [np.linalg.norm(g.offset) for s in scenes for g in s.labels]
    # 30 m level distance plus a little height difference.
    assert 1.5 <= min(distances) < 5 and 20 < max(distances) <= 30.5


def test_labels_equal_camera_project(train, unseen):
    for s in train + unseen:
        for g in s.labels:
            gate = Gate(g.offset, g.yaw)
            pixels, depth = project(gate.corners(OPENING), ORIGIN, s.attitude)
            assert (depth > 0).all()
            np.testing.assert_allclose(g.corners, pixels, atol=1e-3)
            center, _ = project(g.offset[None], ORIGIN, s.attitude)
            np.testing.assert_allclose(g.center, center[0], atol=1e-3)


def test_corners_are_named_from_the_cameras_side(train, unseen):
    for s in train + unseen:
        for g in s.labels:
            # Vision yaw points away from the camera, whichever way the course goes.
            assert g.offset[:2] @ (np.cos(g.yaw), np.sin(g.yaw)) > 0
            # Top-left, top-right, bottom-right is clockwise in the image.
            (ax, ay), (bx, by) = np.diff(g.corners[:3], axis=0)
            assert ax * by - ay * bx >= 0


def test_out_of_image_and_hidden_corners_are_not_visible(train, unseen):
    outside, hidden, open_flags = [], [], []
    for s in train + unseen:
        bars = []
        for g in s.labels:
            gate = Gate(g.offset, g.yaw)
            pixels, depth = project(
                np.vstack((gate.corners(OUTER), gate.corners(OPENING))), ORIGIN, s.attitude)
            quads = [pixels[[i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4]].astype(np.float32)
                     for i in range(4)] if (depth > 0.1).all() else []
            bars.append((np.linalg.norm(g.offset), quads))
        for g in s.labels:
            nearer = [q for d, quads in bars if d < np.linalg.norm(g.offset) for q in quads]
            for (u, v), visible in zip(g.corners, g.visible):
                if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
                    outside.append(visible)
                    continue
                depth = max((cv2.pointPolygonTest(q, (float(u), float(v)), True)
                             for q in nearer), default=-1e9)
                if depth > 3:
                    hidden.append(visible)
                elif depth < -4 and 5 < u < WIDTH - 5 and 5 < v < HEIGHT - 5:
                    open_flags.append(visible)
    assert outside and not any(outside)
    assert hidden and not any(hidden)
    # Not exactly all: a gate reaching behind the camera has no label but can still hide.
    assert np.mean(open_flags) > 0.98


def test_the_image_shows_the_labelled_gates(train, unseen):
    """Colour jumps across the labelled opening edge, far less across the middle of a bar."""
    t = np.linspace(-0.5, 0.5, 15)
    edge, inside = [], []
    for s in train + unseen:
        image = s.image.astype(float)

        def colors(g, half):
            u, v = np.round(plane(g, s.attitude, half, t)).astype(int).T
            keep = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
            return image[v.clip(0, HEIGHT - 1), u.clip(0, WIDTH - 1)], keep

        for g in s.labels:
            if not g.visible.all() or cv2.contourArea(g.corners.astype(np.float32)) < 60**2:
                continue
            for pair, out in (((0.65, 0.85), edge), ((0.95, 1.15), inside)):
                (a, ka), (b, kb) = colors(g, pair[0]), colors(g, pair[1])
                out.extend(np.abs(a - b).sum(axis=1)[ka & kb])
    assert len(edge) > 1000
    assert np.median(edge) > 2 * np.median(inside)


def test_draw_is_unchanged():
    gates = (Gate(np.array([6.0, 1.0, 0.3]), 0.4), Gate(np.array([14.0, -2.0, -0.5]), -0.3),
             Gate(np.array([0.3, -1.05, 0.0]), 0.0))
    attitude = np.array([0.98, 0.1, -0.05, 0.15])
    image = draw(gates, ORIGIN, attitude / np.linalg.norm(attitude))
    assert hashlib.sha256(image.tobytes()).hexdigest() == (
        "1b33c8179f61539aab0005df9ce0033124ba0dc863318c1de27c4790720beede")
