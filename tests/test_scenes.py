import hashlib

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, WIDTH, bar_outlines, draw, project
from autopilot.course import OPENING, OUTER, Gate
from autopilot.vision import scenes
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
    assert {s.style for s in train} == set(TRAIN_STYLES) | {"red"}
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


@pytest.fixture(scope="module")
def red():
    return [scene(seed, test=True, look="red") for seed in range(60)]


def test_a_quarter_of_the_training_scenes_has_the_red_look(train):
    assert 0.15 < np.mean([s.style == "red" for s in train]) < 0.35


def test_test_scenes_of_the_red_look(red):
    assert all(s.style == "red" for s in red)
    for seed in (0, 7):
        again = scene(seed, test=True, look="red")
        assert np.array_equal(again.image, red[seed].image)
        assert np.array_equal(again.attitude, red[seed].attitude)
    assert not np.array_equal(red[0].image, red[1].image)
    greys = [np.median(cv2.cvtColor(s.image, cv2.COLOR_BGR2GRAY)) for s in red]
    assert np.median(greys) < 80


def test_no_look_is_the_default():
    a, b = scene(3, test=True), scene(3, test=True, look=None)
    assert a.style == b.style and np.array_equal(a.image, b.image)


@pytest.mark.parametrize("test", (False, True))
def test_an_unknown_look_is_refused(test):
    with pytest.raises(ValueError):
        scene(0, test=test, look="blue")


def test_red_scenes_keep_the_meaning_of_the_labels(red):
    middle = (OPENING + OUTER) / 4
    t = np.linspace(-middle, middle, 25)
    reds = []
    for s in red:
        for g in s.labels:
            gate = Gate(g.offset, g.yaw)
            np.testing.assert_allclose(
                g.corners, project(gate.corners(OPENING), ORIGIN, s.attitude)[0], atol=1e-3)
            np.testing.assert_allclose(
                g.center, project(g.offset[None], ORIGIN, s.attitude)[0][0], atol=1e-3)
            if not g.visible.all() or cv2.contourArea(g.corners.astype(np.float32)) < 60**2:
                continue
            u, v = np.round(plane(g, s.attitude, middle, t)).astype(int).T
            keep = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
            b, green, r = s.image[v[keep], u[keep]].astype(int).T
            reds.extend(r - np.maximum(b, green) > 20)
    assert len(reds) > 500
    assert np.mean(reds) > 0.5


PLAIN = 90
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])


def ahead(distance, side=0.0, yaw=0.0):
    """A gate in the middle height of a level drone's image."""
    return Gate(np.array([distance, side, -distance * np.tan(np.radians(20))]), yaw)


def red_gate(gate, attitude=LEVEL, seed=0):
    image = np.full((HEIGHT, WIDTH, 3), PLAIN, np.uint8)
    drawn = scenes.red_gate(image, gate, ORIGIN, attitude, np.random.default_rng(seed))
    return image if drawn is None else drawn


def bar_mask(gate, attitude=LEVEL):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for polygon in bar_outlines(gate, ORIGIN, attitude):
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
    return mask


VIEWS = ((ahead(4), LEVEL), (ahead(5, 0.5, 0.5), np.array([0.99, 0.14, 0.0, 0.0])),
         (ahead(2.8), LEVEL), (ahead(9, -1.0, -0.4), LEVEL))


@pytest.mark.parametrize("gate, attitude", VIEWS)
def test_a_red_gate_has_red_bars_with_light_marks_and_an_empty_opening(gate, attitude):
    attitude = attitude / np.linalg.norm(attitude)
    bars = bar_mask(gate, attitude)
    on = cv2.erode(bars, np.ones((5, 5))) > 0
    away = cv2.dilate(bars, np.ones((7, 7))) == 0
    opening = np.zeros((HEIGHT, WIDTH), np.uint8)
    pixels = project(gate.corners(OPENING), ORIGIN, attitude)[0]
    cv2.fillConvexPoly(opening, np.round(pixels).astype(np.int32), 255)
    inside = cv2.erode(opening, np.ones((11, 11))) > 0
    assert on.sum() > 300 and inside.sum() > 300 and away[inside].all()
    for seed in range(8):
        image = red_gate(gate, attitude, seed)
        assert image.shape == (HEIGHT, WIDTH, 3) and image.dtype == np.uint8
        assert (image[inside] == PLAIN).all()
        assert (image[away] == PLAIN).all()
        b, g, r = image[on].astype(int).T
        assert np.mean(r - np.maximum(b, g) > 30) > 0.5
        assert 0.02 < np.mean(image[on].min(axis=1) > 150) < 0.5


def test_red_gate_marks_follow_the_random_numbers():
    gate = ahead(4)
    assert np.array_equal(red_gate(gate, seed=1), red_gate(gate, seed=1))
    assert not np.array_equal(red_gate(gate, seed=1), red_gate(gate, seed=2))


@pytest.mark.parametrize("gate", (
    ahead(3, 3.0),                                          # cut by the right edge
    ahead(1.0, -0.9),                                       # cut by several edges
    Gate(np.array([0.2, 1.0, 0.0]), np.pi / 2),             # partly behind the camera
    Gate(np.array([0.3, -1.05, 0.0]), 0.0),
    ahead(40),                                              # a few pixels
))
def test_a_red_gate_that_is_cut_off_is_drawn(gate):
    bars = bar_mask(gate)
    assert bars.any()
    image = red_gate(gate)
    assert (image[bars > 0] != PLAIN).any()
    assert (image[cv2.dilate(bars, np.ones((7, 7))) == 0] == PLAIN).all()


def test_a_red_gate_behind_the_camera_leaves_the_image():
    assert (red_gate(Gate(np.array([-5.0, 0.0, 0.0]), 0.0)) == PLAIN).all()


def test_the_dark_world_is_dark_with_brighter_outlines():
    def world(seed):
        return scenes.dark_world(np.random.default_rng(seed))

    for seed in range(12):
        image = world(seed)
        assert image.shape == (HEIGHT, WIDTH, 3) and image.dtype == np.uint8
        assert image.mean() < 60
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(int)
        assert 0.002 < np.mean(grey > np.median(grey) + 40) < 0.4
    assert np.array_equal(world(1), world(1))
    assert not np.array_equal(world(1), world(2))


def test_marks_never_leave_the_bars():
    for seed in range(3000):
        assert np.abs(scenes._marks(np.random.default_rng(seed))).max() <= OUTER / 2, seed


@pytest.fixture(scope="module")
def lined():
    """Red scenes without the camera's random effects, so that colours are exact."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scenes, "camera_effects", lambda rng, image: image)
        return [scene(seed, test=True, look="red") for seed in range(500)]


def cyan(image):
    b, g, r = np.moveaxis(image.astype(int), -1, 0)
    return (b - r > 40) & (g - r > 30)


def tinted(image):
    """Red or orange seen through the band; bare bars have hardly any blue."""
    b, g, r = np.moveaxis(image.astype(int), -1, 0)
    return (b >= 60) & (r >= 60) & (r < 200) & (2 * b > r) & (10 * g > 6 * b) & (b - g < 40) & (
        abs(r - g) > 8)


def bars(label, attitude):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for polygon in bar_outlines(Gate(label.offset, label.yaw), ORIGIN, attitude):
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
    return mask > 0


def band_seen(s, label, start, end, over_bars=False):
    """Whether the band is seen from `start` to `end` m past the gate, 0.6 m below its centre.

    None if that cannot be told: too far, out of the image, too thin, or behind bars.
    With `over_bars` the band lies in front of all bars, so it also counts where they show
    through it.
    """
    if np.linalg.norm(label.offset) > 15 or abs(label.offset[2] + 0.6) < 0.4:
        return None
    along = np.array([np.cos(label.yaw), np.sin(label.yaw), 0.0])
    across = np.array([-np.sin(label.yaw), np.cos(label.yaw), 0.0])
    corners = np.array([label.offset + (0, 0, 0.6) + a * along + b * across
                        for a, b in ((start, -0.4), (start, 0.4), (end, 0.4), (end, -0.4))])
    pixels, depth = project(corners, ORIGIN, s.attitude)
    if (depth < 0.5).any() or (pixels < 0).any() or (pixels >= (WIDTH, HEIGHT)).any():
        return None
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillConvexPoly(mask, np.round(pixels).astype(np.int32), 255)
    patch = mask > 0
    if patch.sum() < 40:
        return None
    band = cyan(s.image)
    if over_bars:
        band |= tinted(s.image)
    elif any((patch & bars(g, s.attitude)).any() for g in s.labels):
        return None
    return bool(band[patch].mean() > 0.7)


def openings(s):
    """Per gate that can be judged: whether the band reaches its opening from either side."""
    flags = []
    for g in s.labels:
        sides = (band_seen(s, g, -0.6, 0.0), band_seen(s, g, 0.0, 0.6))
        if True in sides or None not in sides:
            flags.append(True in sides)
    return flags


def test_red_scenes_draw_the_line_through_their_openings_except_in_a_fifth(lined):
    seen = [flags for flags in map(openings, lined) if flags]
    assert len(seen) > 60
    # A scene has the line through all its gates or none.
    assert np.mean([all(f) or not any(f) for f in seen]) > 0.95
    assert 0.08 < np.mean([not any(f) for f in seen]) < 0.33


def test_red_scenes_without_the_line_have_no_other_band(lined):
    bare = [s for s in lined if (flags := openings(s)) and not any(flags)]
    assert len(bare) > 5
    assert max(cyan(s.image).mean() for s in bare) < 0.001


def test_the_line_often_starts_before_the_nearest_gate(lined):
    seen = []
    for s in lined:
        flags = openings(s)
        if flags and all(flags):
            nearest = min(s.labels, key=lambda g: np.linalg.norm(g.offset))
            before = band_seen(s, nearest, -1.2, -0.7, over_bars=True)
            if before is not None:
                seen.append(before)
    assert len(seen) > 30
    assert np.mean(seen) > 0.35


def test_the_line_also_lies_over_gates_and_their_labels_stay(lined):
    covered, flags = 0, []
    for s in lined:
        through = tinted(s.image)
        for i, label in enumerate(s.labels):
            if (through & bars(label, s.attitude)).sum() > 50:
                covered += 1
                nearer = [bars(x, s.attitude).astype(np.uint8) for x in s.labels
                          if np.linalg.norm(x.offset) < np.linalg.norm(label.offset)]
                hidden = sum(nearer, np.zeros((HEIGHT, WIDTH), np.uint8))
                hidden = cv2.dilate(hidden, np.ones((9, 9)))
                for (u, v), visible in zip(label.corners, label.visible):
                    if 5 < u < WIDTH - 5 and 5 < v < HEIGHT - 5 and not hidden[int(v), int(u)]:
                        flags.append(visible)
    assert covered >= 3
    # Not exactly all: a gate reaching behind the camera has no label but can still hide.
    assert np.mean(flags) > 0.98
