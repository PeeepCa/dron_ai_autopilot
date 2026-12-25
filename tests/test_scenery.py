import hashlib
import platform
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import F, HEIGHT, WIDTH, ned_offsets, project
from autopilot.course import OPENING, OUTER, Gate
from autopilot.sim import scenery as scenery_module
from autopilot.sim.scenery import Scenery
from autopilot.vision.scenes import scene

POSITION = np.array([12.0, -7.0, -2.0])
YAW = 0.7
SEEDS = range(6)


def attitude(yaw, pitch=0.0, roll=0.0):
    return np.roll(Rotation.from_euler("ZYX", (yaw, pitch, roll)).as_quat(), 1)


def gate_ahead(distance, side=0.0, up=0.0, turn=0.0):
    forward = np.array([np.cos(YAW), np.sin(YAW), 0.0])
    right = np.array([-np.sin(YAW), np.cos(YAW), 0.0])
    return Gate(POSITION + distance * forward + side * right - (0, 0, up), YAW + turn)


def mean_image(scenery, gates, att, count=30):
    """Average of repeated images, each brought to the same brightness by its top rows."""
    images = [scenery.draw(gates, POSITION, att).astype(float) for _ in range(count)]
    return np.mean([image * (100 / image[:20].mean()) for image in images], axis=0)


def sample(image, points):
    """Colours (N, 3) of an image at pixel points (N, 2), between pixels."""
    maps = np.asarray(points, np.float32)[None]
    return cv2.remap(image.astype(np.float32), maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)[0]


def test_same_seed_and_calls_give_the_same_images():
    gates = (gate_ahead(6), gate_ahead(14, 2.0))
    views = ((gates, attitude(YAW)), ((), attitude(YAW + 0.3, 0.1, -0.2)),
             (gates, attitude(YAW)))

    def film(seed):
        scenery = Scenery(seed)
        return [scenery.draw(g, POSITION, a) for g, a in views]

    first, again, other = film(3), film(3), film(4)
    for a, b in zip(first, again):
        assert a.shape == (HEIGHT, WIDTH, 3) and a.dtype == np.uint8
        assert np.array_equal(a, b)
    assert not np.array_equal(first[0], other[0])


def test_the_camera_adds_noise_and_changing_brightness():
    scenery = Scenery(1)
    images = [scenery.draw((), POSITION, attitude(YAW)) for _ in range(30)]
    assert all(not np.array_equal(a, b) for a, b in zip(images, images[1:]))
    brightness = [image.mean() for image in images]
    assert max(brightness) > 1.3 * min(brightness)


def test_the_background_stays_in_the_world_when_the_drone_turns():
    u, v = np.array([(100, 80), (540, 80), (540, 280), (100, 280)]).T
    pixels = np.column_stack((u, v)).astype(np.float32)
    rays = np.column_stack(((u - WIDTH / 2) / F, (v - HEIGHT / 2) / F, np.ones(4)))
    moved, still = [], []
    for seed in SEEDS:
        for turn in ((0.17, 0.0, 0.0), (0.05, 0.09, 0.13), (2.0, -0.1, 0.0)):
            first = attitude(YAW + turn[0] - 0.17)
            second = attitude(YAW + turn[0], turn[1], turn[2])
            scenery = Scenery(seed)
            a, b = (cv2.GaussianBlur(cv2.cvtColor(
                scenery.draw((), POSITION, q), cv2.COLOR_BGR2GRAY).astype(np.float32),
                (0, 0), 3) for q in (first, second))
            # Where a very distant point seen at `pixels` is after the turn.
            far = POSITION + 1e7 * ned_offsets(rays, first)
            after = project(far, POSITION, second)[0].astype(np.float32)
            warp = cv2.getPerspectiveTransform(pixels, after)
            warped = cv2.warpPerspective(a, warp, (WIDTH, HEIGHT))
            seen = cv2.warpPerspective(np.ones_like(a), warp, (WIDTH, HEIGHT))
            seen = cv2.erode(seen, np.ones((21, 21))) > 0.5
            assert seen.sum() > 20_000
            moved.append(np.corrcoef(warped[seen], b[seen])[0, 1])
            still.append(np.corrcoef(a[seen], b[seen])[0, 1])
    assert np.median(moved) > 0.85 and min(moved) > 0.6
    assert np.median(still) < 0.5


def test_gate_edges_are_where_the_camera_projects_them():
    att = attitude(YAW + 0.08, -0.25, 0.15)
    gate = gate_ahead(5, turn=0.35)
    across = np.arange(-7.0, 7.1, 0.5)
    errors = []
    for seed in SEEDS:
        scenery = Scenery(seed)
        with_gate = mean_image(scenery, (gate,), att, 16)
        without = mean_image(scenery, (), att, 16)
        for size, inwards in ((OPENING, 1), (OUTER, -1)):
            corners = project(gate.corners(size), POSITION, att)[0]
            for a, b in zip(corners, np.roll(corners, -1, axis=0)):
                along = (b - a) / np.linalg.norm(b - a)
                # From outside the bar into it: the corners run clockwise in the image.
                normal = inwards * np.array([along[1], -along[0]])
                for t in (0.25, 0.4, 0.5, 0.6, 0.75):
                    points = a + t * (b - a) + across[:, None] * normal
                    bar = sample(with_gate, [a + t * (b - a) + 11 * normal])[0]
                    behind = sample(without, points)
                    contrast = bar - behind
                    strength = (contrast**2).sum(axis=1)
                    if strength.min() < 40**2:
                        continue
                    cover = ((sample(with_gate, points) - behind) * contrast).sum(axis=1)
                    over = np.flatnonzero(cover / strength > 0.5)
                    if not len(over) or over[0] == 0:
                        errors.append(7.0)
                        continue
                    i = over[0]
                    low, high = (cover / strength)[[i - 1, i]]
                    errors.append(across[i - 1] + 0.5 * (0.5 - low) / (high - low))
    errors = np.abs(errors)
    assert len(errors) > 80
    assert np.median(errors) < 1.0 and np.mean(errors < 2) > 0.9


def test_gates_share_one_random_colour_and_bars_are_shaded():
    att = attitude(YAW, -0.3)
    gates = (gate_ahead(7, -2.2), gate_ahead(7, 2.2))
    middles = []
    for gate in gates:
        corners = project(gate.corners((OUTER + OPENING) / 2), POSITION, att)[0]
        middles.extend((corners + np.roll(corners, -1, axis=0)) / 2)
    colours, spreads = [], []
    for seed in range(8):
        bars = sample(mean_image(Scenery(seed), gates, att, 10), middles)
        hues = bars / np.linalg.norm(bars, axis=1, keepdims=True)
        hue = hues.mean(axis=0) / np.linalg.norm(hues.mean(axis=0))
        assert (hues @ hue).min() > np.cos(np.radians(8))
        colours.append(hue)
        brightness = bars.sum(axis=1)
        spreads.append(brightness.max() / brightness.min())
    assert np.median(spreads) > 1.1
    assert min(a @ b for a in colours for b in colours) < np.cos(np.radians(15))


def test_an_image_takes_under_15_ms():
    scenery = Scenery(2)
    gates = tuple(gate_ahead(d, side) for d, side in ((0.5, 1.0), (4, 0.0), (12, 2.0), (20, -3.0)))
    times = []
    for i in range(30):
        att = attitude(YAW + 0.02 * i, -0.2, 0.1)
        start = time.perf_counter()
        scenery.draw(gates, POSITION, att)
        times.append(time.perf_counter() - start)
    # The fastest call, so that other work on the machine does not fail the test.
    assert min(times) < 0.015


@pytest.mark.skipif(platform.machine() != "x86_64", reason="hashes made on x86_64")
@pytest.mark.parametrize("seed, test, style, digest", [
    (0, True, "mosaic",
     "bb4c9ed6820b74ca6395aefcc024d57bd4479a90a90f10180840dc89c933bb62"),
    (4, True, "checker",
     "2d4150152470bb90d0e6091230fd1feece983a93d5fae1f7640664bf9105560e"),
    (3, True, "mosaic",
     "a59f7d593e7a3bd3aabf4246066a7a7f44db4aa507e68520e4a56975b22b7ef8"),
    (6, True, "checker",
     "c86c650ac9d86f196d6eccf460332fe51487668659a207c6bc6778a79b96f654"),
    (10, True, "mosaic",
     "19b0effc15dc1ceda3db9e4946a79647ea0656086743b56c3be61c7b0c225c36"),
])
def test_scenes_stay_pixel_identical(seed, test, style, digest):
    made = scene(seed, test=test)
    assert made.style == style
    assert hashlib.sha256(made.image.tobytes()).hexdigest() == digest


def digest(scenery):
    """Checksum of a short film with turning, rolling and pitching."""
    gates = (gate_ahead(6), gate_ahead(14, 2.0))
    hashed = hashlib.sha256()
    for turn in ((0.0, 0.0, 0.0), (0.15, -0.1, 0.05), (0.3, -0.2, 0.2), (0.3, -0.2, 0.2),
                 (-0.2, 0.1, -0.3), (0.0, 0.0, 0.0)):
        att = attitude(YAW + turn[0], turn[1], turn[2])
        hashed.update(scenery.draw(gates, POSITION, att).tobytes())
    return hashed.hexdigest()


@pytest.mark.skipif(platform.machine() != "x86_64", reason="hashes made on x86_64")
@pytest.mark.parametrize("seed, expected", [(0, "6da6c821b073751c52bf8d52f51b0fde5be3d00afd3aef5dc25510a4483cbd73"), (3, "57a453af16b9c8ed7e3d6377710dfea128c1974386a0f0024bfee12b7593d235")])
def test_images_without_exposure_stay_pixel_identical(seed, expected):
    assert digest(Scenery(seed)) == expected
    assert digest(Scenery(seed, exposure=0.0)) == expected


def test_a_drone_that_does_not_turn_gets_unblurred_images():
    gates = (gate_ahead(6),)
    sharp, exposed = Scenery(5), Scenery(5, exposure=0.01)
    for _ in range(4):
        assert np.array_equal(exposed.draw(gates, POSITION, attitude(YAW)),
                              sharp.draw(gates, POSITION, attitude(YAW)))


@pytest.fixture
def clean(monkeypatch):
    """Images without the camera's random effects; returns a list that grows per image."""
    calls = []
    monkeypatch.setattr(scenery_module, "camera_effects",
                        lambda rng, image: calls.append(None) or image)
    return calls


# A gate 12 m along the camera's axis, so that it is in the middle of the image.
AHEAD = gate_ahead(12, up=12 * np.tan(np.radians(20)))
LEVEL = attitude(YAW)


def turned(yaw_rate, pitch_rate):
    """Attitude one image before LEVEL for a drone turning at these rates in rad/s."""
    return attitude(YAW - yaw_rate / 30, -pitch_rate / 30)


def motion(before, exposure):
    """Pixels that AHEAD's centre moves during the exposure, from the camera model."""
    was, now = (project(AHEAD.center[None], POSITION, q)[0][0] for q in (before, LEVEL))
    return (now - was) * 30 * exposure


def moments(with_gate, without):
    """Centre and covariance of what the gate adds to the image; blur adds to the latter."""
    added = with_gate.astype(float) - without
    added = added[..., np.argmax(np.abs(added.sum(axis=(0, 1))))]
    v, u = np.indices(added.shape)
    points = np.stack((u, v), axis=-1)
    centre = np.einsum("ij,ijk->k", added, points) / added.sum()
    offsets = points - centre
    return centre, np.einsum("ij,ijk,ijl->kl", added, offsets, offsets) / added.sum()


# (yaw rate, pitch rate, exposure); the last two are diagonal, mirrored to each other.
TURNS = [(4.5, 0.0, 0.01), (-4.5, 0.0, 0.01), (0.0, 4.5, 0.01), (0.0, -3.0, 0.02),
         (3.5, 3.5, 0.01), (3.5, -3.5, 0.01)]


@pytest.mark.parametrize("yaw_rate, pitch_rate, exposure", TURNS)
def test_blur_follows_the_turning_and_leaves_corners_in_place(clean, yaw_rate, pitch_rate,
                                                              exposure):
    before = turned(yaw_rate, pitch_rate)
    images = []
    for gates in ((AHEAD,), ()):
        exposed = Scenery(0, exposure=exposure)
        first = exposed.draw(gates, POSITION, before)
        assert np.array_equal(first, Scenery(0).draw(gates, POSITION, before))
        images.append((exposed.draw(gates, POSITION, LEVEL),
                       Scenery(0).draw(gates, POSITION, LEVEL)))
    assert len(clean) == 8
    (blurred, sharp), (blurred_back, sharp_back) = images
    centre, spread = moments(blurred, blurred_back)
    sharp_centre, sharp_spread = moments(sharp, sharp_back)
    assert np.linalg.norm(centre - sharp_centre) < 0.5

    values, vectors = np.linalg.eigh(spread - sharp_spread)
    # A smooth line of length L adds L*L/12 to the variance. A line of whole pixels,
    # one every `step` along it, adds as much as ((L + step)**2 - step**2) / 12.
    along = vectors[:, 1]
    added, step = 12 * max(values[1], 0), 1 / np.abs(along).max()
    true = motion(before, exposure)
    error = min(np.linalg.norm(sign * length * along - true) for sign in (1, -1)
                for length in (np.sqrt(added), np.sqrt(added + step**2) - step))
    # The diagonal turns are there for the direction; whole pixels cost more on them.
    assert error < (1.5 if yaw_rate and pitch_rate else 1.0)
    # A line, not a patch.
    assert np.sqrt(12 * max(values[0], 0) + 1) - 1 < 1.5


def test_the_background_is_blurred_too_and_only_while_turning(clean):
    exposed, sharp = Scenery(0, exposure=0.01), Scenery(0)
    exposed.draw((), POSITION, turned(4.5, 0.0))
    blurred = exposed.draw((), POSITION, LEVEL).astype(float)
    still = exposed.draw((), POSITION, LEVEL)
    reference = sharp.draw((), POSITION, LEVEL)
    assert np.array_equal(still, reference)
    middle = (slice(100, 260), slice(220, 420))
    smeared = cv2.blur(reference.astype(np.float32), (15, 1))
    error = np.abs(blurred - smeared)[middle].mean()
    assert error < 0.4 * np.abs(blurred - reference)[middle].mean()


def test_a_blurred_image_takes_under_20_ms():
    scenery = Scenery(2, exposure=0.01)
    gates = tuple(gate_ahead(d, side) for d, side in ((0.5, 1.0), (4, 0.0), (12, 2.0), (20, -3.0)))
    times = []
    for i in range(30):
        att = attitude(YAW + 0.2 * i, 0.1 * (i % 2), 0.1)
        start = time.perf_counter()
        scenery.draw(gates, POSITION, att)
        times.append(time.perf_counter() - start)
    # The fastest call after the first, which has no blur.
    assert min(times[1:]) < 0.020


class StandInPlace:
    """A striped place, everywhere `distance` m away; remembers how it was drawn."""

    def __init__(self, distance=np.inf):
        stripes = np.where(np.arange(WIDTH) // 8 % 2, 200, 40).astype(np.uint8)
        self.image = np.repeat(np.tile(stripes, (HEIGHT, 1))[..., None], 3, axis=2)
        self.distance = np.full((HEIGHT, WIDTH), distance, float)
        self.calls = []

    def draw(self, position, attitude):
        self.calls.append((np.array(position), np.array(attitude)))
        return self.image.copy(), self.distance.copy()


def in_place(distance, gates, att=LEVEL, seed=0):
    return Scenery(seed, place=StandInPlace(distance)).draw(gates, POSITION, att)


def depth_of(gate, att=LEVEL):
    """Depth in m of the gate's centre along the camera axis."""
    return project(gate.center[None], POSITION, att)[1][0]


def test_with_a_place_its_image_is_the_background(clean):
    place = StandInPlace()
    image = Scenery(0, place=place).draw((), POSITION, LEVEL)
    assert np.array_equal(image, place.image)
    (position, att), = place.calls
    assert np.array_equal(position, POSITION) and np.array_equal(att, LEVEL)


def test_gates_in_a_place_look_as_elsewhere(clean):
    gate = gate_ahead(6, turn=0.35)
    scenery = Scenery(0, place=StandInPlace())
    expected = StandInPlace().image
    for polygon, shade in zip(scenery_module.bar_outlines(gate, POSITION, LEVEL),
                              scenery_module._SHADES):
        cv2.fillConvexPoly(expected, np.round(polygon * 16).astype(np.int32),
                           (scenery._color * shade).tolist(), cv2.LINE_AA, 4)
    image = scenery.draw((gate,), POSITION, LEVEL)
    # A few levels of rounding, as the bars may be blended by hand.
    assert np.abs(image.astype(int) - expected).max() <= 3


def test_a_nearer_scan_hides_a_gate_and_a_farther_one_does_not(clean):
    # Off the camera's axis, where the depth along it is less than the straight distance.
    gate = gate_ahead(6, side=3.0)
    depth, straight = depth_of(gate), np.linalg.norm(gate.center - POSITION)
    assert straight - depth > 0.5
    empty = StandInPlace().image
    drawn = in_place(np.inf, (gate,))
    assert not np.array_equal(drawn, empty)
    assert np.array_equal(in_place(depth + 0.1, (gate,)), drawn)
    assert np.array_equal(in_place(depth - 0.1, (gate,)), empty)


def test_a_gate_is_hidden_only_where_the_scan_is_nearer(clean):
    gate = gate_ahead(6)
    drawn = in_place(np.inf, (gate,))
    place = StandInPlace()
    place.distance[:, :WIDTH // 2] = 2.0
    image = Scenery(0, place=place).draw((gate,), POSITION, LEVEL)
    left, right = np.s_[:, :WIDTH // 2], np.s_[:, WIDTH // 2:]
    assert not np.array_equal(drawn[left], place.image[left])
    assert np.array_equal(image[left], place.image[left])
    assert np.array_equal(image[right], drawn[right])


def test_each_gate_is_hidden_by_its_own_depth(clean):
    near, far = gate_ahead(5, -1.0), gate_ahead(12, 1.5)
    between = (depth_of(near) + depth_of(far)) / 2
    assert np.array_equal(in_place(between, (far, near)), in_place(np.inf, (near,)))


def test_an_image_in_a_place_is_blurred_while_turning(clean):
    exposed = Scenery(0, exposure=0.01, place=StandInPlace())
    first = exposed.draw((), POSITION, turned(4.5, 0.0))
    assert np.array_equal(first, StandInPlace().image)
    blurred = exposed.draw((), POSITION, LEVEL)
    assert blurred[100:260, 220:420].std() < 0.6 * first[100:260, 220:420].std()


def test_the_camera_effects_apply_in_a_place_too():
    scenery = Scenery(1, place=StandInPlace())
    brightness = [scenery.draw((), POSITION, LEVEL).mean() for _ in range(30)]
    assert max(brightness) > 1.3 * min(brightness)


def bars_of(gate, position, att):
    """Mask of the pixels well inside the gate's bars."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for polygon in scenery_module.bar_outlines(gate, position, att):
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
    return cv2.erode(mask, np.ones((5, 5))) > 0


def red_film(seed):
    scenery = Scenery(seed, look="red")
    gates = (gate_ahead(6), gate_ahead(14, 2.0))
    return [scenery.draw(gates, POSITION, attitude(YAW + turn, -0.2)) for turn in (0.0, 0.2, 0.0)]


def test_equal_seeds_give_equal_images_of_the_red_look():
    first = red_film(3)
    for a, b in zip(first, red_film(3)):
        assert a.shape == (HEIGHT, WIDTH, 3) and a.dtype == np.uint8
        assert np.array_equal(a, b)
    assert not np.array_equal(first[0], red_film(4)[0])
    plain = Scenery(3).draw((gate_ahead(6), gate_ahead(14, 2.0)), POSITION, attitude(YAW, -0.2))
    assert not np.array_equal(first[0], plain)


def test_an_unknown_look_is_refused():
    with pytest.raises(ValueError):
        Scenery(0, look="blue")


def test_the_red_look_is_red_gates_with_marks_in_a_dark_world(clean):
    gate = gate_ahead(4, up=4 * np.tan(np.radians(20)))
    bars = bars_of(gate, POSITION, LEVEL)
    for seed in SEEDS:
        assert Scenery(seed, look="red").draw((), POSITION, LEVEL).mean() < 60
        scenery = Scenery(seed, look="red")
        # The line is fixed towards a gate behind the drone, so that it does not cover this one.
        scenery.draw((gate_ahead(-6),), POSITION, LEVEL)
        image = scenery.draw((gate,), POSITION, LEVEL)
        b, g, r = image[bars].astype(int).T
        assert np.mean(r - np.maximum(b, g) > 30) > 0.5
        assert 0.02 < np.mean(image[bars].min(axis=1) > 140) < 0.5


def test_a_gate_keeps_its_marks_through_a_race(clean):
    up = 3.5 * np.tan(np.radians(20))
    gate, other = gate_ahead(3.5, up=up), gate_ahead(9, 2.5, up=up)
    scenery = Scenery(2, look="red")
    first = scenery.draw((gate, other), POSITION, LEVEL)
    scenery.draw((other,), POSITION, LEVEL)
    scenery.draw((gate,), POSITION, attitude(YAW + 0.3))
    assert np.array_equal(scenery.draw((gate, other), POSITION, LEVEL), first)

    # Points on the bars, in metres right of and below the centre, seen from two places.
    r, d = np.meshgrid(np.arange(-1.3, 1.3, 0.02), np.arange(-1.3, 1.3, 0.02))
    on_bar = np.maximum(np.abs(r), np.abs(d)) > 0.8
    right = np.array([-np.sin(YAW), np.cos(YAW), 0.0])
    points = gate.center + r[on_bar][:, None] * right + d[on_bar][:, None] * np.array([0, 0, 1.0])
    seen = []
    for position, att in ((POSITION, LEVEL),
                          (POSITION + 0.3 * right + (0, 0, 0.2), attitude(YAW - 0.05, 0.05, 0.1))):
        image = scenery.draw((gate,), position, att)
        pixels = project(points, position, att)[0]
        inside = ((pixels >= 1) & (pixels < (WIDTH - 1, HEIGHT - 1))).all(axis=1)
        light = np.full(len(points), np.nan)
        light[inside] = [sample(image, [p])[0].min() for p in pixels[inside]]
        seen.append(light)
    both = ~np.isnan(seen[0]) & ~np.isnan(seen[1])
    assert both.sum() > 0.8 * len(points)
    assert all(np.mean(light[both] > 140) > 0.02 for light in seen)
    assert np.corrcoef(seen[0][both], seen[1][both])[0, 1] > 0.6


def test_the_red_look_draws_gates_that_are_cut_off():
    scenery = Scenery(0, look="red")
    for gate in (gate_ahead(3, 3.0), gate_ahead(0.2, 1.0, turn=np.pi / 2), gate_ahead(-5)):
        assert scenery.draw((gate,), POSITION, LEVEL).shape == (HEIGHT, WIDTH, 3)


DOWN = np.array([0.0, 0.0, 1.0])
FORWARD = np.array([np.cos(YAW), np.sin(YAW), 0.0])
RIGHT = np.array([-np.sin(YAW), np.cos(YAW), 0.0])
NOSE_DOWN = attitude(YAW, -0.2)


def place(forward, right=0.0, down=0.6):
    """A point relative to POSITION; by default at the height of a line to level gates."""
    return POSITION + forward * FORWARD + right * RIGHT + down * DOWN


def cyan(image):
    b, g, r = np.moveaxis(image.astype(int), -1, 0)
    return (b - r > 40) & (g - r > 30)


# A gate out of view behind the drone: a call with it draws the line and nothing else.
BEHIND = gate_ahead(-6)


def line_only(gates, seed=0, position=POSITION):
    """The line through `gates` from POSITION, without the gates themselves."""
    scenery = Scenery(seed, look="red")
    scenery.draw(gates, POSITION, NOSE_DOWN)
    return scenery.draw((BEHIND,), position, NOSE_DOWN)


def on_line(image, point, position=POSITION, att=NOSE_DOWN):
    """Whether the image is cyan where the NED point is seen."""
    pixels, depth = project(point[None], position, att)
    u, v = np.floor(pixels[0]).astype(int)
    assert depth[0] > 0 and 1 <= u < WIDTH - 1 and 1 <= v < HEIGHT - 1, "point out of view"
    return bool(cyan(image)[v, u])


def test_the_line_runs_from_the_start_through_the_lower_part_of_each_opening(clean):
    gates = (gate_ahead(7), gate_ahead(12, 1.5, turn=0.3), gate_ahead(19, 4.0, turn=0.3))
    for seed in SEEDS:
        image = line_only(gates, seed)
        assert on_line(image, place(4.5))
        for gate in gates:
            low = gate.center + 0.6 * DOWN
            along = np.array([np.cos(gate.yaw), np.sin(gate.yaw), 0.0])
            across = np.array([-np.sin(gate.yaw), np.cos(gate.yaw), 0.0])
            for offset in (0 * along, -0.7 * along, 0.4 * across, -0.4 * across):
                assert on_line(image, low + offset)
            assert not on_line(image, gate.center)


def test_the_line_is_a_band_of_1_4_m_with_brighter_edges(clean):
    image = line_only((gate_ahead(12),))
    for forward in (5.0, 8.0):
        assert on_line(image, place(forward, 0.5)) and on_line(image, place(forward, -0.5))
        assert not on_line(image, place(forward, 1.0)) and not on_line(image, place(forward, -1.0))
        (u, v), = np.round(project(place(forward)[None], POSITION, NOSE_DOWN)[0]).astype(int)
        middle = int(image[v, u, 0])
        for side in (-0.7, 0.7):
            (u, v), = np.round(project(place(forward, side)[None], POSITION,
                                       NOSE_DOWN)[0]).astype(int)
            assert int(image[v - 2:v + 3, u - 2:u + 3, 0].max()) > middle + 50


def test_the_line_stays_where_the_first_call_with_gates_put_it(clean):
    gates = (gate_ahead(12),)
    scenery = Scenery(0, look="red")
    # No gates, no line, and no start for it either.
    assert not cyan(scenery.draw((), place(0.0, 6.0, -1.0), NOSE_DOWN)).any()
    scenery.draw(gates, POSITION, NOSE_DOWN)
    assert not cyan(scenery.draw((), POSITION, NOSE_DOWN)).any()
    moved = place(-4.0, 1.5, -0.5)
    image = scenery.draw((BEHIND,), moved, NOSE_DOWN)
    for forward in (3.0, 7.0, 11.0):
        assert on_line(image, place(forward), moved)
    # It begins at the first position and ends at the last gate.
    assert not on_line(image, place(-1.0), moved)
    assert not on_line(image, place(14.0), moved)


def test_the_line_takes_the_gates_in_flying_order(clean):
    # Out to a far gate, then back through a nearer one to its right.
    far, near = gate_ahead(16), gate_ahead(9, 5.0, turn=np.pi)
    image = line_only((far, near))
    assert on_line(image, place(8.0))
    assert on_line(image, place(9.7, 5.0))
    assert not on_line(image, place(7.0, 5.0))


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("turn", (0.0, np.pi))
def test_a_gate_straight_above_another_one_keeps_the_line_whole(clean, turn):
    low, high = gate_ahead(9), gate_ahead(9, up=3.2, turn=turn)
    image = line_only((low, high))
    assert on_line(image, place(5.0))
    for gate in (low, high):
        assert on_line(image, gate.center + 0.6 * DOWN)


def line_and_bare(distance):
    """A gate `distance` m away behind or before the line, drawn with and without it.

    The gate's bottom bar is where the line 10 m ahead is seen. Also returns the pixels
    well inside both the bar and the band there.
    """
    gate = gate_ahead(distance, up=(OPENING + OUTER) / 4 - 0.6 * distance / 10)
    images = []
    # The second line goes to a gate behind the drone, out of view.
    for end in (gate_ahead(14), BEHIND):
        scenery = Scenery(1, look="red")
        scenery.draw((end,), POSITION, NOSE_DOWN)
        images.append(scenery.draw((gate,), POSITION, NOSE_DOWN))
    patch = np.array([place(9.0, -0.5), place(9.0, 0.5), place(11.0, 0.5), place(11.0, -0.5)])
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillConvexPoly(mask, np.round(project(patch, POSITION, NOSE_DOWN)[0]).astype(np.int32),
                       255)
    both = (mask > 0) & bars_of(gate, POSITION, NOSE_DOWN)
    assert both.sum() > 30
    return images[0], images[1], both


def test_a_nearer_gate_hides_the_line(clean):
    image, bare, both = line_and_bare(5.0)
    assert not cyan(bare).any()
    assert np.array_equal(image[both], bare[both])


def test_the_line_covers_a_farther_gate_and_lets_it_show_through(clean):
    image, bare, both = line_and_bare(14.0)
    red = both & (bare[..., 2].astype(int) - bare[..., 0] > 100)
    assert red.sum() > 20
    now, was = image[red].astype(int), bare[red].astype(int)
    assert np.median(now[:, 0] - was[:, 0]) > 50
    # Half of the gate's red is left, far more than the band has of its own.
    assert 70 < np.median(now[:, 2]) < np.median(was[:, 2]) - 60


def test_a_red_image_with_a_line_takes_under_25_ms():
    scenery = Scenery(2, look="red", exposure=0.01)
    gates = tuple(gate_ahead(d, side) for d, side in
                  ((5, 1.0), (14, -3.0), (24, 4.0), (34, -2.0), (44, 3.0), (54, 0.0)))
    times = []
    for i in range(30):
        att = attitude(YAW + 0.02 * i, -0.2, 0.1)
        start = time.perf_counter()
        scenery.draw(gates, POSITION, att)
        times.append(time.perf_counter() - start)
    assert min(times[1:]) < 0.025
