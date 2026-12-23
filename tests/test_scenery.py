import hashlib
import platform
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import F, HEIGHT, WIDTH, ned_offsets, project
from autopilot.course import OPENING, OUTER, Gate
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
    (0, False, "flat",
     "64e41e21c453f040f15896cc43fb7975a93e0d7049ec0d7ea0ce637f2d921c7f"),
    (1, False, "gradient",
     "5506a24bc4d9330b5061edba6a77ed5a9b7a5d9de8f51fa7224a732f83d1f22c"),
    (11, False, "noise",
     "d5b370514d122772898ea4bf9b65bac960bdf0a980c39b7574e591d298967f2e"),
    (0, True, "mosaic",
     "bb4c9ed6820b74ca6395aefcc024d57bd4479a90a90f10180840dc89c933bb62"),
    (4, True, "checker",
     "2d4150152470bb90d0e6091230fd1feece983a93d5fae1f7640664bf9105560e"),
])
def test_scenes_stay_pixel_identical(seed, test, style, digest):
    made = scene(seed, test=test)
    assert made.style == style
    assert hashlib.sha256(made.image.tobytes()).hexdigest() == digest
