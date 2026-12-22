import numpy as np
import pytest

from autopilot.camera import F, HEIGHT, TILT, WIDTH, draw, project
from autopilot.course import Gate

C, S = np.cos(np.radians(20)), np.sin(np.radians(20))
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
START = np.array([0.0, 0.0, -2.0])


def yawed(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def ahead(yaw):
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def assert_ring(image, gate, position, attitude):
    """Bars and corners of the frame are drawn; the opening and outside are not."""
    right = np.array([-np.sin(gate.yaw), np.cos(gate.yaw), 0.0])
    down = np.array([0.0, 0.0, 1.0])

    def colors(offsets):
        points = np.array([gate.center + r * right + d * down for r, d in offsets])
        pixels, _ = project(points, position, attitude)
        u, v = np.round(pixels).astype(int).T
        return image[v, u]

    background = image[0, 0]
    frame = [(r, d) for r in (-1.05, 0, 1.05) for d in (-1.05, 0, 1.05) if r or d]
    assert (colors(frame) != background).any(axis=1).all()
    # 1.7 m is past the outer edge at 1.35 m.
    empty = [(0, 0), (0.5, 0.5), (-0.5, -0.5), (1.7, 0), (-1.7, 0), (0, -1.7)]
    assert (colors(empty) == background).all()


def test_constants():
    assert (WIDTH, HEIGHT, F) == (640, 360, 320.0)
    assert TILT == pytest.approx(np.radians(20))


def test_dead_ahead_is_below_centre_because_the_camera_tilts_up():
    pixels, depth = project(np.array([[10.0, 0.0, -2.0]]), START, LEVEL)
    assert pixels.shape == (1, 2) and depth.shape == (1,)
    assert pixels[0] == pytest.approx((320.0, 296.5), abs=0.1)
    # Along the optical axis, not the straight-line distance.
    assert depth[0] == pytest.approx(10 * C)


def test_right_is_plus_x_and_below_is_plus_y():
    offsets = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [10.0, 0.0, 1.0]])
    pixels, depth = project(START + offsets, START, LEVEL)
    assert pixels[1] == pytest.approx((320 + 320 / (10 * C), pixels[0, 1]))
    assert pixels[2] == pytest.approx((320, 180 + 320 * (10 * S + C) / (10 * C - S)))
    assert depth == pytest.approx((10 * C, 10 * C, 10 * C - S))


def test_yawed_and_moved_drone():
    position = np.array([4.0, -7.0, -3.0])
    point = position + 10 * ahead(2.0)
    pixels, depth = project(point[None], position, yawed(2.0))
    assert pixels[0] == pytest.approx((320.0, 296.5), abs=0.1)
    assert depth[0] == pytest.approx(10 * C)


def test_pitching_down_by_the_tilt_levels_the_camera():
    attitude = np.array([np.cos(TILT / 2), 0.0, -np.sin(TILT / 2), 0.0])
    pixels, depth = project(np.array([[10.0, 0.0, -2.0]]), START, attitude)
    assert pixels[0] == pytest.approx((320.0, 180.0))
    assert depth[0] == pytest.approx(10.0)


def test_rolling_right_turns_the_view_about_the_body_axis():
    attitude = np.array([np.cos(0.15), np.sin(0.15), 0.0, 0.0])
    points = START + np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0]])
    pixels, _ = project(points, START, attitude)
    assert pixels[0] == pytest.approx((320.0, 296.5), abs=0.1)
    assert pixels[1] == pytest.approx((352.2, 285.9), abs=0.1)


def test_point_behind_has_negative_depth():
    _, depth = project(np.array([[-10.0, 0.0, -2.0]]), START, LEVEL)
    assert depth[0] == pytest.approx(-10 * C)


@pytest.mark.parametrize("yaw, side", [(0.0, 0.0), (0.0, 2.0), (-2.3, -1.5)])
def test_gate_is_drawn_as_a_ring(yaw, side):
    right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    gate = Gate(START + 8 * ahead(yaw) + side * right, yaw)
    image = draw((gate,), START, yawed(yaw))
    assert image.shape == (360, 640, 3) and image.dtype == np.uint8
    assert_ring(image, gate, START, yawed(yaw))


def test_every_gate_is_drawn():
    gates = tuple(Gate(START + np.array([9.0, side, 0.0]), 0.0) for side in (-4.0, 4.0))
    image = draw(gates, START, LEVEL)
    for gate in gates:
        assert_ring(image, gate, START, LEVEL)


def test_gate_behind_draws_nothing():
    empty = draw((), START, LEVEL)
    assert empty.shape == (360, 640, 3) and (empty == empty[0, 0]).all()
    gate = Gate(START - np.array([8.0, 0.0, 0.0]), 0.0)
    assert np.array_equal(draw((gate,), START, LEVEL), empty)


def test_gate_crossing_the_near_plane_still_shows_the_part_in_front():
    # 0.3 m short of the right bar; the bottom of the gate is behind the camera.
    gate = Gate(START + np.array([0.3, -1.05, 0.0]), 0.0)
    _, depth = project(gate.corners(2.7), START, LEVEL)
    assert depth.min() < 0 < depth.max()
    image = draw((gate,), START, LEVEL)
    background = draw((), START, LEVEL)[0, 0]
    assert (image[180, 320] != background).any()


def test_near_plane_crossing_does_not_wrap_into_the_view():
    # Just short of the middle of the opening, so the whole view looks through it.
    gate = Gate(START + np.array([0.2, 0.0, 0.0]), 0.0)
    assert np.array_equal(draw((gate,), START, LEVEL), draw((), START, LEVEL))
