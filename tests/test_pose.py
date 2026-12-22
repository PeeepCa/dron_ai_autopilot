import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import F, HEIGHT, WIDTH, project
from autopilot.course import OPENING, Gate
from autopilot.vision.pose import locate

ORIGIN = np.zeros(3)


def quaternion(yaw, pitch, roll):
    return np.roll(Rotation.from_euler("ZYX", (yaw, pitch, roll)).as_quat(), 1)


def views(seed, count, near, far):
    """Gates with all four inner corners in the image: (gate, attitude, pixels)."""
    rng = np.random.default_rng(seed)
    found = []
    while len(found) < count:
        heading, pitch, roll = rng.uniform((-np.pi, -0.6, -0.6), (np.pi, 0.4, 0.6))
        attitude = quaternion(heading, pitch, roll)
        distance = rng.uniform(near, far)
        bearing = heading + rng.uniform(-0.7, 0.7)
        # Height as a share of the distance, so that the distance stays in range.
        rise = rng.uniform(-0.4, 0.4)
        center = distance * np.array([np.cos(rise) * np.cos(bearing),
                                      np.cos(rise) * np.sin(bearing), np.sin(rise)])
        gate = Gate(center, bearing + rng.uniform(-1.1, 1.1))
        pixels, depth = project(gate.corners(OPENING), ORIGIN, attitude)
        if (depth > 0.5).all() and (pixels >= 0).all() and (pixels < (WIDTH, HEIGHT)).all():
            found.append((gate, attitude, pixels))
    return found


def angle_between(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def test_exact_corners_give_the_exact_pose():
    for gate, attitude, pixels in views(seed=1, count=200, near=1.5, far=10):
        offset, yaw = locate(pixels, attitude)
        assert np.linalg.norm(offset - gate.center) < 0.01
        assert angle_between(yaw, gate.yaw) < np.radians(0.5)


def test_pose_from_corners_with_a_median_error_of_one_pixel():
    noise = np.random.default_rng(2)
    # The length of a 2D normal error has median sigma * sqrt(2 ln 2).
    sigma = 1 / np.sqrt(2 * np.log(2))
    distance_errors, yaw_errors = [], []
    for gate, attitude, pixels in views(seed=3, count=500, near=3, far=10):
        offset, yaw = locate(pixels + noise.normal(0, sigma, pixels.shape), attitude)
        true = np.linalg.norm(gate.center)
        distance_errors.append(abs(np.linalg.norm(offset) - true) / true)
        yaw_errors.append(angle_between(yaw, gate.yaw))
    assert np.median(distance_errors) <= 0.03
    assert np.degrees(np.median(yaw_errors)) <= 5


def test_camera_frame_points_turn_back_into_ned_offsets():
    from autopilot.camera import ned_offsets

    attitude = quaternion(2.0, -0.3, 0.5)
    offsets = np.array([(-4.0, 6.0, 1.0), (-3.0, 7.0, -0.5)])
    pixels, depth = project(offsets, ORIGIN, attitude)
    # Camera frame: right, down, forward.
    points = np.column_stack(((pixels - (WIDTH / 2, HEIGHT / 2)) * depth[:, None] / F, depth))
    assert ned_offsets(points, attitude) == pytest.approx(offsets)
