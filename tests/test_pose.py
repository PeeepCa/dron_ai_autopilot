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


def test_exact_corners_seen_squarely_give_the_exact_pose():
    wrong = []
    for heading in (-2.5, -1.3, 0.0, 0.8, 2.9):
        # Pitched down by the camera tilt, so the camera looks level at the gate.
        attitude = quaternion(heading, np.radians(-20), 0.0)
        forward = np.array((np.cos(heading), np.sin(heading), 0.0))
        right = np.array((-np.sin(heading), np.cos(heading), 0.0))
        for distance in (3, 4, 5, 6, 7, 8.5, 10):
            for side in (-1, 0, 1):
                gate = Gate(distance * forward + side * right, heading)
                pixels, _ = project(gate.corners(OPENING), ORIGIN, attitude)
                try:
                    offset, yaw = locate(pixels, attitude)
                except np.linalg.LinAlgError:
                    wrong.append((heading, distance, side, "LinAlgError"))
                    continue
                off = np.linalg.norm(offset - gate.center)
                turned = np.degrees(angle_between(yaw, gate.yaw))
                if not (off < 0.01 and turned < 0.5):
                    wrong.append((heading, distance, side, f"{off:.2f} m, {turned:.1f} deg"))
    assert not wrong, f"{len(wrong)} of 105 views wrong:\n" + "\n".join(map(str, wrong))


@pytest.mark.parametrize("corners", [
    [(320, 180)] * 4,
    [(100, 180), (200, 180), (300, 180), (400, 180)],
    [(np.nan, np.nan), (400, 100), (400, 260), (240, 260)],
], ids=["identical", "collinear", "nan"])
def test_corners_without_a_finite_pose_give_none(corners):
    assert locate(np.array(corners, float), quaternion(0.0, 0.0, 0.0)) is None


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
