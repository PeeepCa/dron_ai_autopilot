"""Where a gate is, from its four inner corners in the image."""

import cv2
import numpy as np

from autopilot.camera import HEIGHT, WIDTH, F, ned_offsets
from autopilot.course import OPENING

_K = np.array([[F, 0.0, WIDTH / 2], [0.0, F, HEIGHT / 2], [0.0, 0.0, 1.0]])
_HALF = OPENING / 2
# The corner order that IPPE_SQUARE requires: x right, y up.
_SQUARE = _HALF * np.array([(-1.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, -1.0, 0.0)])


def _fit(corners, axes, center, yaw):
    """Gauss-Newton on an upright gate: pixel error, NED centre offset and yaw."""
    for _ in range(10):
        sin, cos = np.sin(yaw), np.cos(yaw)
        # The object points' x is the gate's right, their y is up.
        points = center + _SQUARE[:, :1] * (-sin, cos, 0.0) - _SQUARE[:, 1:2] * (0.0, 0.0, 1.0)
        x, y, z = axes @ points.T
        error = (F * np.array((x / z, y / z)).T + (WIDTH / 2, HEIGHT / 2) - corners).ravel()
        # Change of each pixel with its camera-frame point, then with centre and yaw.
        zero = np.zeros(4)
        by_point = F / z * np.array(((zero + 1, zero, -x / z), (zero, zero + 1, -y / z)))
        by_center = by_point.transpose(2, 0, 1) @ axes
        by_yaw = by_center @ (-cos, -sin, 0.0) * _SQUARE[:, :1]
        jacobian = np.column_stack((by_center.reshape(8, 3), by_yaw.ravel()))
        step = np.linalg.lstsq(jacobian, -error, rcond=None)[0]
        if np.abs(step).max() < 1e-6:
            break
        center, yaw = center + step[:3], yaw + step[3]
    return np.linalg.norm(error), center, yaw


def locate(corners, attitude):
    """Gate centre minus drone position (NED, m) and gate yaw, from corner pixels (4, 2).

    Corners are in the order of Gate.corners as seen from the camera; the attitude
    is the drone's at the time of the image.
    """
    # Takes NED to the camera frame: its rows are the camera's axes in NED.
    axes = ned_offsets(np.eye(3), attitude)
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        _SQUARE, corners, _K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    fits = []
    for rotation, translation in zip(rotations, translations):
        # The square's z axis points back at the camera.
        forward = -ned_offsets(cv2.Rodrigues(rotation)[0][:, 2:].T, attitude)[0]
        center = ned_offsets(translation.T, attitude)[0]
        fits.append(_fit(corners, axes, center, np.arctan2(forward[1], forward[0])))
    _, center, yaw = min(fits, key=lambda fit: fit[0])
    return center, float((yaw + np.pi) % (2 * np.pi) - np.pi)
