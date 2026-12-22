"""Where a gate is, from its four inner corners in the image."""

import cv2
import numpy as np

from autopilot.camera import HEIGHT, WIDTH, F, ned_offsets
from autopilot.course import OPENING

_HALF = OPENING / 2
# The gate's right and up of each corner.
_SQUARE = _HALF * np.array([(-1.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, -1.0, 0.0)])


def _offsets(yaw):
    """NED offsets (4, 3) of the corners from the centre of an upright gate."""
    right = (-np.sin(yaw), np.cos(yaw), 0.0)
    return _SQUARE[:, :1] * right - _SQUARE[:, 1:2] * (0.0, 0.0, 1.0)


def _fit(corners, axes, center, yaw):
    """Gauss-Newton on an upright gate: pixel error, NED centre offset and yaw."""
    for _ in range(10):
        x, y, z = axes @ (center + _offsets(yaw)).T
        error = (F * np.array((x / z, y / z)).T + (WIDTH / 2, HEIGHT / 2) - corners).ravel()
        # Change of each pixel with its camera-frame point, then with centre and yaw.
        zero = np.zeros(4)
        by_point = F / z * np.array(((zero + 1, zero, -x / z), (zero, zero + 1, -y / z)))
        by_center = by_point.transpose(2, 0, 1) @ axes
        by_yaw = by_center @ (-np.cos(yaw), -np.sin(yaw), 0.0) * _SQUARE[:, :1]
        jacobian = np.column_stack((by_center.reshape(8, 3), by_yaw.ravel()))
        step = np.linalg.lstsq(jacobian, -error, rcond=None)[0]
        if np.abs(step).max() < 1e-6:
            break
        center, yaw = center + step[:3], yaw + step[3]
    return np.linalg.norm(error), center, yaw


def locate(corners, attitude):
    """Gate centre minus drone position (NED, m) and gate yaw, from corner pixels (4, 2).

    Corners are in the order of Gate.corners as seen from the camera; the attitude
    is the drone's at the time of the image. None if no finite pose exists.
    """
    # Also false for NaN corners.
    if not cv2.contourArea(np.float32(corners)) > 0:
        return None
    # Takes NED to the camera frame: its rows are the camera's axes in NED.
    axes = ned_offsets(np.eye(3), attitude)
    # Each corner's ray (u, v, 1) gives x - u z = 0 and y - v z = 0, linear in the centre.
    rays = (corners - (WIDTH / 2, HEIGHT / 2)) / F
    across = axes[:2] - rays[:, :, None] * axes[2]
    sight = ned_offsets(np.array([(*rays.mean(axis=0), 1.0)]), attitude)[0]
    heading = np.arctan2(sight[1], sight[0])
    fits = []
    # A gate seen from the front faces within 90 degrees of the line of sight.
    for yaw in (heading - np.pi / 4, heading + np.pi / 4):
        sides = -np.einsum("nij,nj->ni", across, _offsets(yaw))
        center = np.linalg.lstsq(across.reshape(8, 3), sides.ravel(), rcond=None)[0]
        fits.append(_fit(corners, axes, center, yaw))
    _, center, yaw = min(fits, key=lambda fit: fit[0])
    return center, float((yaw + np.pi) % (2 * np.pi) - np.pi)
