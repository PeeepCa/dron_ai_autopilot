"""The drone's forward camera and plain images of the gates it sees."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.course import OPENING, OUTER

WIDTH, HEIGHT = 640, 360
F = 320.0
TILT = np.radians(20)
NEAR = 0.1
BACKGROUND = (60, 50, 40)
GATE = (0, 140, 255)

# Camera right, down and forward in body axes.
_CAMERA = np.array([
    [0.0, 1.0, 0.0],
    [np.sin(TILT), 0.0, np.cos(TILT)],
    [np.cos(TILT), 0.0, -np.sin(TILT)],
])
# The four bars of a frame as indices into outer corners (0-3) and inner corners (4-7).
_BARS = ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _camera_frame(points, position, attitude):
    body = Rotation.from_quat(np.roll(attitude, -1)).inv().apply(points - position)
    return body @ _CAMERA.T


def _pixels(points):
    return F * points[:, :2] / points[:, 2:] + (WIDTH / 2, HEIGHT / 2)


def project(points, position, attitude):
    """Pixels (N, 2) and depths (N,) of NED points (N, 3); depth <= 0 is not visible."""
    points = _camera_frame(points, position, attitude)
    return _pixels(points), points[:, 2]


def ned_offsets(points, attitude):
    """NED offsets (N, 3) from the drone of camera-frame points (right, down, forward)."""
    return Rotation.from_quat(np.roll(attitude, -1)).apply(points @ _CAMERA)


def _clip(polygon):
    """The part of a camera-frame polygon in front of the near plane."""
    kept = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if a[2] >= NEAR:
            kept.append(a)
        if (a[2] >= NEAR) != (b[2] >= NEAR):
            kept.append(a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(kept)


def bar_outlines(gate, position, attitude):
    """Pixel polygons (N, 2) of the parts of the gate's four bars in front of the camera."""
    corners = np.vstack((gate.corners(OUTER), gate.corners(OPENING)))
    corners = _camera_frame(corners, position, attitude)
    polygons = (_clip(corners[list(bar)]) for bar in _BARS)
    return [_pixels(polygon) for polygon in polygons if len(polygon)]


def draw(gates, position, attitude):
    """BGR image of the gates, nearer ones over farther ones."""
    image = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
    for gate in sorted(gates, key=lambda g: -np.linalg.norm(g.center - position)):
        for polygon in bar_outlines(gate, position, attitude):
            cv2.fillConvexPoly(image, np.round(polygon).astype(np.int32), GATE)
    return image
