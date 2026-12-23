"""Camera images of a race: gates before a patterned background that stays in the world."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.camera import F, HEIGHT, WIDTH, bar_outlines, ned_offsets
from autopilot.vision.scenes import COLORS, TEST_STYLES, background, camera_effects

_SHADES = (1.0, 0.8, 0.9, 0.7)
# How often the background pattern repeats around the drone and from zenith to nadir.
_AROUND, _DOWN = 4, 3


def _body_rays():
    """Unit vector (HEIGHT, WIDTH, 3) in body axes through every pixel."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    rays = np.stack(((u - WIDTH / 2) / F, (v - HEIGHT / 2) / F, np.ones_like(u)), -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    body = ned_offsets(rays.reshape(-1, 3), (1.0, 0.0, 0.0, 0.0))
    return body.reshape(rays.shape).astype(np.float32)


class Scenery:
    """Background and gate colour fixed by the seed."""

    def __init__(self, seed):
        # A stream of its own: default_rng(seed) is the one that lays out the course.
        self._rng = np.random.default_rng([seed, 3])
        self._pattern = background(self._rng, TEST_STYLES[self._rng.integers(len(TEST_STYLES))])
        color = COLORS[self._rng.integers(len(COLORS))] + self._rng.integers(-40, 41, 3)
        self._color = np.clip(color, 0, 255)
        self._rays = _body_rays()

    def draw(self, gates, position, attitude):
        """BGR image of the gates as the drone's camera sees them."""
        turn = Rotation.from_quat(np.roll(attitude, -1)).as_matrix()
        # cv2 rather than `@`: a multithreaded BLAS is too slow here.
        north, east, down = cv2.split(cv2.transform(self._rays, turn))
        columns = (np.arctan2(east, north) / np.pi + 1) * (_AROUND * WIDTH / 2)
        rows = (np.arcsin(np.clip(down, -1, 1)) / np.pi + 0.5) * (_DOWN * HEIGHT)
        image = cv2.remap(self._pattern, columns, rows, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_WRAP)
        for gate in sorted(gates, key=lambda g: -np.linalg.norm(g.center - position)):
            for polygon, shade in zip(bar_outlines(gate, position, attitude), _SHADES):
                points = np.round(polygon * 16).astype(np.int32)
                cv2.fillConvexPoly(image, points, (self._color * shade).tolist(), cv2.LINE_AA, 4)
        return camera_effects(self._rng, image)
