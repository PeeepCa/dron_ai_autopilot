"""Camera images of a race: gates before a patterned background that stays in the world."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.camera import F, HEIGHT, WIDTH, bar_outlines, ned_offsets, project
from autopilot.vision.scenes import (COLORS, TEST_STYLES, background, camera_effects, dark_world,
                                     red_gate, track_line, with_line)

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


def _motion_blur(image, shift):
    """The image smeared along a straight line of `shift` pixels."""
    n = int(np.abs(shift).max() / 2) + 1
    points = n + np.linspace(-0.5, 0.5, 64)[:, None] * shift
    low = points.astype(int)
    part = points - low
    line = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    # Each point is shared between the four pixels around it.
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        np.add.at(line, (low[:, 1] + y, low[:, 0] + x),
                  np.abs((1 - x - part[:, 0]) * (1 - y - part[:, 1])))
    return cv2.filter2D(image, -1, line / len(points))


class Scenery:
    """Background and gate colour fixed by the seed; exposure in s.

    A place replaces the background, and what is nearer in it hides the gates.
    The look "red", not for places, has red gates with marks before a dark world,
    and a track line from where the first call with gates is made through those gates.
    """

    def __init__(self, seed, exposure=0.0, place=None, look=None):
        if look not in (None, "red"):
            raise ValueError(f"unknown look: {look}")
        self._seed = seed
        self._red = look == "red"
        self._exposure = exposure
        self._place = place
        self._last = None
        self._line = None
        self._marks = {}
        # A stream of its own: default_rng(seed) is the one that lays out the course.
        self._rng = np.random.default_rng([seed, 3])
        self._pattern = background(self._rng, TEST_STYLES[self._rng.integers(len(TEST_STYLES))])
        color = COLORS[self._rng.integers(len(COLORS))] + self._rng.integers(-40, 41, 3)
        self._color = np.clip(color, 0, 255)
        if self._red:
            self._pattern = dark_world(self._rng)
        self._rays = _body_rays()

    def draw(self, gates, position, attitude):
        """BGR image of the gates as the drone's camera sees them."""
        if self._place:
            image, distance = self._place.draw(position, attitude)
        else:
            turn = Rotation.from_quat(np.roll(attitude, -1)).as_matrix()
            # cv2 rather than `@`: a multithreaded BLAS is too slow here.
            north, east, down = cv2.split(cv2.transform(self._rays, turn))
            columns = (np.arctan2(east, north) / np.pi + 1) * (_AROUND * WIDTH / 2)
            rows = (np.arcsin(np.clip(down, -1, 1)) / np.pi + 0.5) * (_DOWN * HEIGHT)
            image = cv2.remap(self._pattern, columns, rows, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_WRAP)
        if self._red and self._line is None and gates:
            self._line = track_line(position + np.array([0.0, 0.0, 0.6]), gates)
        farthest_first = sorted(gates, key=lambda g: -np.linalg.norm(g.center - position))
        for gate in with_line(image, farthest_first, self._line if gates else None, position,
                              attitude):
            if self._red:
                # The gate's own numbers, so that its marks are the same in every image.
                own = int.from_bytes(np.append(gate.center, gate.yaw).tobytes(), "little")
                red_gate(image, gate, position, attitude,
                         np.random.default_rng([self._seed, own]), self._marks.setdefault(own, {}))
                continue
            if self._place:
                depth = project(gate.center[None], position, attitude)[1][0]
            for polygon, shade in zip(bar_outlines(gate, position, attitude), _SHADES):
                points = np.round(polygon * 16).astype(np.int32)
                if not self._place:
                    cv2.fillConvexPoly(image, points, (self._color * shade).tolist(),
                                       cv2.LINE_AA, 4)
                    continue
                mask = np.zeros((HEIGHT, WIDTH), np.uint8)
                cv2.fillConvexPoly(mask, points, 255, cv2.LINE_AA, 4)
                x, y, wide, tall = cv2.boundingRect(mask)
                box = np.s_[y:y + tall, x:x + wide]
                cover = (mask[box] / 255 * (distance[box] > depth))[..., None]
                image[box] = image[box] * (1 - cover) + self._color * shade * cover
        if self._exposure and self._last is not None:
            ahead = ned_offsets(np.array([[0.0, 0.0, 1.0]]), attitude)
            was = project(ahead, np.zeros(3), self._last)[0][0]
            # Images come 30 times per second.
            image = _motion_blur(image, ((WIDTH / 2, HEIGHT / 2) - was) * 30 * self._exposure)
        self._last = np.array(attitude)
        return camera_effects(self._rng, image)
