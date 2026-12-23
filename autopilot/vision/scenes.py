"""Random gate images with exact labels, for training and testing the detector."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, NEAR, WIDTH, bar_outlines, project
from autopilot.course import OPENING, Gate

TRAIN_STYLES = ("noise", "gradient", "flat")
TEST_STYLES = ("checker", "mosaic")

_COLORS = np.array([(0, 140, 255), (30, 30, 230), (230, 120, 20), (60, 200, 60), (230, 230, 230)])
_ORIGIN = np.zeros(3)
# Drawing fresh noise for every scene would cost more than all the rest.
_NOISE = np.random.default_rng(0).standard_normal(4 * HEIGHT * WIDTH * 3, dtype=np.float32)


@dataclass(frozen=True)
class Label:
    """One gate: pixels, and its pose relative to the drone."""

    corners: np.ndarray  # inner corners (4, 2): TL, TR, BR, BL as seen from the camera
    visible: np.ndarray  # (4,) bool: in the image and not hidden by a nearer gate
    center: np.ndarray  # pixel (2,)
    offset: np.ndarray  # centre minus drone position, NED m
    yaw: float  # heading through the gate away from the camera, rad


@dataclass(frozen=True)
class Scene:
    image: np.ndarray
    attitude: np.ndarray  # unit quaternion [w, x, y, z], body to NED
    labels: tuple[Label, ...]
    style: str


def _color(rng):
    return tuple(int(v) for v in rng.integers(0, 256, 3))


def _background(rng, style):
    base = rng.integers(10, 240, 3).astype(np.float32)
    image = np.full((HEIGHT, WIDTH, 3), base, np.float32)
    if style == "noise":
        texture = np.zeros((11, 18, 3), np.float32)
        for step in (40, 12, 4):
            size = (WIDTH // step + 2, HEIGHT // step + 2)
            texture = cv2.resize(texture, size, interpolation=cv2.INTER_CUBIC)
            texture += rng.uniform(5, 30) * rng.standard_normal(texture.shape, dtype=np.float32)
        image += cv2.resize(texture, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    elif style == "gradient":
        ramp = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None] * (
            rng.integers(0, 256, 3).astype(np.float32) - base)
        image += ramp[:, None]
    elif style == "checker":
        size = int(rng.integers(10, 60))
        rows, columns = np.ogrid[:HEIGHT, :WIDTH]
        odd = (rows // size + columns // size) % 2 == 1
        image[odd] += rng.uniform(20, 90)
    elif style == "mosaic":
        size = int(rng.integers(8, 48))
        cells = rng.standard_normal((HEIGHT // size + 1, WIDTH // size + 1, 3), dtype=np.float32)
        cells = cv2.resize(cells, None, fx=size, fy=size, interpolation=cv2.INTER_NEAREST)
        image += rng.uniform(10, 40) * cells[:HEIGHT, :WIDTH]
    return np.clip(image, 0, 255).astype(np.uint8)


def _clutter(rng, image):
    for _ in range(rng.integers(0, 14)):
        color, thickness = _color(rng), int(rng.integers(1, 14))
        p, q = ((int(rng.integers(WIDTH)), int(rng.integers(HEIGHT))) for _ in range(2))
        shape = rng.integers(4)
        if shape == 0:
            cv2.line(image, p, q, color, thickness)
        elif shape == 1:
            cv2.rectangle(image, p, q, color, thickness)
        elif shape == 2:
            cv2.circle(image, p, int(rng.integers(5, 80)), color, thickness)
        else:
            points = p + rng.integers(-150, 150, (4, 2))
            cv2.fillPoly(image, [points.astype(np.int32)], color)


def _gates(rng, heading):
    """Upright gates ahead of a drone at the origin, farthest first."""
    gates = []
    for i in range(rng.integers(0, 5)):
        distance = rng.uniform(1.5, 8) if i == 0 else rng.uniform(5, 30)
        bearing = heading + rng.uniform(-0.7, 0.7)
        center = np.array([distance * np.cos(bearing), distance * np.sin(bearing),
                           rng.uniform(-2, 2)])
        yaw = (bearing + rng.uniform(-1.1, 1.1) + np.pi) % (2 * np.pi) - np.pi
        if all(np.linalg.norm(center - g.center) > 3.5 for g in gates):
            gates.append(Gate(center, float(yaw)))
    return sorted(gates, key=lambda g: -np.linalg.norm(g.center))


def _camera_effects(rng, image):
    """Motion blur, brightness, noise and JPEG compression."""
    if rng.random() < 0.5:
        half = int(rng.integers(1, 4))
        angle = rng.uniform(0, np.pi)
        end = np.round(half * np.array([np.cos(angle), np.sin(angle)])).astype(int)
        kernel = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
        # Symmetric about the middle, so the blur does not move the corners.
        cv2.line(kernel, (half - end).tolist(), (half + end).tolist(), 1.0)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    start = rng.integers(_NOISE.size - image.size)
    noise = _NOISE[start:start + image.size].reshape(image.shape)
    image = cv2.addWeighted(image, rng.uniform(0.4, 1.4), noise, rng.uniform(1, 10), 0,
                            dtype=cv2.CV_8U)
    quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 96))]
    return cv2.imdecode(cv2.imencode(".jpg", image, quality)[1], cv2.IMREAD_COLOR)


def scene(seed, test=False):
    """The same Scene every time; test scenes have other seeds and background styles."""
    rng = np.random.default_rng([seed, int(test)])
    styles = TEST_STYLES if test else TRAIN_STYLES
    style = styles[rng.integers(len(styles))]
    yaw, pitch, roll = rng.uniform((-np.pi, -0.6, -0.6), (np.pi, 0.4, 0.6))
    attitude = np.roll(Rotation.from_euler("ZYX", (yaw, pitch, roll)).as_quat(), 1)
    image = _background(rng, style)
    _clutter(rng, image)

    drawn = []
    for gate in _gates(rng, yaw):
        outlines = bar_outlines(gate, _ORIGIN, attitude)
        color = _COLORS[rng.integers(len(_COLORS))] + rng.integers(-40, 41, 3)
        for polygon in outlines:
            shade = np.clip(color * rng.uniform(0.6, 1.1), 0, 255).tolist()
            points = np.round(polygon * 16).astype(np.int32)
            cv2.fillConvexPoly(image, points, shade, cv2.LINE_AA, 4)
        drawn.append((gate, [polygon.astype(np.float32) for polygon in outlines]))

    labels = []
    for i, (gate, _) in enumerate(drawn):
        corners, depth = project(gate.corners(OPENING), _ORIGIN, attitude)
        if (depth <= NEAR).any():
            continue
        nearer = [polygon for _, outlines in drawn[i + 1:] for polygon in outlines]
        visible = np.array([
            0 <= u < WIDTH and 0 <= v < HEIGHT
            and all(cv2.pointPolygonTest(p, (float(u), float(v)), False) < 0 for p in nearer)
            for u, v in corners
        ])
        center = project(gate.center[None], _ORIGIN, attitude)[0][0]
        labels.append(Label(corners, visible, center, gate.center, gate.yaw))
    return Scene(_camera_effects(rng, image), attitude, tuple(labels), style)
