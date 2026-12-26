"""Random gate images with exact labels, for training and testing the detector."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.camera import (HEIGHT, NEAR, WIDTH, _camera_frame, _clip, _pixels, bar_outlines,
                              project)
from autopilot.course import OPENING, OUTER, Gate

TRAIN_STYLES = ("noise", "gradient", "flat")
TEST_STYLES = ("checker", "mosaic")

COLORS = np.array([(0, 140, 255), (30, 30, 230), (230, 120, 20), (60, 200, 60), (230, 230, 230)])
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


def background(rng, style):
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


def camera_effects(rng, image):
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


def _blocks(rng, u, v, cell, columns, rows, fill):
    """Cells (u0, v0, u1, v1) of a random block pattern with its top left at (u, v)."""
    row, column = np.nonzero(rng.random((rows, columns)) < fill)
    low = np.stack((u + column * cell[0], v + row * cell[1]), axis=1)
    return list(np.hstack((low, low + cell)))


def _line(rng, u, v, width, height):
    """A made-up word: letters of 3 by 5 blocks filling `width` from (u, v)."""
    count = max(int(width / (0.8 * height) + rng.uniform(-0.5, 0.5)), 2)
    step = width / count
    cell = np.array((0.78 * step / 3, height / 5))
    return [r for i in range(count)
            for r in _blocks(rng, u + i * step, v, cell, 3, 5, rng.uniform(0.55, 0.75))]


def _marks(rng):
    """White rectangles (u0, v0, u1, v1) on the bars, in metres right and down of the centre."""
    inner, outer = OPENING / 2, OUTER / 2
    height, width = rng.uniform(0.34, 0.45), rng.uniform(2.1, 2.55)
    marks = _line(rng, -width / 2, -(inner + outer + height) / 2, width, height)
    for side in (-1, 1):
        if rng.random() < 0.8:  # a column of small squares
            cell, columns = rng.uniform(0.06, 0.11), int(rng.integers(2, 5))
            rows = int(rng.uniform(0.9, 1.35) / cell)
            u = side * (inner + outer) / 2 - columns * cell / 2
            row, column = np.indices((rows, columns)).reshape(2, -1)
            keep = ((row + column) % 2 == 0) & (rng.random(rows * columns) < 0.9)
            low = np.stack((u + column[keep] * cell, (row[keep] - rows / 2) * cell), axis=1)
            marks += list(np.hstack((low, low + cell)))
        else:  # short lines of small print
            for v in np.arange(-0.6, 0.6, rng.uniform(0.16, 0.3)):
                wide = rng.uniform(0.2, 0.42)
                marks += _line(rng, side * (inner + outer) / 2 - wide / 2, v, wide, 0.09)
    u = -rng.uniform(0.95, 1.2)
    while u < 0.65:  # a row of smaller words
        wide, tall = rng.uniform(0.35, 0.7), rng.uniform(0.11, 0.2)
        marks += _line(rng, u, (inner + outer - tall) / 2, wide, tall)
        u += wide + rng.uniform(0.1, 0.3)
    return np.array(marks)


def _rectangles(rects):
    """Corners (N, 4, 2) of rectangles (u0, v0, u1, v1)."""
    return np.asarray(rects)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)


def red_gate(image, gate, position, attitude, rng, cache=None):
    """Draws a red gate with white marks on its bars into the image.

    A `cache` dict keeps the marks of this gate; its `rng` then has to start the same every time.
    """
    red = np.array([rng.uniform(0, 40), rng.uniform(20, 75), rng.uniform(210, 255)])
    outlines = bar_outlines(gate, position, attitude)
    # A race has many gates that are out of view; their marks would only cost time.
    if not any((p.max(axis=0) >= 0).all() and (p.min(axis=0) < (WIDTH, HEIGHT)).all()
               for p in outlines):
        return
    for polygon in outlines:
        points = np.round(polygon * 16).astype(np.int32)
        cv2.fillConvexPoly(image, points, (red * rng.uniform(0.8, 1.0)).tolist(), cv2.LINE_AA, 4)
    # The bars in front of the camera decide how many numbers `rng` has given so far.
    paints = None if cache is None else cache.get(len(outlines))
    if paints is None:
        paints = _paints(gate, rng)
        if cache is not None:
            cache[len(outlines)] = paints
    for points, color in paints:
        quads = _camera_frame(points, position, attitude).reshape(-1, 4, 3)
        front = (quads[..., 2] >= NEAR).all(axis=1)
        whole = _pixels(quads[front].reshape(-1, 3)).reshape(-1, 4, 2)
        polygons = list(np.round(whole * 16).astype(np.int32))
        polygons += [np.round(_pixels(p) * 16).astype(np.int32)
                     for p in map(_clip, quads[~front]) if len(p)]
        # All at once: one call per mark would be too slow. No two marks overlap.
        if polygons:
            cv2.fillPoly(image, polygons, color, cv2.LINE_AA, 4)


def _paints(gate, rng):
    """The marks of a red gate: (NED corners (4 N, 3), color) of each group of rectangles."""
    top_left, top_right, _, bottom_left = gate.corners(2)
    axes = np.array((top_right - top_left, bottom_left - top_left)) / 2
    paints = []

    def paint(rects, color):
        paints.append((gate.center + _rectangles(rects).reshape(-1, 2) @ axes, color))

    if rng.random() < 0.6:
        a, b = OPENING / 2, OPENING / 2 + rng.uniform(0.025, 0.05)
        paint([(-b, -b, b, -a), (-b, a, b, b), (-b, -a, -a, a), (a, -a, b, a)],
              (0.0, rng.uniform(110, 170), 255.0))
    paint(_marks(rng), [rng.uniform(215, 255)] * 3)
    return paints


def track_line(start, gates):
    """Left and right edge (N, 3) of the track line: from `start` through the gates in order."""
    low = np.array([0.0, 0.0, 0.6])
    points = [np.asarray(start, float), *[g.center + low for g in gates]]
    first = np.arctan2(*(points[1] - points[0])[[1, 0]])
    yaws = [first, *[g.yaw for g in gates]]
    ahead = [np.array([np.cos(y), np.sin(y), 0.0]) for y in yaws]
    path, way = [], []
    for a, b, u, v in zip(points, points[1:], ahead, ahead[1:]):
        length = np.linalg.norm(b - a)
        t = np.linspace(0, 1, max(4, int(length / 0.7)), endpoint=False)[:, None]
        path.append((2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * length * u
                    + (3 * t**2 - 2 * t**3) * b + (t**3 - t**2) * length * v)
        way.append(6 * (t**2 - t) * (a - b) + (3 * t**2 - 4 * t + 1) * length * u
                   + (3 * t**2 - 2 * t) * length * v)
    path = np.vstack((*path, points[-1]))
    way = np.vstack((*way, ahead[-1]))
    side = np.stack((-way[:, 1], way[:, 0], 0 * way[:, 0]), axis=1)
    # Where the line runs straight up there is no side, and it narrows to a point.
    side *= 0.7 / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    return path - side, path + side


def _line_pieces(edges, position, attitude):
    """The segments of the line in view: distance in m, outline and the two edge lines."""
    left, right = edges
    middle = (left[:-1] + right[:-1] + left[1:] + right[1:]) / 4
    distance = np.linalg.norm(middle - position, axis=1)
    l, r = (_camera_frame(edge, position, attitude) for edge in edges)
    quads = np.stack((l[:-1], l[1:], r[1:], r[:-1]), axis=1)
    front = quads[..., 2] >= NEAR
    whole = front.all(axis=1)
    # All segments wholly in front of the camera at once: one at a time would be too slow.
    pixels, widths = np.zeros((len(quads), 4, 2)), np.zeros((len(quads), 2), int)
    pixels[whole] = _pixels(quads[whole].reshape(-1, 3)).reshape(-1, 4, 2)
    widths[whole] = np.clip(14 / quads[whole][:, [[0, 1], [3, 2]], 2].mean(axis=2), 1, 7)
    points = np.round(pixels * 16).astype(np.int32)
    out = whole & ((pixels.max(axis=1) < 0).any(axis=1)
                   | (pixels.min(axis=1) > (WIDTH, HEIGHT)).any(axis=1))
    pieces = []
    for i in np.flatnonzero(front.any(axis=1) & ~out):
        if whole[i]:
            lines = [(points[i, [0, 1]], int(widths[i, 0])), (points[i, [3, 2]], int(widths[i, 1]))]
            pieces.append((distance[i], points[i], lines))
            continue
        outline = _pixels(_clip(quads[i]))
        if (outline.max(axis=0) < 0).any() or (outline.min(axis=0) > (WIDTH, HEIGHT)).any():
            continue
        lines = []
        for edge in (l, r):
            part = edge[i:i + 2]
            if not (part[:, 2] >= NEAR).all():
                part = _clip(part)
            if len(part):
                width = int(np.clip(14 / part[:, 2].mean(), 1, 7))
                lines.append((np.round(_pixels(part) * 16).astype(np.int32), width))
        pieces.append((distance[i], np.round(outline * 16).astype(np.int32), lines))
    return pieces


def _draw_line(image, pieces, near, far):
    """Draws the stretches of the line that are between `near` and `far` m from the drone."""
    chosen = [piece for piece in pieces if near < piece[0] <= far]
    if not chosen:
        return
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for _, outline, _ in chosen:
        cv2.fillConvexPoly(mask, outline, 255, cv2.LINE_AA, 4)
    # One blend for the whole stretch, so that its pieces do not add up.
    x, y, wide, tall = cv2.boundingRect(mask)
    if wide:
        box = image[y:y + tall, x:x + wide]
        half = cv2.addWeighted(box, 0.5, np.full_like(box, (170, 130, 10)), 0.5, 0)
        cv2.copyTo(half, mask[y:y + tall, x:x + wide], box)
    for _, _, lines in chosen:
        for points, width in lines:
            cv2.polylines(image, [points], False, (250, 220, 40), width, cv2.LINE_AA, 4)


def with_line(image, gates, edges, position, attitude):
    """Yields the gates, given farthest first, and draws the line between them by distance."""
    pieces = _line_pieces(edges, position, attitude) if edges else []
    far = np.inf
    for gate in gates:
        if edges:
            near = np.linalg.norm(gate.center - position)
            _draw_line(image, pieces, near, far)
            far = near
        yield gate
    _draw_line(image, pieces, -1.0, far)


def dark_world(rng):
    """A nearly black image with outlined dark blocks, sometimes a tiled floor."""
    image = np.full((HEIGHT, WIDTH, 3), rng.integers(0, 12), np.uint8)
    middle = rng.uniform((0.2 * WIDTH, 0.2 * HEIGHT), (0.8 * WIDTH, 0.8 * HEIGHT))

    def fill(points, shade, line):
        points = np.round(points).astype(np.int32)
        cv2.fillConvexPoly(image, points, [shade] * 3, cv2.LINE_AA)
        cv2.polylines(image, [points], True, [line] * 3, 1, cv2.LINE_AA)

    if rng.random() < 0.5:  # a floor of tiles running to the horizon
        line, shade = int(rng.integers(30, 80)), int(rng.integers(12, 35))
        tile = rng.uniform(0.5, 1.5)
        for row in range(14, 0, -1):
            for column in range(-12, 12):
                corners = np.array([(column, row), (column + 1, row), (column + 1, row + 1),
                                    (column, row + 1)]) * tile
                points = middle + 320 * np.stack((corners[:, 0], 1.5 + 0 * corners[:, 1]),
                                                 axis=1) / corners[:, 1:]
                fill(points, shade if (row + column) % 2 else shade // 3, line)
    sizes = np.sort(rng.uniform(8, 110, rng.integers(30, 80)))
    for size in sizes:
        center = rng.uniform((0, 0), (WIDTH, HEIGHT))
        half = size * rng.uniform(0.3, 1.0, 2)
        front = center + half * ((-1, -1), (1, -1), (1, 1), (-1, 1))
        back = middle + (front - middle) * rng.uniform(0.6, 0.9)
        shade, line = int(rng.integers(5, 35)), int(rng.integers(55, 130))
        for i in range(4):
            face = np.array((front[i], front[(i + 1) % 4], back[(i + 1) % 4], back[i]))
            # Only the sides that face the middle of the view are seen.
            if (middle - center) @ ((front[i] + front[(i + 1) % 4]) / 2 - center) > 0:
                fill(face, shade // 2, line)
        fill(front, shade, line)
        for _ in range(rng.integers(0, 3)):
            panel = center + (front - center) * rng.uniform(0.2, 0.8, 2)
            fill(panel, shade, line * 2 // 3)
    return image


def scene(seed, test=False, look=None):
    """The same Scene every time; test scenes have other seeds and background styles."""
    if look not in (None, "red"):
        raise ValueError(f"unknown look: {look}")
    rng = np.random.default_rng([seed, int(test)])
    red = look == "red" or (not test and rng.random() < 1 / 4)
    styles = TEST_STYLES if test else TRAIN_STYLES
    style = "red" if red else styles[rng.integers(len(styles))]
    yaw, pitch, roll = rng.uniform((-np.pi, -0.6, -0.6), (np.pi, 0.4, 0.6))
    attitude = np.roll(Rotation.from_euler("ZYX", (yaw, pitch, roll)).as_quat(), 1)
    if red:
        image = dark_world(rng)
    else:
        image = background(rng, style)
        _clutter(rng, image)

    gates = _gates(rng, yaw)
    edges = None
    if red and gates and rng.random() < 0.8:
        first = gates[-1]
        start = np.array([0.0, 0.0, 0.6])
        if rng.random() < 0.7:  # a random place before the nearest gate
            along = np.array([np.cos(first.yaw), np.sin(first.yaw), 0.0])
            across = np.array([-np.sin(first.yaw), np.cos(first.yaw), 0.0])
            start = (first.center - rng.uniform(1.5, 10) * along + rng.uniform(-2, 2) * across
                     + (0, 0, rng.uniform(0, 1.2)))
        edges = track_line(start, gates[::-1])

    drawn = []
    for gate in with_line(image, gates, edges, _ORIGIN, attitude):
        outlines = bar_outlines(gate, _ORIGIN, attitude)
        if red:
            red_gate(image, gate, _ORIGIN, attitude, rng)
        else:
            color = COLORS[rng.integers(len(COLORS))] + rng.integers(-40, 41, 3)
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
    return Scene(camera_effects(rng, image), attitude, tuple(labels), style)
