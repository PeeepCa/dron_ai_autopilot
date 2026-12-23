"""Gates only partly in view: two or three corners and the centre they point to."""

from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from autopilot.camera import HEIGHT, WIDTH, F, ned_offsets
from autopilot.vision import pose
from autopilot.vision.detector import STRIDE, VECTOR

THRESHOLD = 0.6  # lowest heatmap score of a corner (D46)
PEAKS = 8  # most corners of one kind taken from a frame
MIDDLE = (WIDTH / 2, HEIGHT / 2)


def _peaks(raw, full):
    """(kind, point, centre, size, score) of each corner no full detection uses."""
    heat = 1 / (1 + np.exp(-raw[:4]))
    found = []
    for k in range(4):
        top = cv2.dilate(heat[k], np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero((heat[k] == top) & (heat[k] >= THRESHOLD))
        for i in np.argsort(-heat[k, ys, xs])[:PEAKS]:
            y, x = ys[i], xs[i]
            point = (np.array([x, y]) + 0.5 + raw[4 + 2 * k : 6 + 2 * k, y, x]) * STRIDE
            vector = raw[12 + 2 * k : 14 + 2 * k, y, x] * VECTOR
            size = np.linalg.norm(vector)
            if size > 12 and not any(np.hypot(*(d.corners[k] - point)) < 4 for d in full):
                found.append((k, point, point + vector, size, heat[k, y, x]))
    return sorted(found, key=lambda peak: -peak[4])


def partial(raw, full):
    """Gates of 2 or 3 corners as (names, points, centre), from raw output and full detections."""
    peaks = _peaks(raw, full)
    candidates = []
    for count in (3, 2):
        for chosen in combinations(range(len(peaks)), count):
            names = {peaks[i][0] for i in chosen}
            if len(names) < count or names in ({0, 2}, {1, 3}):
                continue
            centres = np.array([peaks[i][2] for i in chosen])
            sizes = np.array([peaks[i][3] for i in chosen])
            centre, size = centres.mean(axis=0), sizes.mean()
            spread = np.linalg.norm(centres - centre, axis=1).max()
            if spread < max(5, 0.2 * size) and sizes.min() > 0.5 * sizes.max():
                candidates.append((-count, spread / size, chosen, centre))

    # Three corners before two, then by agreement; each corner is used once.
    found, used = [], set()
    for _, _, chosen, centre in sorted(candidates, key=lambda c: c[:2]):
        if used.isdisjoint(chosen):
            used.update(chosen)
            names = np.array([peaks[i][0] for i in chosen])
            points = np.array([peaks[i][1] for i in chosen])
            found.append((names, points, centre))
    return found


def locate_partial(names, points, centre, attitude):
    """NED offset from the drone and yaw of an upright gate, None if no finite pose exists."""
    pixels = np.vstack((points, centre))
    if not np.isfinite(pixels).all():
        return None
    axes = ned_offsets(np.eye(3), attitude)
    sight = ned_offsets(np.array([(*(centre - MIDDLE) / F, 1.0)]), attitude)[0]
    heading = np.arctan2(sight[1], sight[0])
    weight = np.r_[np.ones(len(points)), 0.3][:, None]  # the predicted centre is rougher

    def error(q):
        ned = np.vstack((q[:3] + pose._offsets(q[3])[names], q[:3]))
        x = ned @ axes.T
        projected = F * x[:, :2] / np.maximum(x[:, 2:], 0.05) + MIDDLE
        # A weak pull of the yaw towards the line of sight.
        return np.r_[((projected - pixels) * weight).ravel(), 0.8 * np.sin((q[3] - heading) / 2)]

    size = np.linalg.norm(points - centre, axis=1).mean()
    start = sight * F * np.linalg.norm(pose._SQUARE[0]) / size
    fits = [
        least_squares(error, (*start, yaw), max_nfev=15)
        for yaw in (heading - 0.5, heading + 0.5)
    ]
    best = min(fits, key=lambda fit: fit.cost)
    turned = (best.x[3] - heading + np.pi) % (2 * np.pi) - np.pi
    if best.cost > 20 or abs(turned) > 1.5:
        return None
    return best.x[:3], best.x[3]
