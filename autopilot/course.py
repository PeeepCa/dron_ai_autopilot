"""Gate courses in NED metres and the pass and hit checks that judge a flight."""

from dataclasses import dataclass
from itertools import count
from math import cos, inf, sin

import numpy as np

OUTER = 2.7
OPENING = 1.5
DEPTH = 0.26
DRONE_RADIUS = 0.215
# Over twice the 1.91 m from a gate's centre to its farthest corner.
CLEARANCE = 4.0


@dataclass(frozen=True)
class Gate:
    """Square gate; yaw is the heading in which it is flown through."""

    center: np.ndarray
    yaw: float

    def corners(self, size):
        """Top-left, top-right, bottom-right, bottom-left as seen on approach."""
        right = np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0])
        down = np.array([0.0, 0.0, 1.0])
        signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        return np.array([self.center + size / 2 * (r * right + d * down) for r, d in signs])


@dataclass(frozen=True)
class Course:
    start: np.ndarray
    start_yaw: float
    gates: tuple[Gate, ...]


def _distance2(p, q, lo, hi):
    """Smallest squared distance from segment pq to the box from lo to hi."""
    axes = [(a, b - a, l, h) for a, b, l, h in zip(p, q, lo, hi)]
    # Between these cuts the squared distance is one quadratic in t.
    cuts = [0.0, 1.0]
    for a, v, l, h in axes:
        if v:
            cuts += [t for t in ((l - a) / v, (h - a) / v) if 0 < t < 1]
    cuts.sort()
    best = inf
    for t0, t1 in zip(cuts, cuts[1:]):
        mid = (t0 + t1) / 2
        outside = []
        for a, v, l, h in axes:
            if a + mid * v < l:
                outside.append((a - l, v))
            elif a + mid * v > h:
                outside.append((a - h, v))
        vv = sum(v * v for _, v in outside)
        t = min(max(-sum(o * v for o, v in outside) / vv, t0), t1) if vv else t0
        best = min(best, sum((o + t * v) ** 2 for o, v in outside))
    return best


def _bar(right0, right1, down0, down1):
    return (-DEPTH / 2, right0, down0), (DEPTH / 2, right1, down1)


_O, _I = OUTER / 2, OPENING / 2
# The frame in gate axes (along, right, down).
_BARS = (_bar(-_O, -_I, -_O, _O), _bar(_I, _O, -_O, _O),
         _bar(-_I, _I, -_O, -_I), _bar(-_I, _I, _I, _O))
# No point farther than this from a gate's centre can touch it.
_REACH2 = (np.linalg.norm((_O, _O, DEPTH / 2)) + DRONE_RADIUS) ** 2


class Tracker:
    """Follows a flight through a course, one straight step at a time."""

    def __init__(self, course):
        self.next_gate = 0
        self._gates = [(g.center.tolist(), cos(g.yaw), sin(g.yaw)) for g in course.gates]

    @property
    def finished(self):
        return self.next_gate == len(self._gates)

    def update(self, p0, p1):
        """Return "pass", "gate hit", "ground hit" or None for the step p0 to p1."""
        p0, p1 = p0.tolist(), p1.tolist()
        if max(p0[2], p1[2]) >= -DRONE_RADIUS:
            return "ground hit"
        event = None
        for i, (center, c, s) in enumerate(self._gates):
            if _distance2(p0, p1, center, center) > _REACH2:
                continue
            a, b = [
                (x * c + y * s, y * c - x * s, z)
                for x, y, z in ([u - v for u, v in zip(p, center)] for p in (p0, p1))
            ]
            if any(_distance2(a, b, lo, hi) <= DRONE_RADIUS**2 for lo, hi in _BARS):
                return "gate hit"
            if i == self.next_gate and a[0] < 0 <= b[0]:
                t = a[0] / (a[0] - b[0])
                if all(abs(a[k] + t * (b[k] - a[k])) < _I for k in (1, 2)):
                    event = "pass"
        if event:
            self.next_gate += 1
        return event


def random_course(seed, n_gates=10):
    """Course fixed by the seed: 8 to 12 m legs, turns up to 45 degrees."""
    rng = np.random.default_rng(seed)
    while True:
        start = np.array([0.0, 0.0, -rng.uniform(1.5, 3.0)])
        start_yaw = heading = rng.uniform(-np.pi, np.pi)
        points, gates = [start], []
        for _ in range(100 * n_gates):
            turn = rng.uniform(-np.pi / 4, np.pi / 4) if gates else 0.0
            length = rng.uniform(8.0, 12.0)
            height = rng.uniform(1.5, 3.0)
            yaw = heading + turn
            flat = np.sqrt(length**2 - (-height - points[-1][2]) ** 2)
            center = np.array([
                points[-1][0] + flat * np.cos(yaw),
                points[-1][1] + flat * np.sin(yaw),
                -height,
            ])
            # The new gate against earlier legs, then earlier gates against the new leg.
            near = any(
                _distance2(a, b, center, center) < CLEARANCE**2
                for a, b in zip(points, points[1:])
            ) or any(
                _distance2(points[-1], center, p, p) < CLEARANCE**2 for p in points[1:-1]
            )
            if near:
                continue
            heading = yaw
            points.append(center)
            gates.append(Gate(center, float((yaw + np.pi) % (2 * np.pi) - np.pi)))
            if len(gates) == n_gates:
                return Course(start, float((start_yaw + np.pi) % (2 * np.pi) - np.pi), tuple(gates))


def _wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def way(gate, origin, heading, bend=100.0, turned=75.0):
    """Length of the way from origin to the front of the gate, or None if that is no way on.

    None under 4 m, over `bend` degrees off the heading (radians), or with the gate turned over
    `turned` degrees from the way.
    """
    leg = gate.center - origin
    length, bearing = np.linalg.norm(leg), np.arctan2(leg[1], leg[0])
    if (
        length > 4
        and abs(_wrap(bearing - heading)) < np.radians(bend)
        and abs(_wrap(gate.yaw - bearing)) < np.radians(turned)
    ):
        return length
    return None


def _wide_try(seed):
    """Twelve gates with 6 to 30 m legs, or None if they do not fit."""
    rng = np.random.default_rng([seed, 10])
    start = np.array([0.0, 0.0, -rng.uniform(1.5, 4.0)])
    start_yaw = heading = rng.uniform(-np.pi, np.pi)
    points, gates = [start], []
    for _ in range(100 * 12):
        bend = rng.uniform(-1, 1) if gates else 0.0
        length = rng.uniform(6.0, 30.0)
        bearing = heading + np.radians(60) * bend
        yaw = bearing + np.radians(50) * rng.uniform(-1, 1) * (1 if gates else 0.3)
        down = -rng.uniform(1.5, 5.0)
        if abs(down - points[-1][2]) > 0.25 * length:
            continue
        flat = np.sqrt(length * length - (down - points[-1][2]) ** 2)
        center = np.array([points[-1][0] + flat * np.cos(bearing),
                           points[-1][1] + flat * np.sin(bearing), down])
        near = any(
            _distance2(a, b, center, center) < (CLEARANCE + 1) ** 2
            for a, b in zip(points, points[1:])
        ) or any(
            _distance2(points[-1], center, p, p) < (CLEARANCE + 1) ** 2 for p in points[1:-1]
        )
        if near:
            continue
        heading = yaw
        points.append(center)
        gates.append(Gate(center, _wrap(yaw)))
        if len(gates) == 12:
            return Course(start, _wrap(start_yaw), tuple(gates))
    return None


def _clear(course):
    """Is every next gate 2 m nearer than any other that could be flown to, from either side?"""
    origin, heading = course.start, course.start_yaw
    for i, gate in enumerate(course.gates):
        length = way(gate, origin, heading)
        if length is None:
            return False
        for other in course.gates[:i] + course.gates[i + 1:]:
            for side in (other, Gate(other.center, other.yaw + np.pi)):
                rival = way(side, origin, heading)
                if rival is not None and rival < length + 2:
                    return False
        origin, heading = gate.center, gate.yaw
    return True


def wide_course(seed):
    """Course fixed by the seed: 12 gates, 6 to 30 m apart, whose order can be seen."""
    for attempt in count(seed * 1000):
        course = _wide_try(attempt)
        if course and _clear(course):
            return course
