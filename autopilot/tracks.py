"""Competition tracks: the layout known before the start, and the course that is flown."""

import numpy as np

from autopilot.course import Course, Gate, wide_course

# The first online qualifier. Source: github.com/click-b8/ai-grandprix-, course_gates_cm.json
# (MIT): the spawn and the gates in cm, x ahead, y right, z up, flown towards -x; read out of the
# official simulator by that team. Open: not known if a position is the middle of the opening (we
# use it as such). Ours: all gates face the direction of flight; the lowest is 2 m above ground.
_SPAWN = (55220, 9930, 7729)
_QUALIFIER1 = (
    (52889.58, 9840.01, 7780), (50530, 9630, 7270), (47760, 10000, 6410),
    (44070, 9370, 5320), (41670, 9800, 5241.24), (39300, 9440, 5180))

# The physical qualifier, one lap. Source: the organizers' table as written down in
# github.com/etienne-sasenarine/ai-grand-prix, docs/campaign/SPEC.md section 5: x (east) and
# y (north) in m, the height of the opening's centre, the heading of flight in degrees from north.
# Open: the heights and the order of the double gate (the two passes at one place, the upper first)
# are that team's reading. Ours: the start, 6.65 m before the first gate at its height.
_CALIFORNIA_START = (3.66, 22.0, 1.35)
_CALIFORNIA = (
    (3.66, 28.65, 1.35, 0), (4.88, 38.40, 1.35, 0), (12.19, 45.11, 1.35, 90),
    (21.95, 38.10, 1.35, 180), (20.12, 28.96, 1.35, 215), (12.50, 24.08, 1.35, 90),
    (21.49, 17.80, 1.35, 180), (18.29, 10.97, 1.35, 215),
    (12.10, 5.27, 4.05, 180), (12.10, 5.27, 1.35, 0),
    (3.96, 16.76, 1.35, 0))

# The indoor track of gate-race-sim, gate_race/tracks/hall.json: north, east, down in m, yaw in rad.
_HALL_START = (0.0, 0.0, -1.5)
_HALL = (
    (8.0, -1.2, -1.8, -0.037), (16.0, -0.6, -2.6, 0.28), (23.2, 3.2, -3.4, 0.856),
    (26.0, 11.0, -2.4, 1.679), (21.6, 18.0, -1.6, 2.724), (13.7, 16.6, -2.6, 2.992),
    (6.5, 20.3, -3.6, 3.114), (-0.9, 17.0, -2.6, -2.165), (-1.2, 8.8, -1.7, -1.051),
    (6.2, 4.8, -3.0, -0.496))


def _ned(point):
    """A point of the first qualifier's source in m: the flight is north."""
    x, y, z = point
    return np.array(((_SPAWN[0] - x) / 100, (_SPAWN[1] - y) / 100,
                     (_QUALIFIER1[-1][2] - z) / 100 - 2.0))


def _wrap(yaw):
    return float((yaw + np.pi) % (2 * np.pi) - np.pi)


# Name: the start and the gates, in NED m with the ground at zero; the drone starts heading north.
TRACKS = {
    "qualifier1": (_ned(_SPAWN), tuple(Gate(_ned(p), 0.0) for p in _QUALIFIER1)),
    "california": (
        np.array((_CALIFORNIA_START[1], _CALIFORNIA_START[0], -_CALIFORNIA_START[2])),
        tuple(Gate(np.array((north, east, -height)), _wrap(np.radians(heading)))
              for east, north, height, heading in _CALIFORNIA)),
    "hall": (np.array(_HALL_START),
             tuple(Gate(np.array(gate[:3]), gate[3]) for gate in _HALL)),
}

NAMES = tuple(sorted((*TRACKS, "wide")))


def track(name, seed):
    """The rough layout (gates from the start) and the course, whose gates the seed moves.

    Up to 0.5 m sideways, 0.2 m in height and 0.08 rad; passes at one place move together.
    "wide" has no layout (None): its course is `wide_course(seed)`.
    """
    if name == "wide":
        return None, wide_course(seed)
    start, gates = TRACKS[name]
    rng = np.random.default_rng([seed, 4])
    moves, moved = {}, []
    for gate in gates:
        place = tuple(gate.center[:2])
        if place not in moves:
            far, way = rng.uniform(0, 0.5), rng.uniform(-np.pi, np.pi)
            moves[place] = (np.array((far * np.cos(way), far * np.sin(way),
                                      rng.uniform(-0.2, 0.2))), rng.uniform(-0.08, 0.08))
        shift, turn = moves[place]
        moved.append(Gate(gate.center + shift, _wrap(gate.yaw + turn)))
    layout = tuple(Gate(gate.center - start, gate.yaw) for gate in gates)
    return layout, Course(start, 0.0, tuple(moved))
