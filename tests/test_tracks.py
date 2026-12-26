import numpy as np
import pytest

from autopilot import tracks
from autopilot.course import OPENING, Course, wide_course
from autopilot.tracks import TRACKS, track

NAMES = ("qualifier1", "california", "hall")

# click-b8/ai-grandprix-, course_gates_cm.json: the spawn, then the gates, in cm with x ahead,
# y right and z up. It is flown towards -x.
QUALIFIER1 = np.array([
    (55220, 9930, 7729),
    (52889.58, 9840.01, 7780), (50530, 9630, 7270), (47760, 10000, 6410),
    (44070, 9370, 5320), (41670, 9800, 5241.24), (39300, 9440, 5180)]) / 100
# etienne-sasenarine/ai-grand-prix, docs/campaign/SPEC.md section 5: x (east) and y (north) in m,
# the height of the opening's centre, and the heading of flight clockwise from north in degrees.
# The double gate is passed twice, the upper opening first.
CALIFORNIA = np.array([
    (3.66, 28.65, 1.35, 0), (4.88, 38.40, 1.35, 0), (12.19, 45.11, 1.35, 90),
    (21.95, 38.10, 1.35, 180), (20.12, 28.96, 1.35, 215), (12.50, 24.08, 1.35, 90),
    (21.49, 17.80, 1.35, 180), (18.29, 10.97, 1.35, 215),
    (12.10, 5.27, 4.05, 180), (12.10, 5.27, 1.35, 0),
    (3.96, 16.76, 1.35, 0)])
DOUBLE = (8, 9)  # the passes through the double gate
# gate-race-sim, gate_race/tracks/hall.json: the start and the gates in NED m, yaws in rad.
HALL_START = (0.0, 0.0, -1.5)
HALL = np.array([  # north, east, down, yaw
    (8.0, -1.2, -1.8, -0.037), (16.0, -0.6, -2.6, 0.28), (23.2, 3.2, -3.4, 0.856),
    (26.0, 11.0, -2.4, 1.679), (21.6, 18.0, -1.6, 2.724), (13.7, 16.6, -2.6, 2.992),
    (6.5, 20.3, -3.6, 3.114), (-0.9, 17.0, -2.6, -2.165), (-1.2, 8.8, -1.7, -1.051),
    (6.2, 4.8, -3.0, -0.496)])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def centres(gates):
    return np.array([gate.center for gate in gates])


def moves(name, seed):
    """How far each gate stands from the layout: centres (N, 3) in m and yaws (N,) in rad."""
    layout, course = track(name, seed)
    assert len(course.gates) == len(layout)
    offset = centres(course.gates) - course.start - centres(layout)
    turn = wrap(np.array([g.yaw - p.yaw for g, p in zip(course.gates, layout)]))
    return offset, turn


def test_the_three_tracks():
    assert sorted(TRACKS) == sorted(NAMES)
    for name in NAMES:
        layout, course = track(name, 0)
        assert isinstance(layout, tuple) and isinstance(course, Course)
    assert len(track("qualifier1", 0)[0]) == 6
    assert len(track("california", 0)[0]) == 11
    assert len(track("hall", 0)[0]) == 10


def test_wide_is_a_name_beside_the_tracks_without_a_layout():
    assert tracks.NAMES == ("california", "hall", "qualifier1", "wide")
    for seed in (0, 7):
        layout, course = track("wide", seed)
        wanted = wide_course(seed)
        assert layout is None
        assert np.array_equal(course.start, wanted.start) and course.start_yaw == wanted.start_yaw
        assert np.array_equal(centres(course.gates), centres(wanted.gates))
        assert [gate.yaw for gate in course.gates] == [gate.yaw for gate in wanted.gates]


def test_qualifier1_has_the_legs_of_its_source():
    layout, _ = track("qualifier1", 0)
    # From the start, which is zero in the layout's frame.
    points = np.vstack((np.zeros(3), centres(layout)))
    legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
    source = np.linalg.norm(np.diff(QUALIFIER1, axis=0), axis=1)
    assert legs == pytest.approx(source, abs=0.1)
    assert legs.sum() == pytest.approx(160, abs=5)


def test_qualifier1_goes_downhill_and_is_not_mirrored():
    layout, _ = track("qualifier1", 0)
    yaw = layout[0].yaw
    assert wrap(np.array([gate.yaw - yaw for gate in layout])) == pytest.approx(0, abs=1e-6)
    # From the first gate: along the flight, to the right and down.
    offset = centres(layout) - layout[0].center
    seen = np.column_stack((offset @ (np.cos(yaw), np.sin(yaw), 0),
                            offset @ (-np.sin(yaw), np.cos(yaw), 0), offset[:, 2]))
    gates = QUALIFIER1[1:]
    assert seen == pytest.approx(-(gates - gates[0]), abs=0.1)
    assert seen[-1, 2] == pytest.approx(26, abs=0.1)


def test_california_has_the_gates_of_its_source_in_flying_order():
    layout, _ = track("california", 0)
    x, y, height, heading = CALIFORNIA.T
    source = np.column_stack((y, x, -height))  # north, east, down
    assert centres(layout) - layout[0].center == pytest.approx(source - source[0], abs=0.1)
    turn = wrap(np.array([gate.yaw for gate in layout]) - np.radians(heading))
    assert turn == pytest.approx(0, abs=1e-3)


def test_hall_has_the_start_and_gates_of_its_source():
    start, gates = TRACKS["hall"]
    assert start == pytest.approx(HALL_START)
    assert centres(gates) == pytest.approx(HALL[:, :3])
    assert wrap(np.array([gate.yaw for gate in gates]) - HALL[:, 3]) == pytest.approx(0, abs=1e-6)
    layout, course = track("hall", 0)
    assert course.start == pytest.approx(HALL_START) and course.start_yaw == 0.0
    assert centres(layout) == pytest.approx(HALL[:, :3] - HALL_START)


@pytest.mark.parametrize("name", NAMES)
def test_the_start_is_before_the_first_gate_and_faces_it(name):
    layout, course = track(name, 0)
    north, east, down = layout[0].center  # from the start
    assert 3 <= np.hypot(north, east) <= 30
    assert abs(wrap(np.arctan2(east, north) - course.start_yaw)) < np.radians(10)
    assert abs(wrap(layout[0].yaw - course.start_yaw)) < np.radians(10)
    assert abs(down) < 1
    assert course.start[2] < -1  # in the air


def test_california_openings_are_at_their_heights_above_the_ground():
    layout, course = track("california", 0)
    heights = -(centres(layout)[:, 2] + course.start[2])
    assert heights == pytest.approx(CALIFORNIA[:, 2], abs=0.01)


@pytest.mark.parametrize("name", NAMES)
def test_the_gates_move_within_the_limits_and_do_spread(name):
    offsets, turns = [], []
    for seed in range(200):
        offset, turn = moves(name, seed)
        offsets.append(offset)
        turns.append(turn)
        for gate in track(name, seed)[1].gates:
            # The bottom of the opening stays off the ground.
            assert gate.center[2] + OPENING / 2 <= -0.4 + 1e-9, seed
    offsets, turns = np.array(offsets), np.array(turns)  # (seeds, gates, 3), (seeds, gates)
    sideways = np.linalg.norm(offsets[..., :2], axis=2)  # the whole distance in plan
    assert sideways.max() <= 0.5 + 1e-9
    assert np.abs(offsets[..., 2]).max() <= 0.2 + 1e-9
    assert np.abs(turns).max() <= 0.08 + 1e-9
    # Every gate is moved, in every direction, from seed to seed.
    assert (offsets.max(axis=0) > (0.25, 0.25, 0.1)).all()
    assert (offsets.min(axis=0) < (-0.25, -0.25, -0.1)).all()
    assert (turns.max(axis=0) > 0.05).all() and (turns.min(axis=0) < -0.05).all()
    # And apart from the others, not the track as a whole.
    assert np.abs(offsets[:, 0] - offsets[:, 1]).max() > 0.4


@pytest.mark.parametrize("name", NAMES)
def test_equal_seeds_give_equal_courses_and_the_layout_never_changes(name):
    (layout, course), (again_layout, again), (other_layout, other) = (
        track(name, seed) for seed in (7, 7, 8))
    for first, second in ((layout, again_layout), (layout, other_layout),
                          (course.gates, again.gates)):
        assert np.array_equal(centres(first), centres(second))
        assert [gate.yaw for gate in first] == [gate.yaw for gate in second]
    assert not np.allclose(centres(course.gates), centres(other.gates))
    for same in (again, other):
        assert np.array_equal(course.start, same.start)
        assert course.start_yaw == same.start_yaw


def test_both_halves_of_the_double_gate_move_together():
    upper, lower = DOUBLE
    for seed in range(50):
        layout, course = track("california", seed)
        for gates in (layout, course.gates):
            assert gates[upper].center[:2] == pytest.approx(gates[lower].center[:2])
            assert abs(wrap(gates[upper].yaw - gates[lower].yaw)) == pytest.approx(np.pi)
            assert gates[lower].center[2] - gates[upper].center[2] == pytest.approx(2.7)
