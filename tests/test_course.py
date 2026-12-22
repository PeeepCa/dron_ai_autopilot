from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from autopilot.course import (
    DEPTH, DRONE_RADIUS, OPENING, OUTER, Course, Gate, Tracker, random_course,
)

YAW = 0.7
AHEAD = np.array([np.cos(YAW), np.sin(YAW), 0.0])
RIGHT = np.array([-np.sin(YAW), np.cos(YAW), 0.0])
DOWN = np.array([0.0, 0.0, 1.0])
CENTER = np.array([5.0, -3.0, -2.0])


def at(along, right=0.0, down=0.0, center=CENTER):
    """NED point given relative to a gate with yaw YAW."""
    return center + along * AHEAD + right * RIGHT + down * DOWN


def tracker(*centers):
    gates = tuple(Gate(c, YAW) for c in centers or (CENTER,))
    return Tracker(Course(at(-6.0), YAW, gates))


def test_dimensions():
    assert (OUTER, OPENING, DEPTH, DRONE_RADIUS) == (2.7, 1.5, 0.26, 0.215)


def test_gate_corners_are_ordered_as_seen_on_approach():
    # Heading east: the drone's right is south, up is negative down.
    corners = Gate(np.array([1.0, 2.0, -3.0]), np.pi / 2).corners(2.0)
    expected = [[2, 2, -4], [0, 2, -4], [0, 2, -2], [2, 2, -2]]
    np.testing.assert_allclose(corners, expected, atol=1e-12)


def test_gate_and_course_are_frozen():
    course = random_course(0)
    with pytest.raises(FrozenInstanceError):
        course.start_yaw = 0.0
    with pytest.raises(FrozenInstanceError):
        course.gates[0].yaw = 0.0


@pytest.mark.parametrize("right, down", [(0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0.5, -0.5)])
def test_pass_through_opening(right, down):
    t = tracker()
    assert t.next_gate == 0 and not t.finished
    assert t.update(at(-1, right, down), at(1, right, down)) == "pass"
    assert t.next_gate == 1 and t.finished


def test_pass_in_small_steps_is_reported_once():
    t = tracker()
    points = [at(a) for a in np.arange(-1.0, 1.01, 0.05)]
    events = [t.update(p0, p1) for p0, p1 in zip(points, points[1:])]
    assert events.count("pass") == 1
    assert set(events) == {"pass", None}


@pytest.mark.parametrize(
    "right, down",
    [(0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6), (1.0, 0), (1.0, 1.0), (1.5, 0), (0, -1.5)],
)
def test_frame_hit(right, down):
    t = tracker()
    assert t.update(at(-1, right, down), at(1, right, down)) == "gate hit"
    assert t.next_gate == 0


@pytest.mark.parametrize("right, down", [(1.65, 0), (-1.65, 0), (0, -1.65), (1.6, -1.6)])
def test_near_miss_around_the_gate(right, down):
    t = tracker()
    assert t.update(at(-1, right, down), at(1, right, down)) is None
    assert t.next_gate == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_frame_is_as_deep_as_the_gate(side):
    face = DEPTH / 2 + DRONE_RADIUS
    assert tracker().update(at(side * 2, 1.0), at(side * (face + 0.03), 1.0)) is None
    assert tracker().update(at(side * 2, 1.0), at(side * (face - 0.03), 1.0)) == "gate hit"


def test_angled_step_clipping_the_frame_is_a_hit():
    # Crosses the centre plane 0.4 m right, but is 0.7 m right at the front face.
    assert tracker().update(at(-0.3, 1.0), at(0.3, -0.2)) == "gate hit"


def test_wrong_direction_through_opening_is_no_event():
    t = tracker()
    assert t.update(at(1), at(-1)) is None
    assert t.next_gate == 0


def test_wrong_direction_into_frame_is_a_hit():
    assert tracker().update(at(1, 1.0), at(-1, 1.0)) == "gate hit"


@pytest.mark.parametrize("right, event", [(0.0, "pass"), (1.0, "gate hit"), (3.0, None)])
def test_fast_step_is_checked_along_its_whole_length(right, event):
    assert tracker().update(at(-20, right), at(20, right)) == event


def test_gates_must_be_passed_in_order():
    second = at(10)
    t = tracker(CENTER, second)
    assert t.update(at(-1, center=second), at(1, center=second)) is None
    assert t.next_gate == 0
    assert t.update(at(-1), at(1)) == "pass"
    assert t.next_gate == 1 and not t.finished
    assert t.update(at(-1, center=second), at(1, center=second)) == "pass"
    assert t.next_gate == 2 and t.finished


def test_every_gate_frame_can_be_hit():
    second = at(10)
    t = tracker(CENTER, second)
    assert t.update(at(-1, 1.0, center=second), at(1, 1.0, center=second)) == "gate hit"


def test_ground_hit():
    start = at(-6)
    above = np.array([start[0], start[1], -0.5])
    below = np.array([start[0], start[1], 0.1])
    assert tracker().update(start, above) is None
    assert tracker().update(above, below) == "ground hit"


def test_course_is_reproducible_from_seed():
    a, b, other = random_course(7), random_course(7), random_course(8)
    assert len(a.gates) == 10
    np.testing.assert_array_equal(a.start, b.start)
    assert a.start_yaw == b.start_yaw
    for ga, gb in zip(a.gates, b.gates, strict=True):
        np.testing.assert_array_equal(ga.center, gb.center)
        assert ga.yaw == gb.yaw
    assert not np.allclose(a.gates[0].center, other.gates[0].center) or not np.allclose(
        a.gates[1].center, other.gates[1].center
    )
    assert len(random_course(7, n_gates=3).gates) == 3


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def heading(vector):
    return np.arctan2(vector[1], vector[0])


def direction(gate):
    return np.array([np.cos(gate.yaw), np.sin(gate.yaw), 0.0])


def test_100_seeds_keep_course_limits_and_clearance():
    for seed in range(100):
        course = random_course(seed)
        gates = course.gates
        centers = np.array([g.center for g in gates])
        assert len(gates) == 10, seed

        # Start in the air, facing gate 1.
        assert course.start[2] < -DRONE_RADIUS, seed
        first = heading(centers[0] - course.start)
        assert abs(wrap(first - course.start_yaw)) <= np.pi / 4 + 1e-9, seed

        # D21: 8 to 12 m apart, turns up to 45 degrees, centres 1.5 to 3 m high.
        assert np.all((-centers[:, 2] >= 1.5) & (-centers[:, 2] <= 3.0)), seed
        gaps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        assert np.all((gaps >= 8.0 - 1e-9) & (gaps <= 12.1)), seed
        for before, after in zip(gates, gates[1:]):
            assert abs(wrap(after.yaw - before.yaw)) <= np.pi / 4 + 1e-9, seed

        for i, gate in enumerate(gates):
            assert np.all(gate.corners(OUTER)[:, 2] < 0), seed
            assert np.all(np.linalg.norm(centers[:i] - gate.center, axis=1) > OUTER), seed

        # Flying the straight legs passes every gate and touches nothing.
        path = [course.start]
        for gate in gates:
            path += [gate.center - 0.01 * direction(gate), gate.center + 0.01 * direction(gate)]
        t = Tracker(course)
        events = [t.update(p0, p1) for p0, p1 in zip(path, path[1:])]
        assert [e for e in events if e] == ["pass"] * 10, seed
        assert t.finished, seed


def test_30_gate_courses_keep_gates_clear_of_other_legs():
    # Enough seeds that some come too close if nothing keeps them apart.
    for seed in range(100):
        course = random_course(seed, n_gates=30)
        points = [course.start] + [g.center for g in course.gates]
        assert len(points) == 31, seed
        for j, (a, b) in enumerate(zip(points, points[1:])):
            others = np.array([p for i, p in enumerate(points) if i and i not in (j, j + 1)])
            t = np.clip((others - a) @ (b - a) / np.dot(b - a, b - a), 0, 1)
            gaps = np.linalg.norm(others - a - t[:, None] * (b - a), axis=1)
            # course.CLEARANCE, written out so that lowering it fails here.
            assert gaps.min() >= 4.0 - 1e-9, seed
