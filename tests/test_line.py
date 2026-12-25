import dataclasses
import time

import numpy as np
import pytest

from autopilot.course import Gate, random_course
from autopilot.line import Plan, leg, plan
from autopilot.tracks import TRACKS

ACCELERATION = {10: 7.0, 12: 9.0}


def gate(north, east, down=-2.0, yaw=0.0):
    return Gate(np.array([north, east, down], float), yaw)


def along(g, speed):
    return speed * np.array([np.cos(g.yaw), np.sin(g.yaw), 0.0])


def layout(name):
    """Start and gates of a competition track or of the random course with that seed."""
    if name in TRACKS:
        return TRACKS[name]
    course = random_course(name)
    return course.start, course.gates


def state(name, i):
    """Leaving gate i - 1 along its axis at 6 m/s, or at rest at the start."""
    start, gates = layout(name)
    if not i:
        return start, np.zeros(3), gates[:3], None
    prev = gates[i - 1]
    return prev.center, along(prev, 6.0), gates[i:i + 3], prev


def curve(position, velocity, end, end_velocity, duration):
    """Position, velocity and acceleration at 2001 points of a leg."""
    d, t = end - position, duration
    a0 = 6 * d / t**2 - (4 * velocity + 2 * end_velocity) / t
    a1 = -6 * d / t**2 + (2 * velocity + 4 * end_velocity) / t
    jerk = (a1 - a0) / t
    s = np.linspace(0, t, 2001)[:, None]
    return (position + velocity * s + a0 * s**2 / 2 + jerk * s**3 / 6,
            velocity + a0 * s + jerk * s**2 / 2,
            a0 + jerk * s)


def check(result, position, velocity, gates, speed, acceleration, passed=None):
    """Every limit, at every leg of the plan."""
    assert isinstance(result, Plan)
    velocities = np.asarray(result.velocities, float)
    assert velocities.shape == (len(gates), 3)
    assert len(result.times) == len(gates)
    before = passed
    for i, (g, v, t) in enumerate(zip(gates, velocities, result.times)):
        assert t > 0
        assert 2 - 1e-3 <= np.linalg.norm(v) <= speed + 0.02, f"gate {i}: {v}"
        off = np.angle(np.exp(1j * (np.arctan2(v[1], v[0]) - g.yaw)))
        assert abs(off) <= np.radians(40.1), f"gate {i}: {np.degrees(off)} degrees off"

        q, w, a = curve(position, velocity, g.center, v, float(t))
        assert np.linalg.norm(w, axis=1).max() <= speed + 0.02, f"leg {i}: speed"
        assert np.linalg.norm(a[:, :2], axis=1).max() <= acceleration + 0.05, f"leg {i}"
        assert a[:, 2].max() <= 5.05 and a[:, 2].min() >= -12.05, f"leg {i}: vertical"
        # Down is positive.
        assert q[:, 2].max() <= max(position[2], g.center[2]) + 0.41, f"leg {i}: low"
        for frame in (before, g):
            if frame is None:
                continue
            offset = q - frame.center
            cos, sin = np.cos(frame.yaw), np.sin(frame.yaw)
            near = np.abs(offset[:, 0] * cos + offset[:, 1] * sin) < 0.45
            far = np.maximum(np.abs(offset[:, 1] * cos - offset[:, 0] * sin),
                             np.abs(offset[:, 2]))[near]
            assert not ((far > 0.42) & (far < 1.93)).any(), f"leg {i}: frame"
        position, velocity, before = g.center, v, g


def test_leg_gives_the_accelerations_of_the_cubic():
    offset = np.array([8.0, -3.0, -1.0])
    start, end = np.array([5.0, 1.0, 0.5]), np.array([4.0, -6.0, 0.0])
    a0, a1 = leg(offset, start, end, 1.3)
    np.testing.assert_allclose(start * 1.3 + a0 * 1.3**2 / 2 + (a1 - a0) * 1.3**2 / 6,
                               offset, atol=1e-5)
    np.testing.assert_allclose(start + (a0 + a1) / 2 * 1.3, end, atol=1e-5)


# Random courses are flown with no gate known beyond the three.
@pytest.mark.parametrize("name, speed", [
    (1000, 10), (1001, 10), (1002, 12),
    ("qualifier1", 12), ("california", 10), ("california", 12)])
def test_limits_hold_along_every_leg_of_a_course(name, speed):
    position, gates = layout(name)
    velocity, passed = np.zeros(3), None
    for i in range(len(gates)):
        ahead = gates[i:i + 3]
        complete = name in TRACKS or i + 3 >= len(gates)
        result = plan(position, velocity, ahead, speed, ACCELERATION[speed],
                      passed=passed, complete=complete)
        assert result is not None, f"no plan at gate {i}"
        check(result, position, velocity, ahead, speed, ACCELERATION[speed], passed)
        passed = gates[i]
        position, velocity = passed.center, np.asarray(result.velocities[0], float)


@pytest.mark.parametrize("speed", [10, 12])
def test_u_turn_to_californias_sixth_gate_is_clear_of_the_frames(speed):
    position, velocity, gates, passed = state("california", 5)
    result = plan(position, velocity, gates, speed, ACCELERATION[speed], passed=passed)
    check(result, position, velocity, gates, speed, ACCELERATION[speed], passed)


@pytest.mark.parametrize("speed", [10, 12])
def test_a_straight_row_of_gates_is_flown_close_to_top_speed(speed):
    position, velocity = np.array([0.0, 0.0, -2.0]), np.array([8.0, 0.0, 0.0])
    gates = (gate(10, 0), gate(20, 0), gate(30, 0))
    result = plan(position, velocity, gates, speed, ACCELERATION[speed])
    check(result, position, velocity, gates, speed, ACCELERATION[speed])
    norms = np.linalg.norm(result.velocities, axis=1)
    assert (norms[:2] >= 0.9 * speed).all() and norms[2] >= 0.75 * speed, norms
    assert sum(result.times) <= 30 / (0.9 * speed)


@pytest.mark.parametrize("count", [1, 3])
def test_the_last_known_gate_is_crossed_along_its_axis_and_slowly(count):
    yaw = 0.6
    step = np.array([10 * np.cos(yaw), 10 * np.sin(yaw), 0.0])
    position = np.array([0.0, 0.0, -2.0])
    gates = tuple(Gate(position + k * step, yaw) for k in range(1, count + 1))
    velocity = along(gates[0], 6.0)
    result = plan(position, velocity, gates, 12, 9.0, complete=False)
    check(result, position, velocity, gates, 12, 9.0)
    last = np.asarray(result.velocities[-1], float)
    assert np.linalg.norm(last) <= 7.001
    np.testing.assert_allclose(last / np.linalg.norm(last), along(gates[-1], 1.0),
                               atol=1e-3)


def test_the_passed_gates_frame_is_avoided():
    # Moving sideways in the plane of a gate just left: the frame is in the way.
    position, velocity = np.array([0.0, 0.0, -2.0]), np.array([0.0, 5.0, 0.0])
    gates = (gate(10, 6, yaw=0.5),)
    assert plan(position, velocity, gates, 10, 7.0) is not None
    assert plan(position, velocity, gates, 10, 7.0, passed=gate(0, 0)) is None


@pytest.mark.parametrize("side", [1, -1])
def test_the_gate_after_changes_the_direction_through_a_gate(side):
    position, velocity = np.array([0.0, 0.0, -2.0]), np.zeros(3)
    first, second = gate(10, 0), gate(18, side * 8, yaw=side * np.pi / 2)

    def heading(gates):
        v = plan(position, velocity, gates, 10, 7.0).velocities[0]
        return side * np.degrees(np.arctan2(v[1], v[0]))

    assert abs(heading((first,))) < 5
    assert heading((first, second)) > 10


def test_there_is_no_plan_when_no_line_fits():
    # Sinking at 8 m/s, the drone drops over 2 m before it can stop.
    position, velocity = np.array([0.0, 0.0, -3.0]), np.array([0.0, 0.0, 8.0])
    assert plan(position, velocity, (gate(10, 0, -3),), 10, 7.0) is None


def test_a_plan_cannot_be_changed():
    result = plan(*state(1000, 0)[:3], 10, 7.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.times = ()


# Total time in s of the trial's plan (trials/batch9/line.py, horizon 3) for state(name, i),
# at 10 m/s with 7 m/s^2 and 12 with 9. Only cases where its curves keep the limits.
TRIAL = [
    (1000, 10, {0: 4.066, 3: 4.266, 5: 4.350, 9: 1.584}),
    (1001, 12, {1: 3.156, 4: 3.254, 8: 2.370}),
    ("qualifier1", 12, {0: 7.903, 2: 8.397, 4: 4.612}),
    ("california", 10, {1: 4.413, 3: 5.822, 5: 6.356}),
    ("california", 12, {2: 4.304, 5: 5.669, 7: 4.177}),
]


@pytest.mark.parametrize("name, speed, i, trial", [
    (name, speed, i, t) for name, speed, totals in TRIAL for i, t in totals.items()])
def test_the_plan_is_about_as_quick_as_the_trials(name, speed, i, trial):
    position, velocity, gates, passed = state(name, i)
    result = plan(position, velocity, gates, speed, ACCELERATION[speed], passed=passed)
    assert result is not None
    assert sum(result.times) <= 1.05 * trial


def test_a_plan_with_three_gates_takes_8_ms_at_most():
    states = [state(name, i) for name in (1001, "qualifier1", "california")
              for i in range(1, 9) if len(layout(name)[1][i:i + 3]) == 3]
    states = (states * 3)[:36]
    for position, velocity, gates, passed in states[:5]:
        plan(position, velocity, gates, 12, 9.0, passed=passed)
    seconds = []
    for position, velocity, gates, passed in states:
        start = time.perf_counter()
        plan(position, velocity, gates, 12, 9.0, passed=passed)
        seconds.append(time.perf_counter() - start)
    assert len(seconds) >= 30
    assert np.median(seconds) <= 0.008, f"median {1000 * np.median(seconds):.1f} ms"
