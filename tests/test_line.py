import dataclasses
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from autopilot import line, race, tracks
from autopilot.course import Course, Gate, Tracker, random_course
from autopilot.line import Plan, leg, plan
from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.tracks import TRACKS
from autopilot.types import ExactState, Observation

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
        assert a[:, 2].max() <= 4.05 and a[:, 2].min() >= -12.05, f"leg {i}: vertical"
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


# LineController, with the exact position.

START = np.array([0.0, 0.0, -2.0])


def fly(course, controller, seconds, link=None, before_step=None):
    """60 Hz commands, 120 Hz physics; yields the state, command and event of each step."""
    link = link or RotorpyLink(course.start, course.start_yaw)
    tracker = Tracker(course)
    obs = link.observe()
    while obs.time < seconds:
        if link.steps % 2 == 0:
            if before_step:
                before_step(obs)
            command = controller.step(obs)
        before = obs.exact.position
        obs = link.step(command)
        event = tracker.update(before, obs.exact.position)
        assert event in (None, "pass"), (
            f"{event} at {obs.time:.2f} s, {obs.exact.position.round(2)}")
        yield obs, command, tracker


def one_race(name, seed, speed=10.0):
    course = random_course(seed) if name == "random" else tracks.track(name, seed)[1]
    controller = line.LineController(course, speed=speed)
    try:
        for obs, _, tracker in fly(course, controller, 60.0, link=race._link(seed, course)):
            if tracker.finished:
                return name, seed, "finished", obs.time
    except AssertionError as error:
        return name, seed, str(error).splitlines()[0], None
    return name, seed, f"time limit, {tracker.next_gate} gates", None


RACE_SEEDS = range(1000, 1008)
# Hit a gate before the controller allowed for the lift of fast flight, looked past the next gate
# and kept turns about down from disturbing the tilt.
FAST_RACES = (("random", 1000), ("random", 1011), ("qualifier1", 1004), ("qualifier1", 1006),
              ("california", 1003), ("california", 1006))


@pytest.fixture(scope="module")
def races():
    names = [n for n in ("random", "qualifier1", "california") for _ in RACE_SEEDS]
    seeds = list(RACE_SEEDS) * 3
    with pytest.MonkeyPatch.context() as patch:
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
            patch.setenv(variable, "1")
        with ProcessPoolExecutor(min(4, os.cpu_count()),
                                 multiprocessing.get_context("spawn")) as pool:
            slow = pool.map(one_race, names, seeds)
            return list(slow), list(pool.map(one_race, *zip(*FAST_RACES), [12.0] * len(FAST_RACES)))


@pytest.mark.parametrize("name, average", [
    ("random", 14.5), ("qualifier1", 19.5), ("california", 20.0)])
def test_races_at_10_m_per_s_all_finish_and_are_quick(races, name, average):
    results = [r for r in races[0] if r[0] == name]
    assert len(results) == len(RACE_SEEDS)
    assert not [r for r in results if r[2] != "finished"]
    mean = np.mean([r[3] for r in results])
    assert mean <= average, f"{mean:.1f} s"


def test_known_hard_races_finish_at_12_m_per_s(races):
    assert not [r for r in races[1] if r[2] != "finished"]


def test_a_turn_about_down_does_not_disturb_the_tilt():
    controller = line.LineController(Course(np.zeros(3), 0.0, (gate(10, 0),)))
    down = np.array([0.3, 0.1, 1.0]) / np.linalg.norm([0.3, 0.1, 1.0])  # from level
    ahead, turned = (np.array(controller._rates(np.eye(3), down, heading))
                     for heading in (0.0, np.radians(150)))
    np.testing.assert_allclose(turned[:2], ahead[:2], atol=1e-6)
    assert turned[2] > 1


def row(*places):
    """Gates at (north, east), all facing north."""
    return tuple(gate(north, east) for north, east in places)


@pytest.mark.parametrize("side", [0.4, -0.4])
def test_a_gate_that_moves_during_the_approach_is_still_passed(side):
    known, true = row((12, 0), (24, 0), (36, 0)), row((12, 0), (24, side), (36, 0))
    controller = line.LineController(Course(START, 0.0, known), speed=10.0)
    assert controller.complete is True

    def move(obs):
        # 6 m short of the second gate.
        if controller.next_gate == 1 and obs.exact.position[0] > 18:
            controller.gates = true

    crossing = None
    for obs, _, tracker in fly(Course(START, 0.0, true), controller, 10.0, before_step=move):
        if crossing is None and tracker.next_gate == 2:
            crossing = obs.exact.position
        # The controller sees every second step, so it may count one step later.
        if tracker.finished and controller.next_gate == 3:
            break
    assert tracker.finished and controller.next_gate == 3
    # Following the old place would cross 0.4 m beside the new one.
    assert abs(crossing[1] - side) < 0.3, crossing


def test_at_12_m_per_s_the_drone_stays_close_to_the_line():
    # The first legs of the qualifier: a turn, and 5 m down on 23 m.
    course = tracks.track("qualifier1", 1008)[1]
    controller = line.LineController(course, speed=12.0)
    beside = []
    for obs, _, tracker in fly(course, controller, 8.0, link=race._link(1008, course)):
        if tracker.next_gate == 3:
            break
        if controller.ref is not None:
            p, v = controller.ref
            offset = obs.exact.position - p
            along = v / max(np.linalg.norm(v), 1.0)
            beside.append(np.linalg.norm(offset - offset @ along * along))
    assert tracker.next_gate == 3
    assert np.percentile(beside, 95) < 0.2, np.percentile(beside, [50, 95, 100])


@pytest.mark.parametrize("shift", [0.4, -0.4])
def test_gates_that_move_along_the_flight_change_the_time_not_the_speed(shift):
    places = (12, 27, 42)
    controller = line.LineController(Course(START, 0.0, row(*((x, 0) for x in places))), speed=10.0)
    true = Course(START, 0.0, row(*((x + shift, 0) for x in places)))

    def move(obs):
        if obs.exact.position[0] > 20:
            controller.gates = true.gates

    speeds = []
    for obs, _, tracker in fly(true, controller, 10.0, before_step=move):
        if 19 < obs.exact.position[0] < 27:
            speeds.append(obs.exact.velocity[0])
        if tracker.finished:
            break
    assert tracker.finished
    assert max(speeds) - min(speeds) < 0.4, (min(speeds), max(speeds))


def test_gates_that_appear_during_the_flight_are_flown_without_stopping():
    course = random_course(1000)
    course = Course(course.start, course.start_yaw, course.gates[:5])
    known = Course(course.start, course.start_yaw, course.gates[:1])
    controller = line.LineController(known, speed=10.0)
    controller.complete = False

    def appear(obs):
        count = len(controller.gates)
        if (count < len(course.gates) and controller.next_gate == count - 1
                and np.linalg.norm(controller.gates[-1].center - obs.exact.position) < 6):
            controller.gates = course.gates[:count + 1]

    slowest = np.inf
    for obs, _, tracker in fly(course, controller, 20.0, before_step=appear):
        if tracker.next_gate >= 1:
            slowest = min(slowest, np.linalg.norm(obs.exact.velocity))
        if tracker.finished and controller.next_gate == len(course.gates):
            break
    assert tracker.finished, f"{tracker.next_gate} gates of {len(course.gates)}"
    assert controller.next_gate == len(course.gates)
    assert slowest > 3.0


def test_gates_that_appear_just_before_the_one_flown_to_cause_no_loops():
    course = random_course(1003)
    controller = line.LineController(
        Course(course.start, course.start_yaw, course.gates[:1]), speed=10.0)
    controller.complete = False

    def appear(obs):
        count = len(controller.gates)
        left = np.linalg.norm(controller.gates[-1].center - obs.exact.position)
        if count < len(course.gates) and controller.next_gate == count - 1 and left < 1.8:
            controller.gates = course.gates[:count + 1]

    before = None
    for obs, _, tracker in fly(course, controller, 20.0, before_step=appear):
        now = controller.target, controller.curve[2] if controller.curve else 0.0
        if before and now[0] == before[0] and now[1] > before[1] + 1.0:
            pytest.fail(f"a loop of {now[1]:.1f} s before gate {now[0]}")
        before = now if controller.curve else None
        if tracker.finished:
            break
    assert tracker.finished


@pytest.mark.parametrize("north, east, right, moves", [
    (12.47, -2.5, 0.07, 0.53), (12.56, 2.49, -0.13, 0.26), (12.68, -2.57, -0.06, 0.61)])
def test_a_line_corrected_towards_a_frame_is_replaced(north, east, right, moves):
    # Beside the first gate, which is found 0.4 m nearer to the drone on its way round.
    start = np.array([north, east, -2.0])
    true = Course(start, 0.0, row((12, 0), (24, 0)))
    controller = line.LineController(
        Course(start, 0.0, row((12.4, right), (24.4, right))), speed=10.0)

    def move(obs):
        if obs.time >= moves:
            controller.gates = true.gates

    steps = 0
    for obs, _, tracker in fly(true, controller, 15.0, before_step=move):
        if (controller.curve and controller.target == 0 and controller.curve[2] > 0.2
                and obs.time > moves + 0.05):
            (p, v), left = controller.ref, controller.curve[2]
            q = curve(p, v, true.gates[0].center, controller.end_velocity, left)[0]
            offset = np.abs(q - true.gates[0].center)
            far = offset[:, 1:].max(axis=1)[offset[:, 0] < 0.35]
            steps += ((far > 0.5) & (far < 1.85)).any()
        if tracker.finished:
            break
    assert tracker.finished
    assert steps <= 12, f"{steps / 120:.2f} s on a line that is too near to the frame"


def seen(t, position, velocity):
    return Observation(t, np.zeros(3), np.array([0.0, 0.0, -9.81]), np.array([1.0, 0, 0, 0]),
                       exact=ExactState(np.array(position, float), np.array(velocity, float)))


@pytest.mark.parametrize("right, down, counts", [
    (0.0, 0.0, True), (0.6, 0.0, True), (-0.6, 0.6, True), (0.0, -0.6, True),
    (0.9, 0.0, False), (-0.9, 0.0, False), (0.0, 0.9, False), (0.0, -0.9, False)])
def test_a_gate_counts_when_its_plane_is_crossed_inside_the_opening(right, down, counts):
    course = Course(START, 0.0, row((10, 0), (20, 0)))
    controller = line.LineController(course, speed=10.0)
    step = 8.0 / 60
    for k in range(16):  # from 1.0 m before the plane to 1.0 m past it
        along = -1.0 + k * step
        controller.step(seen(k / 60, (10 + along, right, -2.0 + down), (8.0, 0.0, 0.0)))
        if along < -0.01:
            assert controller.next_gate == 0, f"counted {-along:.2f} m early"
        elif along > 0.01:
            # At once, not some way past the gate.
            assert controller.next_gate == int(counts), f"{along:.2f} m past"


def test_a_gate_counts_when_it_moves_as_the_drone_crosses_it():
    controller = line.LineController(Course(START, 0.0, row((10, 0), (20, 0))), speed=10.0)
    controller.step(seen(0.0, (9.75, 0.0, -2.0), (9.0, 0.0, 0.0)))
    controller.step(seen(1 / 60, (9.9, 0.0, -2.0), (9.0, 0.0, 0.0)))
    assert controller.next_gate == 0
    controller.gates = row((9.8, 0), (20, 0))
    controller.step(seen(2 / 60, (10.05, 0.0, -2.0), (9.0, 0.0, 0.0)))
    assert controller.next_gate == 1


@pytest.mark.parametrize("speed", [2.0, 3.0])
def test_slow_flight_follows_a_line_too(speed):
    controller = line.LineController(Course(START, 0.0, row((6, 0), (12, 1))), speed=speed)
    lines = 0
    for obs, _, tracker in fly(Course(START, 0.0, controller.gates), controller, 20.0):
        lines += controller.curve is not None
        if tracker.finished:
            break
    assert tracker.finished and lines > 0.8 * 120 * obs.time


def within_limits(command):
    p, q, r = command.body_rates
    return (np.isfinite([command.thrust, p, q, r]).all() and 0 <= command.thrust <= 1
            and abs(p) <= 6 and abs(q) <= 6 and abs(r) <= 4 + 1e-9)


@pytest.mark.parametrize("from_north", [0.0, 6.0])  # where plan starts to find no line
def test_without_a_plan_it_goes_on_towards_the_gate(monkeypatch, from_north):
    gates = row((12, 0), (24, 3))
    calls, lost = [], []
    real = line.plan

    def maybe(*args, **kwargs):
        if not lost:
            return real(*args, **kwargs)
        calls.append(1)

    monkeypatch.setattr(line, "plan", maybe)
    controller = line.LineController(Course(START, 0.0, gates), speed=10.0)

    def lose(obs):
        if obs.exact.position[0] >= from_north and not lost:
            lost.append(1)
            # A new gate place, so that it has to ask for a line again.
            controller.gates = (gates[0], gate(24, 3.4))

    goal = gates[0] if not from_north else gate(24, 3.4)
    nearest = np.inf
    course = Course(START, 0.0, (gates[0], gate(24, 3.4)))
    for obs, command, _ in fly(course, controller, 8.0, before_step=lose):
        assert within_limits(command), command
        nearest = min(nearest, np.linalg.norm(obs.exact.position - goal.center))
        if nearest < 2:
            break
    assert calls, "autopilot.line.plan was not asked"
    assert nearest < 2, f"came no nearer than {nearest:.1f} m"


@pytest.mark.parametrize("velocity, places", [
    # Turned out by 18 degrees, where no line fits, and by 16 degrees, where only a loop does.
    ((10.1, 3.3, -0.25), ((-0.9, -0.3, -2.0, 0), (6.8, 0.15, -1.06, 0), (12.7, 6.1, -2.3, 48))),
    ((5.3, 8.4, 0.1), ((-1.0, -1.6, -2.1, 58), (2.0, 7.1, -2.0, 73), (9.7, 12.6, -2.0, 34)))])
def test_past_a_gate_at_speed_it_turns_harder_when_no_quick_line_fits(velocity, places):
    controller = line.LineController(
        Course(START, 0.0, tuple(gate(*place, np.radians(yaw)) for *place, yaw in places)),
        speed=10.0)
    controller.complete = False
    controller.next_gate = controller.target = 1
    place, velocity = np.array([0.0, 0.0, -2.0]), np.array(velocity)
    controller.ref, controller.age, controller.total = (place, velocity), 0.0, 1.0
    controller.step(seen(0.0, place, velocity))
    assert controller.curve is not None, "it brakes without a line"
    assert controller.curve[2] < 3.0, f"{controller.curve[2]:.1f} s to a gate 7 m away"


@pytest.mark.parametrize("complete", [True, False])
def test_after_the_last_gate_it_stops_beyond_it(complete):
    course = Course(START, 0.0, row((12, 0)))
    controller = line.LineController(course, speed=10.0)
    controller.complete = complete
    passed = None
    for obs, command, tracker in fly(course, controller, 16.0):
        assert within_limits(command), command
        if passed is None and tracker.finished:
            passed = obs.time
        if passed is not None and obs.time > passed + 6:
            break
    assert passed is not None and controller.next_gate == 1
    north, east, down = obs.exact.position
    # Controller holds 4 m past the last gate.
    assert 14.5 < north < 17.5 and abs(east) < 0.5 and abs(down + 2) < 0.5, obs.exact.position
    assert np.linalg.norm(obs.exact.velocity) < 0.5
