import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.controller import K_CROSS, MIN_SPEED, Controller
from autopilot.course import Course, Gate, Tracker, random_course
from autopilot.line import LineController
from autopilot.sim.rotorpy_link import DT, RotorpyLink
from autopilot.types import Command, ExactState, Observation

YAW = 2.0
START = np.array([0.0, 0.0, -2.0])
# 10 m ahead of the start and 0.5 m above it.
ONE_GATE = Course(
    START, YAW, (Gate(np.array([10 * np.cos(YAW), 10 * np.sin(YAW), -2.5]), YAW),)
)


def fly(sim, controller, tracker, seconds, until_finished=False):
    """Race loop: one command per two physics steps, every segment judged."""
    obs = sim.observe()
    for _ in range(round(seconds / (2 * DT))):
        command = controller.step(obs)
        for _ in range(2):
            before = obs.exact.position
            obs = sim.step(command)
            event = tracker.update(before, obs.exact.position)
            assert event in (None, "pass"), (
                f"{event} at {obs.time:.2f} s, next gate {tracker.next_gate}, "
                f"position {obs.exact.position.round(2)}"
            )
            if until_finished and tracker.finished:
                return


@pytest.mark.parametrize("thrust", [0.9, 1.1])
@pytest.mark.parametrize("mass", [0.9, 1.1])
def test_flies_through_one_gate_at_the_mass_and_thrust_corners(mass, thrust):
    sim = RotorpyLink(START, YAW, factors=(mass, thrust, 1.0))
    controller, tracker = Controller(ONE_GATE), Tracker(ONE_GATE)
    fly(sim, controller, tracker, 20.0, until_finished=True)
    assert tracker.finished, f"stopped at {sim.observe().exact.position.round(2)}"
    fly(sim, controller, tracker, 1.0)


def test_flies_a_whole_random_course():
    course = random_course(0)
    sim = RotorpyLink(course.start, course.start_yaw)
    tracker = Tracker(course)
    fly(sim, Controller(course), tracker, 120.0, until_finished=True)
    assert tracker.finished, f"passed {tracker.next_gate} of {len(course.gates)} gates"


def tilt(obs):
    """Angle in degrees between the body down axis and world down."""
    w, x, y, z = obs.attitude
    down = Rotation.from_quat([x, y, z, w]).apply([0, 0, 1])
    return np.degrees(np.arccos(np.clip(down[2], -1, 1)))


def rolled_link():
    """A drone without exact state, at rest in rotation at about 20 degrees of roll."""
    sim = RotorpyLink(np.array([0.0, 0.0, -50.0]), YAW, exact=False)
    while tilt(sim.observe()) < 18:
        sim.step(Command(0.25, (1.0, 0.0, 0.0)))
    for _ in range(24):
        sim.step(Command(0.25, (0.0, 0.0, 0.0)))
    return sim


def test_levels_from_20_degrees_of_roll_without_exact_state():
    sim = rolled_link()
    obs = sim.observe()
    assert tilt(obs) == pytest.approx(20, abs=2)
    controller = Controller(ONE_GATE)
    for k in range(240):
        command = controller.step(obs)
        if k >= 180:  # from 3 s on
            assert tilt(obs) < 2
            assert command.thrust == pytest.approx(0.25, abs=0.02)
        sim.step(command)
        obs = sim.step(command)


def command_at(position, velocity, **options):
    """First command of a level, north-facing drone on its way to a gate 30 m north."""
    course = Course(np.zeros(3), 0.0, (Gate(np.array([30.0, 0.0, -2.0]), 0.0),))
    obs = Observation(0.0, np.zeros(3), np.array([0.0, 0.0, -9.81]), np.array([1.0, 0, 0, 0]),
                      exact=ExactState(np.array(position), np.array(velocity)))
    return Controller(course, **options).step(obs)


# position, velocity and the command they gave before `speed` existed; the third, 3.2 m off and
# 5 m short of the gate, as the logarithmic braking rule gives it
PINNED = (
    ((0.0, 1.0, -2.0), (2.0, 0.0, 0.0),
     0.25, (-3.1008585, -5.2881358, -0.855883)),
    ((10.0, -0.5, -1.5), (3.5, 0.5, -0.2),
     0.3035114, (0.6371014, -1.2869403, 0.5447404)),
    ((25.0, 3.0, -3.0), (1.0, -1.0, 0.5),
     0.1939135, (-3.493181, -5.2793713, -2.0)),
    ((0.0, 0.0, -2.0), (0.0, 0.0, 0.0),
     0.25, (0.0, -6.0, 0.0)),
)


@pytest.mark.parametrize("options, speed", [
    ({}, 4), ({"speed": 2.0}, 2), ({"speed": 6.0}, 6), ({"speed": 8.0}, 8),
])
def test_speed_is_the_top_speed(options, speed):
    command = command_at((0.0, 0.0, -2.0), (speed, 0.0, 0.0), **options)
    assert command.body_rates == pytest.approx((0, 0, 0), abs=1e-6)
    assert command.thrust == pytest.approx(0.25)


@pytest.mark.parametrize("options, degrees", [
    ({}, 35), ({"speed": 2.0}, 35), ({"speed": 4.0}, 35), ({"speed": 6.0}, 45),
    ({"speed": 7.0}, 50), ({"speed": 8.0}, 55),
])
def test_steepest_tilt_grows_with_the_speed(options, degrees):
    # From rest it tilts as far as it may; with a gain of 1 the pitch rate is that angle.
    command = command_at((0.0, 0.0, -2.0), (0.0, 0.0, 0.0), tilt_gain=1.0, **options)
    assert np.degrees(command.body_rates[1]) == pytest.approx(-degrees)


@pytest.mark.parametrize("position, velocity, thrust, rates", PINNED)
def test_commands_at_the_default_speed_are_unchanged(position, velocity, thrust, rates):
    command = command_at(position, velocity)
    assert command.thrust == pytest.approx(thrust, abs=1e-6)
    assert command.body_rates == pytest.approx(rates, abs=1e-6)


def wanted_speed(off, before, speed=8.0):
    """Speed along the axis the drone asks for, `off` m beside it and `before` m short of the gate."""
    gate = Gate(np.array([30.0, 0.0, -2.0]), 0.0)
    controller = Controller(Course(np.zeros(3), 0.0, (gate,)), speed=speed)
    velocity = controller._velocity(gate.center + (-before, off, 0.0))
    # The whole velocity may be scaled down to the top speed; its direction keeps the speed.
    return K_CROSS * off * velocity[0] / -velocity[1]


@pytest.mark.parametrize("off", [0.21, 0.25, 0.29])
def test_does_not_brake_within_0_3_m_of_the_centre_line(off):
    assert wanted_speed(off, 0.3) == pytest.approx(8.0)


@pytest.mark.parametrize("off, before, speed", [
    (0.6, 2.0, 8.0), (1.0, 4.0, 8.0), (1.5, 3.0, 8.0), (1.0, 2.0, 4.0),
])
def test_further_off_it_brakes_by_the_logarithm_of_the_distance_off(off, before, speed):
    assert wanted_speed(off, before, speed) == pytest.approx(before * K_CROSS / np.log(off / 0.3))


def test_the_speed_has_no_step_at_0_3_m_off():
    speeds = np.array([wanted_speed(off, 0.3) for off in np.arange(0.25, 0.4, 0.0001)])
    assert speeds[0] == pytest.approx(8.0)
    assert np.abs(np.diff(speeds)).max() < 0.1


@pytest.mark.parametrize("speed", [2.0, 4.0, 8.0])
def test_the_speed_stays_between_the_slowest_and_the_top_speed(speed):
    for off in (0.01, 0.25, 0.3001, 0.31, 0.5, 1.0, 3.0, 20.0):
        for before in (0.001, 0.3, 2.0, 10.0, 25.0):
            if off > 0.6 and before < MIN_SPEED * np.log(off / 0.3) / K_CROSS:
                continue  # too close to line up: it goes round instead
            wanted = wanted_speed(off, before, speed)
            assert MIN_SPEED - 1e-9 <= wanted <= speed + 1e-9, (off, before)
            if off < 0.3:
                assert wanted == pytest.approx(speed), (off, before)


FORWARD = np.array([np.cos(YAW), np.sin(YAW), 0.0])
RIGHT = np.array([-np.sin(YAW), np.cos(YAW), 0.0])


def gate_at(ahead, right=0.0, height=2.5, turn=0.0):
    """Gate placed from the start, along and across YAW; `turn` is added to its yaw."""
    center = ahead * FORWARD + right * RIGHT + [0.0, 0.0, -height]
    return Gate(center, float((YAW + turn + np.pi) % (2 * np.pi) - np.pi))


def flies_the_course(course, speed):
    sim = RotorpyLink(course.start, course.start_yaw)
    tracker = Tracker(course)
    fly(sim, Controller(course, speed=speed), tracker, 20.0, until_finished=True)
    assert tracker.finished, (
        f"passed {tracker.next_gate} of {len(course.gates)} gates, "
        f"at {sim.observe().exact.position.round(2)}"
    )


@pytest.mark.parametrize("speed", [4.0, 8.0])
@pytest.mark.parametrize("past", [1.0, -1.0])  # m past the gate plane at the start
def test_flies_round_to_a_gate_it_starts_beside(past, speed):
    gate = gate_at(0.0)
    start = gate.center + past * FORWARD + 2.0 * RIGHT
    flies_the_course(Course(start, YAW, (gate,)), speed)


@pytest.mark.parametrize("speed", [4.0, 8.0])
@pytest.mark.parametrize("second", [
    gate_at(10.0, height=2.0, turn=np.pi),
    gate_at(10.0, right=3.0, height=5.0, turn=np.pi),
    gate_at(18.0, height=5.0, turn=np.pi),
], ids=["3 m lower", "beside", "8 m further"])
def test_turns_back_for_a_gate_entered_in_the_opposite_direction(second, speed):
    flies_the_course(Course(START, YAW, (gate_at(10.0, height=5.0), second)), speed)


@pytest.mark.parametrize("along", [-0.3, 0.5])
def test_does_not_leave_an_opening_it_fits_through_diagonally(along):
    gate = gate_at(0.0)
    controller = Controller(Course(gate.center - 5 * FORWARD, YAW, (gate,)), speed=8.0)
    controller._velocity(gate.center - 5 * FORWARD)
    cross = 0.5 * RIGHT + [0.0, 0.0, 0.5]
    velocity = controller._velocity(gate.center + along * FORWARD + cross)
    assert velocity @ FORWARD > 0
    assert velocity @ cross < 0


@pytest.mark.parametrize("speed", [4.0, 8.0])
@pytest.mark.parametrize("past", [1.0, -1.0])
def test_does_not_go_round_underneath(past, speed):
    gate = gate_at(0.0)
    start = gate.center + past * FORWARD + [0.0, 0.0, 1.0]
    flies_the_course(Course(start, YAW, (gate,)), speed)


@pytest.mark.parametrize("speed", [4.0, 8.0])
def test_turns_back_near_the_ground_for_a_higher_gate(speed):
    gates = gate_at(10.0, height=2.0), gate_at(18.0, height=2.5, turn=np.pi)
    flies_the_course(Course(START, YAW, gates), speed)


@pytest.mark.parametrize("kind", [Controller, LineController])
def test_hold_sets_how_far_past_the_last_gate_it_stops(kind):
    controller = kind(ONE_GATE)
    assert controller.hold == 4.0
    controller.hold = 18.0
    sim = RotorpyLink(START, YAW)
    fly(sim, controller, Tracker(ONE_GATE), 20.0)
    obs = sim.observe()
    assert (obs.exact.position - ONE_GATE.gates[0].center) @ FORWARD == pytest.approx(18.0, abs=0.5)
    assert np.linalg.norm(obs.exact.velocity) < 0.5
