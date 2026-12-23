import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.controller import Controller
from autopilot.course import Course, Gate, Tracker, random_course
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


# position, velocity and the command they gave before `speed` existed
PINNED = (
    ((0.0, 1.0, -2.0), (2.0, 0.0, 0.0),
     0.25, (-3.1008585, -5.2881358, -0.855883)),
    ((10.0, -0.5, -1.5), (3.5, 0.5, -0.2),
     0.3035114, (0.6371014, -1.2869403, 0.5447404)),
    ((25.0, 3.0, -3.0), (1.0, -1.0, 0.5),
     0.1786442, (-4.9769271, -4.134344, -2.0)),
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
