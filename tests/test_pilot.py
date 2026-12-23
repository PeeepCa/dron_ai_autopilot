import dataclasses
from collections import deque

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, WIDTH, project
from autopilot.course import OPENING, Course, Gate, Tracker, random_course
from autopilot.pilot import VisionPilot
from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.sim.scenery import Scenery
from autopilot.types import ExactState
from autopilot.vision.detector import Detection, encode

EVERY = 4  # physics steps per image, 30 Hz
LATE = 8  # physics steps from image to arrival, 67 ms
START = np.array([0.0, 0.0, -2.0])


class StandIn:
    """A detector that returns the exact training maps of the gates a picture was taken of."""

    def __init__(self):
        self.views = []
        self.calls = 0

    def picture(self, gates, position, attitude):
        """A frame that carries only its number; raw() gives the maps belonging to it."""
        labels = []
        for gate in gates:
            corners = gate.corners(OPENING)
            # Seen from behind, left and right change places.
            if (gate.center - position) @ (np.cos(gate.yaw), np.sin(gate.yaw), 0.0) < 0:
                corners = corners[[1, 0, 3, 2]]
            pixels, depth = project(np.vstack((corners, gate.center)), position, attitude)
            visible = (depth[:4] > 0.3) & ((pixels[:4] >= 0) & (pixels[:4] < (WIDTH, HEIGHT))).all(axis=1)
            if depth[4] > 0.3 and visible.any() and np.linalg.norm(gate.center - position) < 25:
                labels.append((pixels[:4], visible, pixels[4]))
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        frame[0, 0, :2] = divmod(len(self.views), 256)
        self.views.append(labels)
        return frame

    def raw(self, frame):
        self.calls += 1
        labels = self.views[int(frame[0, 0, 0]) * 256 + int(frame[0, 0, 1])]
        corners = np.array([c for c, _, _ in labels]).reshape(-1, 4, 2)
        visible = np.array([v for _, v, _ in labels], bool).reshape(-1, 4)
        centres = np.array([c for _, _, c in labels]).reshape(-1, 2)
        out = encode(corners, visible, centres)[0]
        p = np.clip(out[:4], 1e-4, 1 - 1e-4)
        out[:4] = np.log(p / (1 - p))
        return out


class Flight:
    """RotorPy, late pictures from a stand-in, and a pilot that gets no exact state."""

    def __init__(self, start, yaw, gates=()):
        self.gates = tuple(gates)
        self.link = RotorpyLink(start, yaw)
        self.camera = StandIn()
        self.pilot = VisionPilot(self.camera)
        self.obs = self.link.observe()
        self.pictures = deque()
        self.newest = (None, None)
        self.command = None

    def seen(self, time):
        """The gates in a picture taken at this time."""
        return self.gates

    def sensed(self):
        """What the pilot gets now."""
        obs, step = self.obs, self.link.steps
        if step % EVERY == 0:
            frame = self.camera.picture(self.seen(obs.time), obs.exact.position, obs.attitude)
            self.pictures.append((step, frame, obs.time))
        while self.pictures and self.pictures[0][0] <= step - LATE:
            self.newest = self.pictures.popleft()[1:]
        return dataclasses.replace(obs, frame=self.newest[0], frame_time=self.newest[1], exact=None)

    def step(self, obs=None):
        """One physics step; returns the true positions before and after it."""
        obs = obs or self.sensed()
        self.pilot.sense(obs)
        if self.link.steps % 2 == 0:
            self.command = self.pilot.step(obs)
        before = self.obs.exact.position
        self.obs = self.link.step(self.command)
        return before, self.obs.exact.position


def pass_gates(flight, tracker, count, seconds):
    while tracker.next_gate < count:
        assert flight.obs.time < seconds, f"passed {tracker.next_gate} of {count} gates"
        event = tracker.update(*flight.step())
        assert event in (None, "pass"), (
            f"{event} at {flight.obs.time:.2f} s, next gate {tracker.next_gate}, "
            f"position {flight.obs.exact.position.round(2)}"
        )


def test_an_image_is_looked_at_once():
    camera = StandIn()
    pilot = VisionPilot(camera)
    link = RotorpyLink(START, 0.0)
    whole = Gate(np.array([8.0, 0.0, -2.0]), 0.0)
    cut = Gate(np.array([5.0, 5.0, -2.5]), 0.0)  # its right side is out of the image
    obs = link.observe()
    frame = camera.picture((whole, cut), obs.exact.position, obs.attitude)
    obs = dataclasses.replace(obs, frame=frame, frame_time=obs.time, exact=None)
    for _ in range(3):
        pilot.sense(obs)
        pilot.step(obs)
    assert camera.calls == 1
    assert len(pilot.found) == 1 and isinstance(pilot.found[0], Detection)
    assert len(pilot.partials) == 1


def test_a_false_exact_state_changes_no_command():
    gate = Gate(np.array([9.0, 1.5, -2.5]), 0.2)
    flight = Flight(START, 0.0, [gate])
    other = VisionPilot(flight.camera)
    lie = ExactState(np.array([50.0, -40.0, -9.0]), np.array([-5.0, 6.0, 2.0]))
    while flight.obs.time < 2.0:
        obs = flight.sensed()
        false = dataclasses.replace(obs, exact=lie)
        other.sense(false)
        if flight.link.steps % 2 == 0:
            command = other.step(false)
            flight.step(obs)
            assert command == flight.command, f"at {obs.time:.2f} s"
        else:
            flight.step(obs)
    assert np.linalg.norm(flight.obs.exact.position - START) > 1, "never flew to the gate"


def test_holds_its_place_while_it_knows_no_gate():
    flight = Flight(START, 2.0)
    farthest = 0.0
    while flight.obs.time < 5.0:
        farthest = max(farthest, np.linalg.norm(flight.step()[1] - START))
    assert farthest < 1.0


def test_passes_three_gates_of_a_course():
    course = random_course(0)
    flight = Flight(course.start, course.start_yaw, course.gates)
    pass_gates(flight, Tracker(course), 3, 20.0)


def test_the_nearer_of_two_gates_is_flown_first():
    near = Gate(np.array([9.0, 1.5, -2.0]), 0.0)
    far = Gate(np.array([18.0, -1.5, -2.0]), 0.0)
    flight = Flight(START, 0.0, [far, near])
    # The farther gate is known first, so the order of discovery does not decide.
    flight.seen = lambda time: (far,) if time < 0.6 else (far, near)
    pass_gates(flight, Tracker(Course(START, 0.0, (near, far))), 2, 15.0)


def test_a_passed_gate_is_not_chosen_again():
    # A hexagon: after the sixth gate the first one is next in line once more.
    headings = np.radians(60) * np.arange(6)
    legs = 9.0 * np.column_stack((np.cos(headings), np.sin(headings), np.zeros(6)))
    first = np.array([9.0, 0.0, -2.0])
    centres = first + np.cumsum(legs, axis=0) - legs[0]
    gates = tuple(Gate(c, h + np.radians(30)) for c, h in zip(centres, headings))
    start = first - (6.0, 0.0, 0.0)
    flight = Flight(start, 0.0, gates)
    pass_gates(flight, Tracker(Course(start, 0.0, gates)), 6, 30.0)
    end = flight.obs.time + 5.0
    yaws = []
    while flight.obs.time < end:
        position = flight.step()[1]
        assert np.linalg.norm(position - first) > 2.0, f"back at the first gate at {flight.obs.time:.2f} s"
        w, x, y, z = flight.obs.attitude
        yaws.append(Rotation.from_quat([x, y, z, w]).as_euler("ZYX")[0])
    assert np.linalg.norm(position - gates[5].center) < 8.0
    assert sum(gate.passed for gate in flight.pilot.estimator.gates) == 6
    # With no next gate it looks to both sides.
    turned = (np.array(yaws) - gates[5].yaw + np.pi) % (2 * np.pi) - np.pi
    assert turned.min() < -np.radians(20) and turned.max() > np.radians(20), np.degrees((turned.min(), turned.max()))


def test_nan_samples_never_give_a_non_finite_command():
    gate = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    flight = Flight(START, 0.0, [gate])
    nan = np.full(3, np.nan)
    while flight.obs.time < 2.0:
        obs = flight.sensed()
        # The very first sample, a single one now and then, and half a second on end.
        if flight.link.steps % 11 == 0 or 1.0 < obs.time < 1.5:
            obs = dataclasses.replace(obs, accel=nan, gyro=nan)
        flight.step(obs)
        assert np.isfinite(flight.command.thrust)
        assert np.isfinite(flight.command.body_rates).all()
    assert np.isfinite(flight.pilot.estimator.now()).all()


@pytest.mark.parametrize("options, degrees", [({}, 35), ({"speed": 6.0}, 45), ({"speed": 8.0}, 55)])
def test_the_speed_sets_how_steeply_the_pilot_sets_off(options, degrees):
    camera = StandIn()
    pilot = VisionPilot(camera, tilt_gain=1.0, **options)
    at_rest = RotorpyLink(START, 0.0).observe()
    frame = camera.picture((Gate(np.array([9.0, 0.0, -2.0]), 0.0),), START, at_rest.attitude)
    # A drone held still and level that sees the gate ahead again and again.
    for k in range(30):
        obs = dataclasses.replace(at_rest, time=k / 30, accel=np.array([0.0, 0.0, -9.81]),
                                  frame=frame, frame_time=k / 30, exact=None)
        pilot.sense(obs)
        command = pilot.step(obs)
    assert np.degrees(command.body_rates[1]) == pytest.approx(-degrees, abs=0.5)


@pytest.mark.parametrize("roll", [55, -55])
def test_finds_a_gate_while_banked_as_steeply_as_at_top_speed(roll):
    pilot = VisionPilot()
    attitude = np.roll(Rotation.from_euler("ZYX", (0.0, 0.0, roll), degrees=True).as_quat(), 1)
    gate = Gate(np.array([7.0, 0.0, -2.0]), 0.0)
    scenery = Scenery(1)
    obs = RotorpyLink(START, 0.0).observe()
    for k in range(3):
        frame = scenery.draw((gate,), START, attitude)
        sensed = dataclasses.replace(obs, time=k / 30, attitude=attitude, frame=frame,
                                     frame_time=k / 30, accel=np.array([0.0, 0.0, -9.81]), exact=None)
        pilot.sense(sensed)
        pilot.step(sensed)
    # The estimator's frame starts at the drone.
    centres = [known.center for known in pilot.estimator.gates]
    assert len(centres) == 1 and np.linalg.norm(centres[0] - (gate.center - START)) < 0.5, centres
