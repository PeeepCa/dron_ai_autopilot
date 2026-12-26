import dataclasses
import threading
from collections import deque
from time import monotonic, sleep

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, WIDTH, project
from autopilot.course import OPENING, Course, Gate, Tracker, random_course
from autopilot.estimator import KnownGate
from autopilot.line import LineController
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

    reach = 25  # m, gates farther than this are not labelled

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
            if depth[4] > 0.3 and visible.any() and np.linalg.norm(gate.center - position) < self.reach:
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

    attitude_given = True

    def __init__(self, start, yaw, gates=(), **options):
        self.gates = tuple(gates)
        self.link = RotorpyLink(start, yaw)
        self.camera = StandIn()
        self.pilot = VisionPilot(self.camera, **options)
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
        given = obs.attitude if self.attitude_given else None
        return dataclasses.replace(obs, attitude=given, frame=self.newest[0], frame_time=self.newest[1],
                                   exact=None)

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
    assert np.linalg.norm(position - gates[5].center) < 12.0  # it may fly on while it looks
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


class Rails:
    """A level drone moved along the x axis whatever the pilot commands, one image per step."""

    def __init__(self, **options):
        self.camera = StandIn()
        self.pilot = VisionPilot(self.camera, **options)
        self.at_rest = RotorpyLink(START, 0.0).observe()
        self.steps = 0
        self.x = self.speed = 0.0

    def run(self, count, gates=(), accel=0.0):
        """`count` steps of 1/30 s, with images that show `gates`."""
        for _ in range(count):
            time = self.steps / 30
            position = START + (self.x, 0.0, 0.0)
            obs = dataclasses.replace(
                self.at_rest, time=time, accel=np.array([accel, 0.0, -9.81]), exact=None,
                frame=self.camera.picture(gates, position, self.at_rest.attitude), frame_time=time)
            self.pilot.sense(obs)
            self.command = self.pilot.step(obs)
            self.x += self.speed / 30 + accel / 1800
            self.speed += accel / 30
            self.steps += 1

    def pass_gate(self):
        """See a gate 9 m ahead and fly to 2 m behind it."""
        gate = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
        self.run(60, (gate,), 2.75)
        self.run(60, (gate,), -2.75)
        assert self.known(gate).passed

    def known(self, gate):
        """What the pilot remembers of a gate."""
        near = [k for k in self.pilot.estimator.gates if np.linalg.norm(k.center - (gate.center - START)) < 1]
        assert len(near) == 1, f"{len(near)} gates remembered at {gate.center}"
        return near[0]

    def flies_to(self, gate):
        flown = self.pilot._controller.gates[-1].center
        return np.linalg.norm(flown - (gate.center - START)) < 1


# 9 and 18 m past the gate at 9 m that Rails.pass_gate flies through.
NEXT = Gate(np.array([18.0, -2.0, -2.0]), 0.0)
BEYOND = Gate(np.array([27.0, 4.0, -2.0]), 0.0)


@pytest.mark.parametrize("times, unseen, beyond", [(8, 0, 13), (13, 60, 40)])
def test_a_briefly_seen_next_gate_is_not_skipped_for_a_farther_one(times, unseen, beyond):
    rails = Rails()
    rails.pass_gate()
    rails.run(beyond - times, (BEYOND,))
    rails.run(times, (NEXT, BEYOND))
    rails.run(unseen)  # images that show no gate
    assert rails.known(NEXT).seen == times and rails.known(BEYOND).seen == beyond
    assert rails.flies_to(NEXT)


def test_a_briefly_seen_gate_is_not_the_first_one_chosen():
    rails = Rails()
    gate = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    rails.run(8, (gate,))
    assert rails.known(gate).seen == 8
    assert not rails.flies_to(gate)


def test_a_briefly_seen_gate_counts_as_farther_than_it_is():
    weak = Gate(np.array([19.0, -2.0, -2.0]), 0.0)  # 10 m past the passed gate
    well_known = Gate(np.array([21.0, 3.0, -2.0]), 0.0)  # 12 m past it
    rails = Rails()
    rails.pass_gate()
    rails.run(32, (well_known,))
    rails.run(8, (weak, well_known))
    assert rails.known(weak).seen == 8 and rails.known(well_known).seen == 40
    assert rails.flies_to(well_known)


def test_a_briefly_seen_gate_long_out_of_sight_counts_as_much_farther():
    old = Gate(np.array([16.0, -1.0, -2.0]), 0.0)  # 7 m past the passed gate
    well_known = Gate(np.array([20.3, 1.5, -2.0]), 0.0)  # 11.4 m past it
    rails = Rails()  # seed 1022 at 6 m/s without attitude: a false gate was chosen like this
    rails.pass_gate()
    rails.run(8, (old,))
    rails.run(52, (well_known,))
    assert rails.known(old).seen == 8 and rails.known(well_known).seen == 52
    assert rails.flies_to(well_known)


def test_a_briefly_seen_fresh_gate_counts_only_a_little_farther():
    fresh = Gate(np.array([16.0, -1.0, -2.0]), 0.0)  # 7 m past the passed gate
    well_known = Gate(np.array([22.0, 1.5, -2.0]), 0.0)  # 13 m past it
    rails = Rails()
    rails.pass_gate()
    rails.run(5, (well_known,))
    rails.run(8, (fresh, well_known))
    assert rails.known(fresh).seen == 8 and rails.known(well_known).seen == 13
    assert rails.flies_to(fresh)


@pytest.mark.parametrize("before, unseen, replaced", [
    (32, 0, False), (7, 0, False), (6, 0, True), (32, 50, True),
])
def test_a_weak_gate_does_not_replace_a_next_gate_seen_often_and_lately(before, unseen, replaced):
    # Wide seed 1031: a building seen 9 times replaced the true gate seen 85 times.
    present = Gate(np.array([24.0, 3.0, -2.0]), 0.0)  # 15.3 m past the passed gate
    weak = Gate(np.array([15.0, -1.0, -2.0]), 0.0)  # 6.1 m past it
    rails = Rails()
    rails.pass_gate()
    rails.run(before, (present,))
    if unseen:
        rails.run(unseen)  # images that show no gate
        rails.run(9, (weak,))
    else:
        rails.run(9, (weak, present))
    assert rails.known(weak).seen == 9
    assert rails.flies_to(weak if replaced else present)


@pytest.mark.parametrize("distance, taken", [(29.0, True), (19.0, False)])
def test_the_yaw_of_a_far_gate_is_not_judged(distance, taken):
    # Wide seed 1024: a gate seen from afar at a slant had a yaw 88 degrees wrong.
    passed = np.array([9.0, 0.0, -2.0])
    centre = np.array([distance, -4.0, -2.0])
    way = centre - passed
    slanted = Gate(centre, np.arctan2(way[1], way[0]) + np.radians(82))
    rails = Rails()
    rails.pass_gate()
    rails.run(40, (slanted,))
    known = rails.known(slanted)
    assert known.far == taken and known.yaw == pytest.approx(slanted.yaw, abs=0.08)
    assert rails.flies_to(slanted) == taken


@pytest.mark.parametrize("passed_one", [False, True])
def test_a_gate_that_shows_its_back_is_flown_to_turned_round(passed_one):
    # Wide seeds 1032 and 1033: the true next gate had been seen first from behind.
    rails = Rails()
    if passed_one:
        rails.pass_gate()
    else:
        rails.run(1)
    # One image shows only a front, so the sightings from the other side are given directly.
    offset = NEXT.center - START - rails.pilot.estimator.now()[0]
    for _ in range(20):
        rails.pilot.estimator.see((rails.steps - 1) / 30, [(offset, np.pi, True)])
    assert np.cos(rails.known(NEXT).yaw) < -0.9
    rails.run(5)
    assert rails.flies_to(NEXT)
    assert np.cos(rails.pilot._controller.gates[-1].yaw) > 0.9


def test_a_gate_seen_seven_times_is_not_chosen():
    rails = Rails()  # false gates are seen up to 6 times (seed 1057 at 8 m/s)
    rails.pass_gate()
    rails.run(7, (NEXT,))
    assert rails.known(NEXT).seen == 7
    assert not rails.flies_to(NEXT)


def test_a_near_gate_out_of_sight_is_approached_slowly():
    rails = Rails(speed=8.0)
    gate = Gate(np.array([6.0, 0.0, -2.0]), 0.0)
    rails.run(20, (gate,))
    assert rails.flies_to(gate) and rails.pilot._controller.speed == 8.0
    rails.run(15)  # images that show no gate, 0.5 s
    assert rails.pilot._controller.speed == 8.0
    rails.run(15)
    assert rails.flies_to(gate) and rails.pilot._controller.speed <= 4.0
    rails.run(3, (gate,))
    assert rails.pilot._controller.speed == 8.0


def test_a_far_gate_out_of_sight_is_approached_at_full_speed():
    rails = Rails(speed=8.0)
    gate = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    rails.run(20, (gate,))
    rails.run(60)
    assert rails.flies_to(gate) and rails.pilot._controller.speed == 8.0


def layout_flight(planned, moved, **options):
    """A flight past gates that stand `moved` from the layout; also the course as built."""
    built = tuple(Gate(g.center + moved, g.yaw) for g in planned)
    layout = tuple(Gate(g.center - START, g.yaw) for g in planned)
    # A gate listed twice is there once.
    standing = {tuple(g.center): g for g in built}.values()
    return Flight(START, 0.0, standing, layout=layout, **options), Course(START, 0.0, built)


def stops_after(flight, gate, seconds=6.0):
    end = flight.obs.time + seconds
    while flight.obs.time < end:
        before, position = flight.step()
    assert np.linalg.norm(position - gate.center) < 8.0, position.round(1)
    assert np.linalg.norm(position - before) * 120 < 1.0, "still flying"


def test_flies_a_gate_of_a_layout_twice_in_opposite_directions():
    twice = np.array([9.0, 0.0, -2.0])
    planned = (Gate(twice, 0.0), Gate(np.array([17.0, 7.0, -2.0]), np.radians(150)), Gate(twice, np.pi))
    flight, course = layout_flight(planned, np.array([0.3, 0.4, 0.2]))
    pass_gates(flight, Tracker(course), 3, 30.0)
    first, _, again = flight.pilot.estimator.gates
    assert np.allclose(first.center, again.center, atol=0.01)
    assert np.linalg.norm(again.center - (course.gates[2].center - START)) < 0.2
    stops_after(flight, course.gates[2])


def test_keeps_the_order_of_a_layout_although_a_later_gate_is_nearer():
    far = Gate(np.array([16.0, -1.0, -2.0]), 0.0)
    near = Gate(np.array([9.0, 6.0, -2.0]), np.pi)
    flight, course = layout_flight((far, near), np.array([0.0, -0.4, 0.2]))
    pass_gates(flight, Tracker(course), 2, 30.0)
    stops_after(flight, course.gates[1])


class Unaided(Flight):
    """No attitude, a gyroscope with a constant error, and 1 s of standing still first."""

    attitude_given = False
    STILL = 1.0  # s

    def __init__(self, start, yaw, gates=()):
        super().__init__(start, yaw, gates, start_yaw=yaw)
        rest = dataclasses.replace(self.obs, attitude=None, exact=None)
        for k in range(int(self.STILL * 120)):
            obs = dataclasses.replace(rest, time=k / 120, gyro=self.BIAS)
            self.pilot.sense(obs)
            if k % 2 == 0:
                self.command = self.pilot.step(obs)

    BIAS = np.array([0.008, -0.007, 0.006])

    def sensed(self):
        obs = super().sensed()
        frame_time = None if obs.frame_time is None else obs.frame_time + self.STILL
        return dataclasses.replace(obs, time=obs.time + self.STILL, frame_time=frame_time,
                                   gyro=obs.gyro + self.BIAS)


def test_holds_its_place_and_heading_without_an_attitude():
    flight = Unaided(START, 2.0)
    # The gyroscope's error cannot be told without gates, so the drone drifts off in the end.
    while flight.obs.time < 2.0:
        position = flight.step()[1]
        assert np.linalg.norm(position - START) < 1.0
    w, x, y, z = flight.obs.attitude
    assert Rotation.from_quat([x, y, z, w]).as_euler("ZYX")[0] == pytest.approx(2.0, abs=0.1)


def test_passes_three_gates_without_an_attitude():
    course = random_course(0)
    flight = Unaided(course.start, course.start_yaw, course.gates)
    pass_gates(flight, Tracker(course), 3, 20.0)


# Thrust and body rates 0.5, 1.0 and 1.5 s into the flight below.
BEFORE = [
    (0.3464304323341574, 0.18398028829391913, -4.484892047230226, 0.22111154073541955),
    (0.302063998403824, 0.15174303474601425, 0.6541892267142536, 0.050638552956650984),
    (0.26326130166313416, -0.04561623556070898, 0.16324055856771702, 0.08312751676780959),
]


@pytest.mark.parametrize("options", [{}, {"background": False}, {"line": False}])
def test_with_an_attitude_the_commands_are_as_before(options):
    # Figures from before T68.
    gate = Gate(np.array([9.0, 1.5, -2.5]), 0.2)
    flight = Flight(START, 0.0, [gate], start_yaw=1.0, **options)  # unused when attitudes are given
    commands = []
    while flight.obs.time < 1.5:
        flight.step()
        if flight.link.steps % 60 == 0:
            commands.append((flight.command.thrust, *flight.command.body_rates))
    np.testing.assert_allclose(commands, BEFORE, rtol=0, atol=1e-9)


class Held(StandIn):
    """A detector that answers an image only when the test lets it."""

    def __init__(self):
        super().__init__()
        self.asked = []  # numbers of the pictures, in the order they were asked about
        self.go = threading.Semaphore(0)
        self.gave_up = False  # an answer was waited for in vain: something was held up

    def raw(self, frame):
        self.asked.append(int(frame[0, 0, 0]) * 256 + int(frame[0, 0, 1]))
        if not self.go.acquire(timeout=5):
            self.gave_up = True
        return super().raw(frame)


@pytest.fixture
def held():
    detector = Held()
    yield detector
    detector.go.release(1000)  # no thread is left waiting


def picture_at(camera, time, gates, yaw=0.0):
    """An observation of a drone at rest at START with a new image of `gates`."""
    attitude = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    return dataclasses.replace(
        RotorpyLink(START, 0.0).observe(), time=time, attitude=attitude, exact=None,
        accel=np.array([0.0, 0.0, -9.81]), frame=camera.picture(gates, START, attitude),
        frame_time=time)


def step_until(pilot, obs, done):
    """Step until `done()`; returns the command of the step that got there."""
    deadline = monotonic() + 10
    while True:
        command = pilot.step(obs)
        if done():
            return command
        assert monotonic() < deadline, "the detector's answer was never used"
        sleep(0.001)


def test_a_slow_detector_holds_up_no_step_and_only_the_newest_image_waits(held):
    pilot = VisionPilot(held, background=True)
    whole = Gate(np.array([8.0, 0.0, -2.0]), 0.0)
    cut = Gate(np.array([5.0, 5.0, -2.5]), 0.0)  # its right side is out of the image
    seen = []
    for k in range(4):
        seen.append(picture_at(held, k / 30, (whole,) if k < 3 else (whole, cut)))
        pilot.sense(seen[k])
        command = pilot.step(seen[k])
        assert np.isfinite(command.body_rates).all()
    assert not held.gave_up, "step waited for the detector"
    assert pilot.looked is None and pilot.found == [] and pilot.partials == []
    assert pilot.estimator.gates == []

    held.go.release()
    step_until(pilot, seen[3], lambda: pilot.looked is not None)
    # What it holds belongs to the first image, although newer ones have arrived.
    assert pilot.looked is seen[0].frame
    assert len(pilot.found) == 1 and pilot.partials == []

    held.go.release()
    step_until(pilot, seen[3], lambda: pilot.looked is seen[3].frame)
    assert held.asked == [0, 3]
    assert len(pilot.found) == 1 and len(pilot.partials) == 1
    assert max(gate.last_seen for gate in pilot.estimator.gates) == seen[3].frame_time
    assert not held.gave_up


def test_a_late_answer_is_used_with_the_time_and_attitude_of_its_image(held):
    pilot = VisionPilot(held, background=True)
    gate = Gate(np.array([8.0, 0.0, -2.0]), 0.0)
    first = picture_at(held, 0.0, (gate,))
    pilot.sense(first)
    pilot.step(first)
    # The drone turns by 30 degrees while the detector works.
    for k in range(1, 7):
        obs = dataclasses.replace(picture_at(held, k / 30, (), np.radians(30)),
                                  frame=first.frame, frame_time=first.frame_time)
        pilot.sense(obs)
        pilot.step(obs)
    held.go.release()
    step_until(pilot, obs, lambda: pilot.looked is not None)
    known, = pilot.estimator.gates
    assert np.linalg.norm(known.center - (gate.center - START)) < 0.3, known.center
    assert known.last_seen == first.frame_time
    assert not held.gave_up


def test_the_command_of_the_step_that_gets_the_answer_already_uses_it(held):
    # The gate stands 1.5 m beside its place in the layout.
    layout = (Gate(np.array([9.0, 0.0, 0.0]), 0.0),)
    moved = Gate(np.array([9.0, 1.5, -2.0]), 0.0)
    pilot = VisionPilot(held, layout=layout, background=True)
    plain_camera = StandIn()
    plain = VisionPilot(plain_camera, layout=layout)
    first = picture_at(held, 0.0, (moved,))
    plain_first = picture_at(plain_camera, 0.0, (moved,))
    # No time passes between the steps, so only the answer can change the command.
    pilot.sense(first)
    unaided = pilot.step(first)
    held.go.release()
    command = step_until(pilot, first, lambda: pilot.looked is not None)
    plain.sense(plain_first)
    expected = plain.step(plain_first)
    assert command != unaided
    assert command.thrust == pytest.approx(expected.thrust, abs=1e-9)
    np.testing.assert_allclose(command.body_rates, expected.body_rates, rtol=0, atol=1e-9)
    assert not held.gave_up


def ahead(pilot):
    """Where the gates the pilot steers to stand, the one flown to first."""
    controller = pilot._controller
    return [gate.center + START for gate in controller.gates[controller.next_gate:]]


def stand_at(found, *gates):
    return len(found) == len(gates) and all(
        np.linalg.norm(centre - gate.center) < 1 for centre, gate in zip(found, gates))


def test_the_line_passes_the_gates_of_a_course_it_has_not_been_told():
    built = random_course(0)
    course = Course(built.start, built.start_yaw, built.gates[:4])
    flight = Flight(course.start, course.start_yaw, course.gates, speed=10.0, line=True)
    tracker = Tracker(course)
    most = 0
    while not tracker.finished:
        assert flight.obs.time < 15.0, f"passed {tracker.next_gate} gates"
        assert tracker.update(*flight.step()) in (None, "pass"), f"hit at {flight.obs.time:.2f} s"
        controller = flight.pilot._controller
        most = max(most, len(controller.gates[controller.next_gate:]))
    assert isinstance(controller, LineController) and not controller.complete
    assert most == 2  # the one flown to and one more, never the whole course


def test_the_line_flies_a_layout_and_knows_it_whole():
    planned = (Gate(np.array([9.0, 0.0, -2.0]), 0.0), Gate(np.array([18.0, 3.0, -2.0]), 0.4),
               Gate(np.array([26.0, 8.0, -2.0]), 0.7))
    flight, course = layout_flight(planned, np.array([0.3, 0.4, 0.2]), speed=10.0, line=True)
    pass_gates(flight, Tracker(course), 3, 15.0)
    controller = flight.pilot._controller
    assert isinstance(controller, LineController) and controller.complete
    assert len(controller.gates) == 3
    stops_after(flight, course.gates[2])


# Past the gate of Rails.pass_gate: 8.5 m on, and one more after that.
FLOWN_TO = Gate(np.array([17.5, -2.0, -2.0]), 0.0)
AFTER = Gate(np.array([23.5, 3.0, -2.0]), 0.0)


def test_the_gate_after_the_next_is_chosen_from_the_next_one():
    # Both are nearer FLOWN_TO than AFTER, 7.8 m, is, but are no way on from it.
    aside = Gate(np.array([17.0, 4.0, -2.0]), np.radians(80))  # 81 degrees off its axis
    turned = Gate(np.array([22.0, -4.5, -2.0]), np.radians(60))  # its yaw 83 degrees off the way
    rails = Rails(speed=8.0, line=True)
    rails.pass_gate()
    rails.run(32, (FLOWN_TO, aside, turned))
    rails.run(7, (FLOWN_TO, aside, turned, AFTER))
    assert rails.known(AFTER).seen == 7 and stand_at(ahead(rails.pilot), FLOWN_TO)
    rails.run(1, (FLOWN_TO, aside, turned, AFTER))
    assert stand_at(ahead(rails.pilot), FLOWN_TO, AFTER), ahead(rails.pilot)
    assert len(rails.pilot._controller.gates) == 3  # the passed one stays
    rails.run(40)  # FLOWN_TO is near and out of sight: the line keeps its speed
    assert rails.pilot._controller.speed == 8.0


@pytest.mark.parametrize("nearer, taken", [(0.8, False), (2.5, True)])
def test_the_gate_after_the_next_changes_only_for_a_clearly_nearer_one(nearer, taken):
    first = Gate(np.array([25.0, 2.5, -2.0]), 0.0)  # 8.7 m from FLOWN_TO
    way = first.center - FLOWN_TO.center
    length = np.linalg.norm(way)
    # Nearer by so much, and 4 m to the side of the way to the first.
    bearing = np.arctan2(way[1], way[0]) - np.arcsin(4.0 / (length - nearer))
    other = Gate(FLOWN_TO.center + (length - nearer) * np.array([np.cos(bearing), np.sin(bearing), 0.0]),
                 0.0)
    rails = Rails(line=True)
    rails.pass_gate()
    rails.run(32, (FLOWN_TO, first))
    assert stand_at(ahead(rails.pilot), FLOWN_TO, first), ahead(rails.pilot)
    rails.run(20, (FLOWN_TO, first, other))
    assert stand_at(ahead(rails.pilot), FLOWN_TO, other if taken else first), ahead(rails.pilot)


def test_a_next_gate_that_appears_late_is_looked_for_and_flown_to():
    first = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    late = Gate(np.array([21.0, 4.0, -2.0]), 0.3)
    flight = Flight(START, 0.0, [first, late], speed=8.0, line=True)
    tracker = Tracker(Course(START, 0.0, (first, late)))
    appears = [np.inf]
    flight.seen = lambda time: (first, late) if time >= appears[0] else (first,)
    pass_gates(flight, tracker, 1, 10.0)
    appears[0] = flight.obs.time + 3.0
    yaws = []
    while flight.obs.time < appears[0]:
        assert tracker.update(*flight.step()) is None
        w, x, y, z = flight.obs.attitude
        yaws.append(Rotation.from_quat([x, y, z, w]).as_euler("ZYX")[0])
    assert isinstance(flight.pilot._controller, LineController)
    assert min(yaws) < -np.radians(20) and max(yaws) > np.radians(20)
    assert np.linalg.norm(flight.obs.exact.position - first.center) < 8.0
    pass_gates(flight, tracker, 2, appears[0] + 8.0)


def test_a_forgotten_gate_leaves_the_line():
    # Well known and always in sight, but no way on: its frame is turned across.
    mark = Gate(np.array([17.5, 5.0, -2.0]), np.radians(90))
    rails = Rails(speed=10.0, line=True)
    rails.pass_gate()
    rails.run(32, (FLOWN_TO, AFTER, mark))
    assert stand_at(ahead(rails.pilot), FLOWN_TO, AFTER), ahead(rails.pilot)

    def commands(count, gates):
        out = []
        for _ in range(count):
            rails.run(1, gates)
            command = rails.command
            assert 0.08 <= command.thrust <= 0.9
            assert (np.abs(command.body_rates) <= (6.0, 6.0, 4.0)).all()
            out.append(command)
        return out

    commands(20, (FLOWN_TO, mark))  # AFTER is no longer where it should show
    assert stand_at(ahead(rails.pilot), FLOWN_TO), ahead(rails.pilot)
    last = commands(120, (mark,))  # nor is FLOWN_TO
    assert ahead(rails.pilot) == []
    # As without the line: it looks to the sides.
    assert abs(last[-1].body_rates[2]) == 0.8


def on_a_line(*places):
    """A pilot 7.3 m past its first gate at 8 m/s on the line to these; and a way to step it."""
    pilot = VisionPilot(StandIn(), speed=10.0, line=True)
    level = RotorpyLink(START, 0.0).observe()
    pilot.sense(level)
    pilot._frame_time = 0.0

    gates = {}

    def known(*place):
        new = KnownGate(np.array([*place, 0.0]), 0.0, 0.0, 1.0, True, seen=30)
        return gates.setdefault(place, new)

    passed = known(0.0, 0.0)
    pilot._route, pilot._controller.next_gate = [passed], 1
    steps = 0

    def step(*places):
        nonlocal steps
        pilot.estimator.gates = [passed, *(known(*place) for place in places)]
        position = np.array([7.3 + 8.0 / 60 * steps, 0.0, 0.0])
        pilot.estimator.now = lambda: (position.copy(), np.array([8.0, 0.0, 0.0]))
        steps += 1
        return pilot.step(dataclasses.replace(level, time=steps / 60, exact=None))

    step(*places)
    step(*places)
    return pilot, step


def test_a_new_next_gate_behind_the_drone_is_not_counted_as_passed():
    pilot, step = on_a_line((14.0, 0.0))
    step((5.5, 0.0))
    assert ahead(pilot)[0][0] == 5.5 and pilot._controller.next_gate == 1


def test_a_new_gate_after_the_next_changes_the_line_at_once():
    _, step = on_a_line((15.0, 0.0), (24.0, 5.0))  # to the right after the next gate
    assert step((15.0, 0.0), (24.0, 5.0)).body_rates[0] < -1.0  # so first to the left
    assert step((15.0, 0.0), (24.0, -5.0)).body_rates[0] > 1.0


# Thrust and body rates every second of a flight through three gates of course 0 at 8 m/s.
THREE_GATES = [
    (0.43974542488172047, 0.058323208387635134, -0.003761855743391973, -0.08266559466264896),
    (0.28750909041275063, 0.0374984143114649, -0.06315828425904461, -0.012771311747135361),
    (0.2955682738656338, -1.8093221794514656, -1.4821834958825608, 0.606349268242332),
]


def test_without_the_line_a_course_gets_the_same_commands_as_before():
    # Figures from before T77, taken again with no gate seen from 15 m or farther (T87).
    course = random_course(0)
    flight = Flight(course.start, course.start_yaw, course.gates[:3], speed=8.0, line=False)
    flight.camera.reach = 15  # farther gates are treated differently since T87
    commands = []
    while flight.obs.time < 3.0:
        flight.step()
        if flight.link.steps % 120 == 0:
            commands.append((flight.command.thrust, *flight.command.body_rates))
    np.testing.assert_allclose(commands, THREE_GATES, rtol=0, atol=1e-9)


@pytest.mark.parametrize("line", [False, True])
def test_a_gate_turned_65_degrees_from_the_way_is_flown_to_only_without_the_line(line):
    # Without a layout.
    way = NEXT.center - np.array([9.0, 0.0, -2.0])  # from the gate of Rails.pass_gate
    turned = Gate(NEXT.center, np.arctan2(way[1], way[0]) + np.radians(65))
    rails = Rails(line=line)
    rails.pass_gate()
    rails.run(40, (turned,))
    assert stand_at(ahead(rails.pilot), *(() if line else (turned,))), ahead(rails.pilot)


# Thrust and body rates every second of a flight on the line without a layout, as batch 9 gave them.
ON_THE_LINE = [
    (0.3056602009920487, 7.777542505901898e-10, 0.20688832711130173, -2.3645354734428194e-10),
    (0.3159617773092097, 5.662125968984365e-08, 0.09091597875090153, -2.6718822504888565e-08),
    (0.26427884966795373, -1.7566962640456695e-07, -2.0187138364580854, 2.5979114009896882e-08),
    (0.30373858850227275, 0.8274562458685193, -3.5894518678970853, -1.444617148671167),
    (0.33624484442532293, 0.011591843148562254, 0.007863568882029236, -0.005462055084941766),
    (0.31289701984119483, -0.006603967567203878, 0.1701922456196352, -0.0015771946038900093),
    (0.306092800162144, -0.01652463267494294, -0.6880718770320432, -0.003041765876650464),
    (0.2707826758767898, 0.028621365762948655, -0.6565165419099208, 0.03183720905444044),
    (0.25107425594227734, -0.018804268105657575, -0.02921215442483243, 0.8),
    (0.249407763214785, 0.0003247773387119267, -0.017186852538575614, -0.8),
]


def test_with_the_line_a_gate_sighted_beyond_25_m_changes_no_command():
    # Figures from the code of batch 9 (8a257fe). The second gate is in sight from the start, 37 m
    # away; batch 9 takes it only from within 25 m, after it has looked around past the first.
    gates = (Gate(np.array([9.0, 0.0, -2.0]), 0.0), Gate(np.array([37.0, 3.0, -2.0]), 0.1))
    flight = Flight(START, 0.0, gates, speed=8.0, line=True)
    flight.camera.reach = 40
    tracker = Tracker(Course(START, 0.0, gates))
    commands = []
    while flight.obs.time < 10.0:
        assert tracker.update(*flight.step()) in (None, "pass")
        if flight.link.steps % 120 == 0:
            commands.append((flight.command.thrust, *flight.command.body_rates))
    assert tracker.finished
    np.testing.assert_allclose(commands, ON_THE_LINE, rtol=0, atol=1e-9)


def test_without_a_layout_it_flies_on_while_it_looks_around():
    gate = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    flight = Flight(START, 0.0, [gate])
    pass_gates(flight, Tracker(Course(START, 0.0, (gate,))), 1, 10.0)
    passed = flight.obs.time
    # 8 m farther every 7 s, up to 34 m past the gate.
    for seconds, past in ((6.5, 10), (13.5, 18), (20.5, 26), (27.5, 34), (34.5, 34)):
        while flight.obs.time < passed + seconds:
            position = flight.step()[1]
        assert position[0] - gate.center[0] == pytest.approx(past, abs=1.5), f"after {seconds} s"


def test_without_a_layout_it_looks_as_far_to_the_right_as_to_the_left():
    gate = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    flight = Flight(START, 0.0, [gate])
    pass_gates(flight, Tracker(Course(START, 0.0, (gate,))), 1, 10.0)
    end = flight.obs.time + 7.5  # 0.7 s, then 1.5 s to the right, 3 s to the left and back
    yaws = []
    while flight.obs.time < end:
        flight.step()
        w, x, y, z = flight.obs.attitude
        yaws.append(Rotation.from_quat([x, y, z, w]).as_euler("ZYX")[0])
    left, right = np.degrees((min(yaws), max(yaws)))
    assert right > 85 and left < -85 and abs(right + left) < 10, (left, right)


# Thrust and body rates every 2 s of a flight with a layout: two gates, then 10 s past the last one.
WITH_A_LAYOUT = {
    False: [
    (0.2526961855509166, 0.037757856403327794, 0.0009847958687434727, -0.03127761741170115),
    (0.255253293292823, 0.0071311929657986335, 0.009969834902925828, -0.06212627744171384),
    (0.2530314495598579, 0.0007963607595306982, 0.0014295551856755382, 0.0001685681698569301),
    (0.25333754805301856, 1.7501595118910176e-05, -0.0014225319933221538, 0.00025800241029079777),
    (0.2534204062682218, 0.0002272852805785236, 0.000163694585523381, 5.3623934737479325e-05),
    (0.23212150023476125, -0.011651667406798181, -0.03408424607206588, -0.8),
    (0.2499343795024213, 0.0017294724779619603, -0.0006208271966599263, -0.8),
    (0.2506104466916197, 0.00014891052554690933, -0.00011241853542211225, 0.8),
    (0.23077414378618397, -3.6257371363348596e-05, 2.1876396749732736e-05, -0.8),
    (0.2495769851311957, 7.47453235230423e-05, -1.9494118611064692e-05, -0.8),
    ],
    True: [
    (0.2527021867008038, 0.019838247261180733, -0.002422117621164771, -0.0029683144310480598),
    (0.25665942101589784, 0.08448834925112238, -0.17720050664766426, -0.0606120913096093),
    (0.25394941938859056, 0.0006412657926602422, -0.009389021971761434, -0.002069574695039629),
    (0.254456237397214, 0.0030149921500154087, -0.0005076402336883049, 0.001706147702957857),
    (0.24631163610247706, -0.043611805868585776, 0.34499376227923906, -0.020039552963994137),
    (0.25079226034647134, 0.001634747908398313, -0.02230659856033055, -0.8),
    (0.2499757778056616, 0.0012047972589701705, 0.00020103035858043023, -0.8),
    (0.2504493442276333, -2.5111866516029696e-05, -0.00012114378414015088, 0.8),
    (0.24976829513689114, 0.0001175075700128201, -3.000592130804874e-05, -0.8),
    (0.2498336300348958, 7.474946432138109e-05, 8.357630734534295e-06, -0.8),
    ],
}


@pytest.mark.parametrize("line", [False, True])
def test_with_a_layout_the_commands_are_as_before_also_after_the_last_gate(line):
    # Figures from before T84. The second gate is first seen from more than 25 m.
    planned = (Gate(np.array([9.0, 0.0, -2.0]), 0.0), Gate(np.array([37.0, 3.0, -2.0]), 0.1))
    flight, course = layout_flight(planned, np.array([0.3, 0.4, 0.2]), line=line)
    flight.camera.reach = 40
    commands = []
    while flight.obs.time < 20.0:
        flight.step()
        if flight.link.steps % 240 == 0:
            commands.append((flight.command.thrust, *flight.command.body_rates))
    assert all(gate.passed for gate in flight.pilot.estimator.gates)
    assert np.linalg.norm(flight.obs.exact.position - course.gates[1].center) < 8.0
    np.testing.assert_allclose(commands, WITH_A_LAYOUT[line], rtol=0, atol=1e-9)


def assert_learned(pilot, *gates):
    """learned() gives these gates, in this order, as centres from the start."""
    learned = pilot.learned()
    assert isinstance(learned, tuple) and all(isinstance(g, Gate) for g in learned), learned
    assert len(learned) == len(gates), learned
    for found, gate in zip(learned, gates):
        assert np.linalg.norm(found.center - (gate.center - START)) < 0.5, learned
        assert found.yaw == pytest.approx(gate.yaw, abs=0.2)


def test_learned_gates_are_in_flown_order_not_in_the_order_seen():
    near = Gate(np.array([9.0, 1.5, -2.0]), 0.0)
    far = Gate(np.array([18.0, -1.5, -2.0]), 0.0)
    flight = Flight(START, 0.0, [far, near])
    flight.seen = lambda time: (far,) if time < 0.6 else (far, near)
    assert flight.pilot.learned() == ()
    pass_gates(flight, Tracker(Course(START, 0.0, (near, far))), 2, 15.0)
    assert_learned(flight.pilot, near, far)


@pytest.mark.parametrize("line", [False, True])
def test_learned_has_the_passed_gates_and_the_one_flown_to_only(line):
    # Within 10 m and a way on from NEXT, but not flown to.
    other = Gate(np.array([20.5, 2.0, -2.0]), 0.5)
    rails = Rails(line=line)
    rails.pass_gate()
    rails.run(40, (NEXT, other))
    assert rails.flies_to(NEXT) if not line else stand_at(ahead(rails.pilot), NEXT, other)
    assert not rails.known(NEXT).passed
    assert_learned(rails.pilot, Gate(np.array([9.0, 0.0, -2.0]), 0.0), NEXT)


@pytest.mark.parametrize("distance, kept", [(13.5, True), (15.0, False)])
def test_a_gate_never_seen_from_within_14_m_is_not_learned(distance, kept):
    gate = Gate(np.array([distance, 0.0, -2.0]), 0.0)
    rails = Rails()
    rails.run(40, (gate,))
    assert rails.flies_to(gate)
    assert_learned(rails.pilot, *([gate] if kept else []))


@pytest.mark.parametrize("times, kept", [(11, False), (12, True)])
def test_a_gate_seen_under_12_times_is_not_learned(times, kept):
    rails = Rails()
    rails.pass_gate()
    rails.run(times, (NEXT,))
    assert rails.known(NEXT).seen == times and rails.flies_to(NEXT)
    assert_learned(rails.pilot, Gate(np.array([9.0, 0.0, -2.0]), 0.0), *([NEXT] if kept else []))


def test_learned_gates_with_a_layout_are_the_ones_seen():
    planned = (Gate(np.array([9.0, 0.0, -2.0]), 0.0), Gate(np.array([18.0, 3.0, -2.0]), 0.4))
    flight, course = layout_flight(planned, np.array([0.3, 0.4, 0.2]))
    assert flight.pilot.learned() == ()  # known from the layout, but not seen
    pass_gates(flight, Tracker(course), 2, 15.0)
    assert_learned(flight.pilot, *course.gates)


# The shares of blue behind a gate, for the slopes -0.3 to 0.3; the fourth one is straight on.
GOES_ON = (0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0)
STOPS = (0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
# Past the gate of Rails.pass_gate: the second gate, and one 11 m behind it.
SECOND = Gate(np.array([18.0, 0.0, -2.0]), 0.0)
ONWARD = Gate(np.array([29.0, 0.0, -2.0]), 0.0)


def see_blue(monkeypatch, shares):
    """Make the pilot find these shares behind every gate; `shares` may depend on the distance."""
    def fake(frame, attitude, offset, yaw):
        return list(shares(np.linalg.norm(offset)) if callable(shares) else shares)

    monkeypatch.setattr("autopilot.pilot.blue_beyond", fake, raising=False)


def two_passed(**options):
    """A drone 2 m past SECOND, which it has flown through after the first gate."""
    rails = Rails(**options)
    rails.pass_gate()
    rails.run(60, (SECOND,), 2.25)
    rails.run(60, (SECOND,), -2.25)
    return rails


def sight(rails, *gates, times=20):
    """Give the estimator sightings of gates that the camera would not all show."""
    for _ in range(times):
        rails.run(1)
        drone = rails.pilot.estimator.now()[0]
        rails.pilot.estimator.see((rails.steps - 1) / 30,
                                  [(g.center - START - drone, g.yaw, True) for g in gates])
    rails.run(2)


def turned_back(rails, gate):
    """Whether the passed gate is the next one again, to be flown the other way."""
    known = rails.known(gate)
    turned = np.cos(known.yaw - gate.yaw) < -0.9
    assert turned != known.passed
    if turned:
        assert rails.flies_to(gate)
        assert np.cos(rails.pilot._controller.gates[-1].yaw - gate.yaw) < -0.9
    return turned


@pytest.mark.parametrize("degrees, taken", [(25, True), (38, False)])
def test_the_first_gate_is_at_most_30_degrees_off_the_start_direction(degrees, taken):
    bearing = np.radians(degrees)
    gate = Gate(START + 9.0 * np.array([np.cos(bearing), np.sin(bearing), 0.0]), bearing)
    rails = Rails()
    rails.run(40, (gate,))
    assert rails.known(gate).seen == 40
    assert rails.flies_to(gate) == taken


def test_a_nearer_first_gate_too_far_to_the_side_is_not_taken():
    # Hall: the tenth gate, 38 degrees off, is nearer than the first.
    bearing = np.radians(38)
    tenth = Gate(START + 8.0 * np.array([np.cos(bearing), np.sin(bearing), 0.0]), bearing)
    first = Gate(np.array([12.0, -1.0, -2.0]), 0.0)
    rails = Rails()
    rails.run(40, (tenth, first))
    assert rails.flies_to(first)


def test_with_the_line_the_first_gate_may_be_farther_to_the_side():
    bearing = np.radians(38)
    gate = Gate(START + 9.0 * np.array([np.cos(bearing), np.sin(bearing), 0.0]), bearing)
    rails = Rails(line=True)
    rails.run(40, (gate,))
    assert stand_at(ahead(rails.pilot), gate), ahead(rails.pilot)


def test_no_gate_is_chosen_where_the_line_stops_and_the_last_one_is_turned(monkeypatch):
    see_blue(monkeypatch, STOPS)
    rails = two_passed()
    rails.run(20, (ONWARD,))
    assert rails.known(ONWARD).seen >= 8
    assert turned_back(rails, SECOND)


def test_a_gate_is_chosen_where_the_line_goes_on(monkeypatch):
    see_blue(monkeypatch, GOES_ON)
    rails = two_passed()
    rails.run(20, (ONWARD,))
    assert rails.flies_to(ONWARD)


def test_after_looking_around_for_6_7_s_the_last_gate_is_turned(monkeypatch):
    see_blue(monkeypatch, STOPS)
    rails = two_passed()
    rails.run(330)  # commands are counted as 1/60 s each
    assert not turned_back(rails, SECOND)
    rails.run(90)
    assert turned_back(rails, SECOND)
    assert_learned(rails.pilot, Gate(np.array([9.0, 0.0, -2.0]), 0.0), Gate(SECOND.center, np.pi))


def test_a_gate_is_turned_only_once(monkeypatch):
    see_blue(monkeypatch, STOPS)
    rails = two_passed()
    rails.run(450)
    assert turned_back(rails, SECOND)
    rails.run(60, accel=-1.25)  # 5 m back, through the gate
    rails.run(60, accel=1.25)
    assert rails.known(SECOND).passed
    rails.run(500)
    assert rails.known(SECOND).passed and np.cos(rails.known(SECOND).yaw) < -0.9
    assert_learned(rails.pilot, Gate(np.array([9.0, 0.0, -2.0]), 0.0), Gate(SECOND.center, np.pi))


def test_the_first_gate_is_never_turned(monkeypatch):
    see_blue(monkeypatch, STOPS)
    rails = Rails()
    rails.pass_gate()
    first = Gate(np.array([9.0, 0.0, -2.0]), 0.0)
    rails.run(500)
    assert not turned_back(rails, first)
    rails.run(20, (NEXT,))
    assert rails.flies_to(NEXT)


@pytest.mark.parametrize("shares", [(0.0,) * 7, (0.45,) + (0.0,) * 6, (np.nan,) * 3 + (0.2,) * 4],
                         ids=["no blue", "little blue", "blue straight on"])
def test_no_gate_is_turned_without_a_blue_line_that_stops(monkeypatch, shares):
    see_blue(monkeypatch, shares)
    rails = two_passed()
    rails.run(500)
    assert not turned_back(rails, SECOND)
    rails.run(20, (ONWARD,))
    assert rails.flies_to(ONWARD)


@pytest.mark.parametrize("images, turned", [(1, False), (2, True)])
def test_one_image_of_the_line_is_too_few(monkeypatch, images, turned):
    see_blue(monkeypatch, STOPS)
    gate = Gate(np.array([19.0, 0.0, -2.0]), 0.0)
    rails = Rails()
    rails.pass_gate()
    rails.run(20, (gate,))  # from 8 m, too far to judge the line
    rails.run(30, accel=2.5)
    rails.run(images, (gate,), 2.5)  # from about 5.4 m
    rails.run(30 - images, accel=2.5)
    rails.run(60, accel=-2.5)
    rails.run(500)
    assert turned_back(rails, gate) == turned


def test_nearer_images_of_the_line_count_before_those_from_over_5_m(monkeypatch):
    see_blue(monkeypatch, lambda distance: STOPS if distance > 5 else GOES_ON)
    rails = two_passed()
    rails.run(500)
    assert not turned_back(rails, SECOND)


def test_with_the_line_no_gate_is_turned(monkeypatch):
    see_blue(monkeypatch, STOPS)
    rails = two_passed(line=True)
    rails.run(500)
    assert not turned_back(rails, SECOND)


@pytest.mark.parametrize("below, refused", [(5.2, False), (0.0, True)])
def test_the_line_is_judged_on_the_slope_to_the_next_gate(monkeypatch, below, refused):
    # Qualifier1: 5.2 m down over 23 m. The line is level near the gate, so it is found at the
    # slope 0.1 (7.5 * 5.2 / 23 ** 2 = 0.07), not at the plain 0.22.
    see_blue(monkeypatch, (0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0))
    rails = two_passed()
    onward = Gate(SECOND.center + (22.4, 0.0, below), 0.0)
    sight(rails, onward)
    assert turned_back(rails, SECOND) == refused
    assert rails.flies_to(onward) != refused


def test_of_two_stacked_gates_the_upper_one_is_flown_first():
    upper = Gate(np.array([18.0, 0.0, -4.7]), 0.0)
    lower = Gate(np.array([18.0, 0.0, -2.0]), 0.0)  # the nearer one
    rails = Rails()
    rails.pass_gate()
    sight(rails, upper, lower, times=40)
    assert rails.flies_to(upper)


def test_the_lower_of_two_stacked_gates_is_flown_straight_back():
    lower = Gate(SECOND.center + (0.0, 0.0, 2.7), 0.0)
    rails = Rails()
    rails.pass_gate()
    sight(rails, SECOND, lower, times=40)
    assert rails.flies_to(SECOND)
    rails.run(60, accel=2.25)
    rails.run(60, accel=-2.25)
    assert rails.known(SECOND).passed
    assert rails.flies_to(lower)
    assert np.cos(rails.pilot._controller.gates[-1].yaw) < -0.9
    assert_learned(rails.pilot, Gate(np.array([9.0, 0.0, -2.0]), 0.0), SECOND,
                   Gate(lower.center, np.pi))
