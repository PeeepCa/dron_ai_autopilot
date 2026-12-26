"""Flies by vision: images and motion samples in, a controller's commands out."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.camera import HEIGHT, WIDTH, ned_offsets
from autopilot.controller import CRUISE, K_TILT, Controller
from autopilot.course import Course, Gate, way
from autopilot.estimator import Estimator
from autopilot.line import LineController
from autopilot.types import Command, ExactState
from autopilot.vision.blue import SLOPES, blue_beyond
from autopilot.vision.detector import Detection, Detector, decode
from autopilot.vision.partial import locate_partial, partial
from autopilot.vision.pose import locate


ROLL_SEEN = 0.6  # rad, the steepest roll among the detector's training images
BLIND = 0.7  # s without sight of a near gate, then slower
FIRST_LIMITS = (30.0, 75.0)  # of `way` to the first gate: the drone starts facing it
STACKED_APART = 1.2  # m sideways, less than this for two gates on top of each other
STACKED_HEIGHT = (2.0, 3.5)  # m between their centres
JUDGED_FROM = (2.0, 7.0)  # m, images in this range show whether the blue line goes on
NEAR = 5.0  # m, nearer images are enough if there are two
STOPPED = 0.15  # less blue than this straight on, and
SLOPED = 0.35  # less than this on the slope to the next gate: the line stops,
LINE = 0.5  # but only with more than this on some slope, else there may be no line at all
LOOKED = 6.7  # s of looking around, then the last gate is flown again if its line stops


def _levelled(frame, attitude):
    """The frame turned upright if banked beyond what the detector knows, and the way back."""
    down = ned_offsets(np.eye(3), attitude)[:, 2]  # world down, in camera right and down
    roll = np.arctan2(down[0], down[1])
    if abs(roll) <= ROLL_SEEN:
        return frame, np.eye(2, 3)
    middle = ((WIDTH - 1) / 2, (HEIGHT - 1) / 2)
    turn = cv2.getRotationMatrix2D(middle, -np.degrees(roll), 1.0)
    frame = cv2.warpAffine(frame, turn, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    return frame, cv2.invertAffineTransform(turn)


def _stacked(upper, lower):
    apart = lower.center - upper.center
    low, high = STACKED_HEIGHT
    return np.linalg.norm(apart[:2]) < STACKED_APART and low < apart[2] < high


class VisionPilot:
    """Never reads `exact`: it steers from its own estimate, in a frame that starts at zero."""

    def __init__(self, detector=None, tilt_gain=K_TILT, speed=CRUISE, layout=None,
                 start_yaw=0.0, background=False, line=False):
        """With `background`, the detector works in a thread and `step` does not wait for it.

        With `line`, a LineController flies the racing line; it takes no `tilt_gain`.
        """
        self.detector = detector if detector is not None else Detector()
        self._far = not layout and not line  # the search of a track flown without both
        self._limits = (100.0, 75.0) if self._far else (75.0, 50.0)  # of `way`, in degrees
        self.estimator = Estimator(layout or (), start_yaw, far=self._far)
        self.looked = None  # the last image looked at, as it was taken
        self.found, self.partials = [], []
        course = Course(np.zeros(3), 0.0, ())
        self._controller = (LineController(course, speed) if line
                            else Controller(course, tilt_gain, speed))
        self._line = line
        if line:
            self._controller.complete = bool(self.estimator.layout)
        self._speed = speed
        self._route = []  # the passed gates, the one flown to and, with `line`, one after it
        self._hold = None  # stand-in gate behind the start, to stay there
        self._frame_time = None  # of the image looked at
        self._arrived = None  # time of the newest image
        self._waiting = None  # (image, time), not yet handed to the detector
        self._job = None  # (answer to come, image, time)
        self._thread = ThreadPoolExecutor(1) if background else None
        self._search = 0  # commands without a next gate
        self._blue = {}  # gate to (distance, shares of blue behind it) of each image
        self._turned = set()  # gates flown again because the line stops behind them
        self._back = None  # gate to be flown back, kept as the next one until passed

    def sense(self, obs):
        self.estimator.sense(obs.time, obs.accel, obs.attitude, obs.gyro)

    def learned(self) -> tuple[Gate, ...]:
        """The passed gates and the one flown to, in flown order, centres from the start."""
        route = self._route[: self._controller.next_gate + 1]
        return tuple(Gate(g.center, g.yaw) for g in route if g.nearest <= 14 and g.seen >= 12)

    def step(self, obs) -> Command:
        if obs.frame is not None and obs.frame_time != self._arrived:
            self._arrived = obs.frame_time
            self._waiting = obs.frame, obs.frame_time
        if self._job is not None and self._job[0].done():
            answer, frame, time = self._job
            self._job = None
            self._use(frame, time, answer.result())
        if self._job is None and self._waiting is not None:
            frame, time = self._waiting
            self._waiting = None
            attitude = self.estimator.attitude_at(time)
            if self._thread is None:
                self._use(frame, time, self._look(frame, attitude))
            else:
                self._job = self._thread.submit(self._look, frame, attitude), frame, time
        if obs.attitude is None:
            obs = replace(obs, attitude=self.estimator.attitude())
        position, velocity = self.estimator.now()
        controller = self._controller
        n = controller.next_gate
        old = self._route[n:n + 2]
        # Only a gate not yet passed can have been forgotten.
        self._route = [gate for gate in self._route if gate in self.estimator.gates]
        self._choose(position, obs.attitude)
        if self._line:
            if not self.estimator.layout:
                self._choose_after(old[1:])
            self._renew(old, self._route[n:n + 2])

        controller.speed = self._speed
        # A change of speed would make the line jump.
        if not self._line and controller.next_gate < len(self._route):
            gate = self._route[controller.next_gate]
            unseen = (self._frame_time or 0.0) - gate.last_seen  # None before an image
            if unseen > BLIND and np.linalg.norm(gate.center - position) < 7:
                controller.speed = min(self._speed, CRUISE)

        controller.gates = tuple(Gate(g.center, g.yaw) for g in self._route) or (self._hold,)
        if not self._route:
            controller.next_gate = 1  # past the last gate: the Controller stops 4 m beyond it
        command = controller.step(replace(obs, exact=ExactState(position, velocity)))
        if not self._route:
            controller.next_gate = 0
            return command
        for gate in self._route[: controller.next_gate]:
            gate.passed = True
        if controller.next_gate >= len(self._route):
            command = self._look_around(command)
        return command

    def _look(self, frame, attitude):
        """The gates of an image; touches neither the estimator nor the pilot."""
        frame, back = _levelled(frame, attitude)
        raw = self.detector.raw(frame)
        found = decode(raw)

        def banked(pixels):
            return pixels @ back[:, :2].T + back[:, 2]

        partials = [(names, banked(points), banked(centre))
                    for names, points, centre in partial(raw, found)]
        found = [Detection(banked(d.corners), d.score) for d in found]
        full = ((locate(d.corners, attitude), True) for d in found)
        cut = ((locate_partial(*p, attitude), False) for p in partials)
        sightings = [(*pose, whole) for pose, whole in (*full, *cut) if pose is not None]
        return found, partials, sightings

    def _use(self, frame, time, answer):
        """Feed the estimator with the gates of the image taken at `time`."""
        self.found, self.partials, sightings = answer
        self.looked, self._frame_time = frame, time
        self.estimator.see(time, sightings)
        n = self._controller.next_gate
        if self._far and 0 < n < len(self._route) and self._route[n] not in self._turned:
            gate = self._route[n]
            attitude = self.estimator.attitude_at(time)
            low, high = JUDGED_FROM
            for offset, yaw, full in sightings:
                distance = np.linalg.norm(offset)
                seen_at = self.estimator.now()[0] + offset
                if full and low < distance < high and np.linalg.norm(seen_at - gate.center) < 2:
                    shares = blue_beyond(frame, attitude, offset, yaw)
                    self._blue.setdefault(gate, []).append((distance, shares))

    def _goes_on(self, gate, slope):
        """Whether the blue line goes on behind the gate, as far as it was seen."""
        if gate is self._route[0]:  # its direction is known from the start
            return True
        votes = self._blue.get(gate, [])
        near = [shares for distance, shares in votes if distance < NEAR]
        seen = np.array(near if len(near) >= 2 else [shares for _, shares in votes])
        if len(seen) < 2:
            return True
        count = (~np.isnan(seen)).sum(axis=0)
        shares = np.divide(np.nansum(seen, axis=0), count,
                           out=np.full(len(SLOPES), np.nan), where=count > 0)
        flat, there = shares[np.argmin(abs(SLOPES))], shares[np.argmin(abs(SLOPES - slope))]
        return not (flat < STOPPED and not there >= SLOPED and (shares > LINE).any())

    def _fly_back(self, gate, yaw):
        """Make a gate the next one, flown with this yaw."""
        gate.yaw, gate.passed = yaw, False
        self._back = gate
        self._search = 0

    def _choose(self, position, attitude):
        """Take the nearest likely gate as the next one (D48)."""
        if self.estimator.layout:
            self._route = list(self.estimator.gates)
            return
        next_gate = self._controller.next_gate
        passed = self._route[:next_gate]
        if self._back in self._route[next_gate:]:
            return
        self._back = None
        # Only the last passed gate and those ahead can still be judged.
        self._blue = {gate: votes for gate, votes in self._blue.items()
                      if gate in self.estimator.gates and (not gate.passed or gate in passed[-1:])}
        if self._far and passed and next_gate >= len(self._route) - 1:
            last = passed[-1]
            for gate in self.estimator.gates:
                if not gate.passed and gate.seen >= 5 and _stacked(last, gate):
                    self._fly_back(gate, last.yaw + np.pi)
                    self._route = [*passed, gate]
                    return
        if passed:
            origin, heading = passed[-1].center, passed[-1].yaw
        else:
            origin = np.zeros(3)
            if self._hold is None:
                w, x, y, z = attitude
                forward = Rotation.from_quat([x, y, z, w]).as_matrix()[:, 0]
                yaw = np.arctan2(forward[1], forward[0])
                self._hold = Gate(-4.0 * np.array([np.cos(yaw), np.sin(yaw), 0.0]), yaw)
            heading = self._hold.yaw
        current = self._route[next_gate] if next_gate < len(self._route) else None
        if current is not None and np.linalg.norm(current.center - position) <= 3:
            return

        strong = (self._far and current is not None and current.seen >= 15
                  and self._frame_time - current.last_seen < 1.5)
        candidates, refused = [], False
        for gate in self.estimator.gates:
            stale = self._frame_time - gate.last_seen > 1.5
            weak = gate.seen < 12 or (stale and gate.seen < 15)
            if (
                gate in passed
                or gate.seen < 8
                or (weak and not passed)
                or any(np.linalg.norm(gate.center - p.center) < 4 for p in passed)
            ):
                continue
            if weak and gate is not current and strong:
                continue
            leg = gate.center - origin
            bearing = np.arctan2(leg[1], leg[0])
            behind = self._far and np.cos(gate.yaw - bearing) < 0  # both sides look the same
            # The yaw of a far gate is too rough to be judged.
            facing = Gate(gate.center, bearing if gate.far else gate.yaw + np.pi * behind)
            limits = FIRST_LIMITS if self._far and not passed else self._limits
            length = way(facing, origin, heading, *limits)
            # The line is level near the gate, hence not the plain slope to the next one.
            if (self._far and passed and length is not None and passed[-1] not in self._turned
                    and not self._goes_on(passed[-1], 7.5 * leg[2] / (leg[:2] @ leg[:2]))):
                refused = True
                continue
            if length is not None:
                # The present choice is kept unless another is 1.5 m nearer.
                extra = 4 * weak + 4 * (stale and gate.seen < 12) + (0 if gate is current else 1.5)
                candidates.append((length + extra, gate, behind))
        if candidates:
            _, best, behind = min(candidates, key=lambda c: c[0])
            for gate in self.estimator.gates:  # of two stacked gates the upper one first
                if self._far and not gate.passed and gate.seen >= 5 and _stacked(gate, best):
                    gate.yaw = best.yaw
                    best = gate
                    break
            best.yaw += np.pi * behind
            if best is not current:
                self._route = [*passed, best]
                self._search = 0
        elif (self._far and passed and (refused or self._search > LOOKED * 60)
              and passed[-1] not in self._turned and not self._goes_on(passed[-1], 0.0)):
            last = passed[-1]
            self._turned.add(last)
            self._fly_back(last, last.yaw + np.pi)
            self._route = passed
            self._controller.next_gate -= 1
            self._controller.been_before = False

    def _choose_after(self, present):
        """Add the likely gate after the next one; `present` holds the one chosen before."""
        route = self._route[: self._controller.next_gate + 1]
        if len(route) <= self._controller.next_gate:
            return
        candidates = []
        for gate in self.estimator.gates:
            if gate.seen < 8 or any(np.linalg.norm(gate.center - r.center) < 4 for r in route):
                continue
            length = way(gate, route[-1].center, route[-1].yaw, *self._limits)
            if length is not None:
                candidates.append((length + (0 if gate in present else 1.5), gate))
        if candidates:
            route.append(min(candidates, key=lambda c: c[0])[1])
        self._route = route

    def _renew(self, old, new):
        """Tell the LineController that the next gate, or the one after it, is another one."""
        controller = self._controller
        if old[:1] != new[:1]:
            # A new line, and no count of a gate that was never in front.
            controller.ref, controller.short, controller.been_before = None, False, False
        elif old[1:] != new[1:]:
            controller.known, controller.next_leg = 0, None

    def _look_around(self, command):
        """Turn left and right while no next gate is known."""
        self._search += 1
        seconds = self._search / 60
        if self._far:  # fly on, to see what is farther ahead
            self._controller.hold = 10.0 + 8.0 * min(int(seconds / 7), 3)
        if seconds <= 0.7:
            return command
        if not self._far:
            turned, rate = seconds % 6, 0.8
        else:  # from the start of the turning, and farther to each side
            turned, rate = (seconds - 0.7) % 6, 1.2
        side = 1 if turned < 1.5 or turned >= 4.5 else -1
        return Command(command.thrust, (*command.body_rates[:2], side * rate))
