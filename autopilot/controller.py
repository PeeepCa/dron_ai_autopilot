"""Conventional controller: follows each gate's axis using exact position."""

import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.course import OPENING
from autopilot.types import Command

G = 9.81
HOVER_THRUST = 0.25  # nominal drone at thrust/weight 4
CRUISE = 4.0  # m/s
MIN_SPEED = 1.5  # m/s, while still far off the gate axis
EXIT = 1.0  # m past a gate before turning to the next
HOLD = 4.0  # m past the last gate where the flight ends
K_CROSS = 1.5  # 1/s, cross-track error to velocity
CLOSE = 0.3  # m off the gate axis, no braking within
K_VEL = 4.0  # 1/s
K_INT = 3.0  # 1/s^2
MAX_INT = np.array([1.5, 1.5, 4.0])  # m/s^2
TILT_SPEEDS = (4.0, 8.0)  # m/s
MAX_TILTS = (35.0, 55.0)  # degrees, at those speeds
K_TILT = 10.0  # 1/s, attitude gain about forward and right
K_YAW = 3.0  # 1/s, about down
MAX_RATE = np.array([6.0, 6.0, 2.0])  # rad/s


class Controller:
    """Flies the course's gates in order; without exact state it only holds level."""

    def __init__(self, course, tilt_gain=K_TILT, speed=CRUISE):
        self.speed = speed
        self.max_tilt = np.radians(np.interp(speed, TILT_SPEEDS, MAX_TILTS))
        self.k_att = np.array([tilt_gain, tilt_gain, K_YAW])
        self.gates = course.gates
        self.next_gate = 0
        self.been_before = False  # the next gate's plane
        self.hold = HOLD
        self.integral = np.zeros(3)
        self.time = None

    def step(self, obs):
        w, x, y, z = obs.attitude
        attitude = Rotation.from_quat([x, y, z, w]).as_matrix()
        heading = np.arctan2(attitude[1, 0], attitude[0, 0])
        if obs.exact is None:
            return Command(HOVER_THRUST, self._rates(attitude, np.array([0.0, 0.0, 1.0]), heading))

        dt = 0.0 if self.time is None else obs.time - self.time
        self.time = obs.time
        wanted = self._velocity(obs.exact.position)
        error = wanted - obs.exact.velocity
        self.integral = np.clip(self.integral + K_INT * error * dt, -MAX_INT, MAX_INT)
        accel = K_VEL * error + self.integral

        # Specific force the rotors must give, in NED (negative z is up).
        force = accel - [0.0, 0.0, G]
        force[2] = min(force[2], -0.4 * G)
        side = np.linalg.norm(force[:2])
        limit = -force[2] * np.tan(self.max_tilt)
        if side > limit:
            force[:2] *= limit / side
        thrust = -force @ attitude[:, 2] / G * HOVER_THRUST
        if np.linalg.norm(wanted[:2]) > 1.0:
            heading = np.arctan2(wanted[1], wanted[0])
        down = -force / np.linalg.norm(force)
        return Command(float(np.clip(thrust, 0.08, 0.9)), self._rates(attitude, down, heading))

    def _velocity(self, position):
        """Velocity setpoint in NED."""
        last = len(self.gates) - 1
        while True:
            gate = self.gates[min(self.next_gate, last)]
            axis = np.array([np.cos(gate.yaw), np.sin(gate.yaw), 0.0])
            offset = position - gate.center
            along = offset @ axis
            cross = offset - along * axis
            if (self.next_gate > last or not self.been_before or along < EXIT
                    or np.abs(cross).max() > OPENING / 2):
                break
            self.next_gate += 1
            self.been_before = False
        self.been_before = self.next_gate <= last and (self.been_before or along < 0)

        off = np.linalg.norm(cross)
        if self.next_gate <= last and (
            (along > 0 and not self.been_before)
            or (max(np.linalg.norm(cross[:2]), abs(cross[2])) > 0.6
                and -along < MIN_SPEED * np.log(off / CLOSE) / K_CROSS)
        ):
            # Beside or behind the gate, or too close to line up: go round to its front.
            # Always sideways, because the ground may be close below the gate.
            right = np.array([-axis[1], axis[0], 0.0])
            side = right if cross @ right >= 0 else -right
            way = side * 3.0 - 4.5 * axis - cross - along * axis
            if along > -1.0 and abs(cross @ right) < 2.3:
                way = side * 2.3  # clear of the frame first
            distance = np.linalg.norm(way)
            return way / distance * min(self.speed, 4.0, max(1.5, 1.5 * distance))

        speed = self.speed
        if self.next_gate > last:
            speed = np.clip(self.hold - along, -self.speed, self.speed)
        elif along < 0:
            # Slow down if the gate comes up before the drone is lined up.
            if off > CLOSE:
                speed = np.clip(-along * K_CROSS / np.log(off / CLOSE), MIN_SPEED, self.speed)
        velocity = speed * axis - K_CROSS * cross
        size = np.linalg.norm(velocity)
        if size > self.speed:
            velocity *= self.speed / size
        return velocity

    def _rates(self, attitude, down, heading):
        """Body rates that turn `attitude` to the given down axis and heading."""
        right = np.cross(down, [np.cos(heading), np.sin(heading), 0.0])
        right /= np.linalg.norm(right)
        target = np.column_stack([np.cross(right, down), right, down])
        error = Rotation.from_matrix(attitude.T @ target).as_rotvec()
        return tuple(np.clip(self.k_att * error, -MAX_RATE, MAX_RATE).tolist())
