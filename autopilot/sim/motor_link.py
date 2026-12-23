"""RotorPy driven by four motors, as a flight controller drives a drone."""

from dataclasses import replace

import numpy as np

from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.sim.sensors import ACCEL_BIAS, ACCEL_NOISE, GYRO_BIAS, GYRO_NOISE
from autopilot.types import Observation

DT = 1 / 400


class MotorLink(RotorpyLink):
    """One drone on a stand, rotors at rest, until its thrust exceeds its weight."""

    def __init__(self, position, yaw, seed=None, factors=None, sensor_seed=None):
        """`sensor_seed` draws the errors of sensors(); None leaves them out."""
        super().__init__(position, yaw, seed, factors)
        self.drone.control_abstraction = "cmd_motor_speeds"
        # loose tolerances, for speed
        self.drone.integrator_kwargs = {"method": "RK23", "rtol": 1e-2, "atol": 1e-2}
        self.state["rotor_speeds"] = np.zeros(4)
        self.control = {"cmd_motor_speeds": np.zeros(4)}
        self.flying = False
        self._rng = None
        if sensor_seed is not None:
            self._rng = np.random.default_rng([sensor_seed, 2])
            self._accel_bias = self._rng.uniform(-ACCEL_BIAS, ACCEL_BIAS, 3)
            self._gyro_bias = self._rng.uniform(-GYRO_BIAS, GYRO_BIAS, 3)

    def step(self, motors) -> Observation:
        """Hold the motor fractions (FL, FR, RR, RL; 0 to 1) for DT."""
        speeds = np.clip(motors, 0, 1) * self.drone.rotor_speed_max
        self.control = {"cmd_motor_speeds": speeds}
        state = self.drone.step(self.state, self.control, DT)
        if not self.flying:
            thrust = self.drone.k_eta * np.sum(state["rotor_speeds"] ** 2)
            self.flying = bool(thrust > self.drone.mass * self.drone.g)
            state = {**self.state, "rotor_speeds": state["rotor_speeds"]}
        self.state = state
        self.steps += 1
        return self.observe()

    def observe(self) -> Observation:
        """The exact state; the stand carries the drone until it flies."""
        obs = replace(super().observe(), time=self.steps * DT)
        if self.flying:
            return obs
        return replace(obs, accel=np.array([0.0, 0.0, -self.drone.g]))

    def sensors(self):
        """(gyro, accel) in body axes; call at most once per step."""
        obs = self.observe()
        if self._rng is None:
            return obs.gyro, obs.accel
        return (
            obs.gyro + self._gyro_bias + self._rng.normal(0, GYRO_NOISE, 3),
            obs.accel + self._accel_bias + self._rng.normal(0, ACCEL_NOISE, 3),
        )
