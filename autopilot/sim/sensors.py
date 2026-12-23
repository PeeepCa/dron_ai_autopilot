"""The link's exact observations and images, as a real drone would get them."""

from collections import deque
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.types import Observation

# sizes assumed by D51
ACCEL_BIAS = 0.2  # m/s^2 per axis
ACCEL_NOISE = 0.3  # m/s^2
GYRO_BIAS = 0.01  # rad/s per axis
GYRO_NOISE = 0.02  # rad/s
ATTITUDE_ERROR = 0.5  # degrees per axis
CORRUPT_SHARE = 0.01
CORRUPT_LIMIT = 150.0  # m/s^2
IMAGE_DELAY = 8  # physics steps
HIDDEN_DURATION = 1.0  # s


class Sensors:
    """One race's sensor errors; everything random follows from the seed."""

    def __init__(self, seed):
        self._rng = np.random.default_rng([seed, 2])
        self._accel_bias = self._rng.uniform(-ACCEL_BIAS, ACCEL_BIAS, 3)
        self._gyro_bias = self._rng.uniform(-GYRO_BIAS, GYRO_BIAS, 3)
        tilt = self._rng.uniform(-ATTITUDE_ERROR, ATTITUDE_ERROR, 3)
        self._tilt = Rotation.from_rotvec(np.radians(tilt))
        self._hidden_from = self._rng.uniform(3, 20)
        self._pending = deque()
        self._frame = self._frame_time = None

    def gates_hidden(self, time) -> bool:
        """Whether no gate is to be visible in an image drawn at `time`."""
        return bool(self._hidden_from <= time < self._hidden_from + HIDDEN_DURATION)

    def observe(self, obs, frame) -> Observation:
        """Call every physics step; `frame` is the image drawn at obs.time, or None."""
        self._pending.append((obs.time, frame))
        if len(self._pending) > IMAGE_DELAY:
            time, arrived = self._pending.popleft()
            if arrived is not None:
                self._frame, self._frame_time = arrived, time
        rng = self._rng
        accel = obs.accel + self._accel_bias + rng.normal(0, ACCEL_NOISE, 3)
        if rng.random() < CORRUPT_SHARE:
            wild = rng.uniform(-CORRUPT_LIMIT, CORRUPT_LIMIT, 3)
            accel = wild if rng.random() < 0.5 else np.full(3, np.nan)
        attitude = self._tilt * Rotation.from_quat(np.roll(obs.attitude, -1))
        return replace(
            obs,
            gyro=obs.gyro + self._gyro_bias + rng.normal(0, GYRO_NOISE, 3),
            accel=accel,
            attitude=np.roll(attitude.as_quat(), 1),
            frame=self._frame,
            frame_time=self._frame_time,
            exact=None,
        )
