"""Own attitude from the gyro, for a flight controller whose heading cannot be trusted."""

import numpy as np
from scipy.spatial.transform import Rotation


class GyroAttitude:
    """Starts level from the accelerometer with heading 0, then follows the gyro."""

    def __init__(self):
        self._gyros, self._accels = [], []
        self._time = None

    @property
    def gyro_error(self):
        """Mean gyro at rest (3,) in rad/s, body axes."""
        return np.mean(self._gyros, axis=0)

    def rest(self, gyro, accel):
        """One sample taken while standing still."""
        self._gyros.append(np.array(gyro, float))
        self._accels.append(np.array(accel, float))

    def turn(self, time, gyro):
        """Body to NED quaternion [w, x, y, z] at `time`; the first call starts."""
        if self._time is None:
            self._error = self.gyro_error
        rate = gyro - self._error
        if self._time is None:
            x, y, z = np.mean(self._accels, axis=0)
            angles = [0, np.arctan2(x, np.hypot(y, z)), np.arctan2(-y, -z)]
            self._attitude = Rotation.from_euler("ZYX", angles)
        else:
            turned = (self._rate + rate) / 2 * (time - self._time)
            self._attitude *= Rotation.from_rotvec(turned)
        self._time, self._rate = time, rate
        return np.roll(self._attitude.as_quat(), 1)
