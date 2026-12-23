"""ArduPilot, run as a program, flies our motor-driven drone."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.fc.ardupilot import PROGRAM, ArduPilot
from autopilot.sim.motor_link import DT, MotorLink
from autopilot.types import Command

pytestmark = pytest.mark.skipif(not PROGRAM.exists(), reason=f"{PROGRAM} not built")

START = np.array([3.0, -4.0, -2.0])
YAW = 2.0
SENSOR_SEED = 3
AXES = ["roll", "pitch", "yaw"]


def programs():
    """Process ids of the ArduPilot programs started by this test run."""
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if os.readlink(proc / "exe") != str(PROGRAM.resolve()):
                continue
            pid = int(proc.name)
            while pid > 1 and pid != os.getpid():
                stat = Path(f"/proc/{pid}/stat").read_text()
                pid = int(stat.rsplit(")", 1)[1].split()[1])
        except OSError:
            continue
        if pid == os.getpid():
            found.append(int(proc.name))
    return found


def running():
    """(process id, folder) of the one program running."""
    (pid,) = programs()
    return pid, Path(os.readlink(f"/proc/{pid}/cwd"))


def euler(quaternion):
    """[yaw, pitch, roll] in degrees of a [w, x, y, z] quaternion."""
    w, x, y, z = quaternion
    return Rotation.from_quat([x, y, z, w]).as_euler("ZYX", degrees=True)


class Flight:
    def __init__(self, fc, link):
        self.fc, self.link = fc, link
        self.calls = 0
        self.telemetry = []
        self.lags = []  # link time minus telemetry time, when it arrived

    def run(self, seconds, command=None, until=lambda: False):
        """Fly; returns the true body rates of every step."""
        rates = []
        for i in range(round(seconds / DT)):
            if until():
                break
            if command is not None and i % 7 == 0:
                self.fc.send(command)
            arrived = self.fc.step()
            self.calls += 1
            now = self.link.steps * DT
            self.telemetry += arrived
            self.lags += [now - obs.time for obs in arrived]
            rates.append(self.link.observe().gyro)
        return np.array(rates)


@pytest.fixture(scope="module")
def flight():
    """One flight: arm, lift off, then a rate step each way about each axis."""
    link = MotorLink(START, YAW, sensor_seed=SENSOR_SEED)
    hover = Command(0.25, (0.0, 0.0, 0.0))
    climb = Command(0.35, (0.0, 0.0, 0.0))
    with ArduPilot(link) as fc:
        record = Flight(fc, link)
        record.pid, record.folder = running()
        record.armed_at_start = fc.armed
        record.run(30, until=lambda: fc.armed)
        record.armed = fc.armed
        record.flying_at_arming = link.flying
        record.rest = record.telemetry[-100:]

        record.run(3, climb, until=lambda: link.flying)
        record.lifted = link.flying
        record.liftoff = len(record.telemetry)
        record.run(1, climb)

        record.rates, record.attitudes = {}, {}
        for axis in range(3):
            for sign in (1, -1):
                record.run(0.5, hover)
                before = record.telemetry[-1].attitude
                rate = [0.0, 0.0, 0.0]
                rate[axis] = 2.0 * sign
                true = record.run(0.2, Command(0.25, tuple(rate)))
                record.rates[axis, sign] = sign * true[:, axis]
                record.run(0.5, hover)
                after = record.telemetry[-1].attitude
                record.attitudes[axis, sign] = before, after
    record.left = programs()
    return record


def test_arms_by_itself_on_the_stand(flight):
    assert not flight.armed_at_start
    assert flight.armed
    assert not flight.flying_at_arming
    assert flight.link.steps == flight.calls  # one physics step per call


def test_lifts_off(flight):
    assert flight.lifted
    up = [obs.accel[2] < -11.5 for obs in flight.telemetry[flight.liftoff :]]
    assert any(all(up[i : i + 3]) for i in range(len(up) - 2))


def test_telemetry_is_the_boards_own(flight):
    assert all(obs.exact is None for obs in flight.telemetry)
    times = np.array([obs.time for obs in flight.telemetry])
    assert np.all(np.diff(times) > 0)
    assert min(flight.lags) > -0.001 and max(flight.lags) < 0.05
    flown = times[flight.liftoff :]
    assert 80 < (len(flown) - 1) / (flown[-1] - flown[0]) < 120

    # the accelerometer's constant error shows that the board saw our sensors
    sensors = MotorLink(START, YAW, sensor_seed=SENSOR_SEED)
    expected = np.mean([sensors.sensors()[1] for _ in range(4000)], axis=0)
    accel = np.mean([obs.accel for obs in flight.rest], axis=0)
    np.testing.assert_allclose(accel, expected, atol=0.1)
    gyro = np.mean([obs.gyro for obs in flight.rest], axis=0)
    np.testing.assert_allclose(gyro, 0, atol=0.02)

    yaw, pitch, roll = euler(flight.rest[-1].attitude)
    assert abs(pitch) < 8 and abs(roll) < 8
    assert abs(yaw - np.degrees(YAW)) < 35  # the compass is rough


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("axis", [0, 1, 2], ids=AXES)
def test_body_rate_is_reached_within_200_ms(flight, axis, sign):
    assert flight.rates[axis, sign].max() >= 0.8 * 2.0


@pytest.mark.parametrize("axis, angle", [(0, 2), (1, 1)], ids=AXES[:2])
def test_board_attitude_follows_the_turn(flight, axis, angle):
    before, after = flight.attitudes[axis, 1]
    assert euler(after)[angle] - euler(before)[angle] > 10


def test_leaving_stops_the_program_and_removes_its_folder(flight):
    assert flight.pid not in flight.left and not flight.left
    assert not flight.folder.exists()


@pytest.mark.parametrize(
    "fault", [signal.SIGKILL, signal.SIGSTOP], ids=["dies", "silent"]
)
def test_a_lost_program_raises_and_is_cleaned_up(fault):
    link = MotorLink(START, YAW)
    try:
        with pytest.raises(RuntimeError):
            with ArduPilot(link) as fc:
                for _ in range(100):
                    fc.step()
                pid, folder = running()
                os.kill(pid, fault)
                lost = time.monotonic()
                for _ in range(1000):
                    fc.step()
        assert time.monotonic() - lost < 8
        assert not programs()
        assert not folder.exists()
    finally:
        for left in programs():
            os.kill(left, signal.SIGKILL)


@pytest.mark.parametrize("value", ["fc", ""], ids=["relative", "empty"])
def test_fc_dir_from_another_folder(value, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    folder = tmp_path / value if value else repo.parent / "fc"
    code = "from autopilot.fc.ardupilot import PROGRAM; print(PROGRAM)"
    env = {**os.environ, "FC_DIR": value, "PYTHONPATH": str(repo)}
    printed = subprocess.check_output(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, text=True
    )
    assert Path(printed.strip()) == folder / "ardupilot/build/sitl/bin/arducopter"
