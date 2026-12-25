import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from pymavlink.dialects.v20 import common as mavlink
from scipy.spatial.transform import Rotation

from autopilot.course import random_course
from autopilot.dcl.check import verdict
from autopilot.dcl.client import Client
from autopilot.dcl.vision import split_frame
from autopilot.types import Command

ROOT = Path(__file__).parents[1]
RUN = 3  # s the client flies
ROLL_FROM, ROLL_TO, ROLL_RATE = 1.0, 1.6, 0.5  # s, s, rad/s


def stats(sent=150, rate=60.0, heartbeat=5.0):
    return {
        "frames_sent": sent,
        "commands_received": 300,
        "command_rate_hz": rate,
        "heartbeat_rate_hz": heartbeat,
    }


@pytest.mark.parametrize(
    "received, given",
    [
        (150, stats()),
        (135, stats(sent=135)),
        (150, stats(rate=50.0)),
        (150, stats(rate=99.0)),
        (150, stats(heartbeat=2.0)),
    ],
)
def test_verdict_passes(received, given):
    assert verdict(received, given, 5) == []


@pytest.mark.parametrize(
    "received, given",
    [
        (149, stats()),  # 1 lost frame
        (100, stats(sent=100)),  # too few frames
        (150, stats(rate=49.0)),
        (150, stats(rate=100.0)),
        (150, stats(heartbeat=1.9)),
    ],
)
def test_verdict_reports_the_one_failure(received, given):
    messages = verdict(received, given, 5)
    assert len(messages) == 1
    assert isinstance(messages[0], str) and messages[0]


def test_verdict_fails_when_no_frame_was_sent():
    assert verdict(0, stats(sent=0), 5)


class Recorder:
    """Holds level, rolling right for a moment; keeps what it was given."""

    def __init__(self):
        self.seen = []

    def step(self, obs):
        self.seen.append(obs)
        since = obs.time - self.seen[0].time
        rate = ROLL_RATE if ROLL_FROM <= since < ROLL_TO else 0.0
        return Command(0.25, (rate, 0.0, 0.0))


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def flight():
    """The client flying a real stand-in process."""
    mavlink_port, vision_port = free_port(), free_port()
    recorder = Recorder()
    client = Client(recorder, mavlink_port=mavlink_port, vision_port=vision_port)
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "autopilot.dcl.standin",
            "--seconds", str(RUN + 2),
            "--mavlink-port", str(mavlink_port), "--vision-port", str(vision_port),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        client.run(RUN)
        out, _ = proc.communicate(timeout=15)
    finally:
        proc.kill()
        proc.wait()
    assert proc.returncode == 0
    return recorder.seen, client.frames_received, json.loads(out.strip().splitlines()[-1])


def test_steps_at_60_hz_with_time_moving_forward(flight):
    seen, _, _ = flight
    times = np.array([obs.time for obs in seen])
    assert len(seen) == pytest.approx(60 * RUN, rel=0.15)
    assert (np.diff(times) >= 0).all()
    assert times[-1] - times[0] == pytest.approx(RUN, rel=0.15)


def test_imu_and_no_exact_state(flight):
    seen, _, _ = flight
    assert all(obs.exact is None for obs in seen)
    np.testing.assert_allclose(seen[0].accel, [0, 0, -9.81], atol=0.1)
    np.testing.assert_allclose(seen[0].gyro, [0, 0, 0], atol=0.01)


def test_attitude_follows_the_commanded_roll(flight):
    seen, _, _ = flight
    np.testing.assert_allclose(np.abs(seen[0].attitude[1:3]), [0, 0], atol=0.01)
    first, last = (Rotation.from_quat(np.roll(o.attitude, -1)) for o in (seen[0], seen[-1]))
    assert first.as_euler("ZYX")[0] == pytest.approx(random_course(0).start_yaw, abs=0.05)
    x, y, z, w = (first.inv() * last).as_quat()
    assert np.linalg.norm([w, x, y, z]) == pytest.approx(1)
    # about 0.3 rad to the right: positive x for positive w
    assert 0.08 < x * np.sign(w) < 0.25
    assert abs(y) < 0.03
    assert max(obs.gyro[0] for obs in seen) == pytest.approx(ROLL_RATE, abs=0.1)


def test_camera_frames_reach_the_autopilot(flight):
    seen, frames_received, summary = flight
    assert frames_received >= 0.9 * 30 * RUN
    assert frames_received <= summary["frames_sent"]
    later = [obs for obs in seen if obs.time - seen[0].time > 0.5]
    for obs in later:
        assert obs.frame.shape == (360, 640, 3)
        assert obs.frame.dtype == np.uint8
        assert obs.frame_time == pytest.approx(obs.time, abs=0.5)
    frame_times = [obs.frame_time for obs in later]
    assert frame_times == sorted(frame_times)
    assert len(set(frame_times)) > 0.8 * 30 * (RUN - 0.5)


def test_standin_gets_commands_and_heartbeats(flight):
    _, _, summary = flight
    assert 50 <= summary["command_rate_hz"] <= 70
    assert summary["heartbeat_rate_hz"] > 2


def test_check_command_passes():
    result = subprocess.run(
        [sys.executable, "-m", "autopilot.dcl.check", "--seconds", "5"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "lost" in result.stdout.lower()


# Every motion sample, and flights without ATTITUDE messages.

IMU_RATE = 120  # Hz
T0 = 5.0  # s, time of the first sample


class Sensing:
    """Keeps what it is given by `sense` and by `step`."""

    def __init__(self):
        self.sensed, self.stepped, self.sensed_at_step = [], [], []

    def sense(self, obs):
        self.sensed.append(obs)

    def step(self, obs):
        self.stepped.append(obs)
        self.sensed_at_step.append(self.sensed[-1].time if self.sensed else None)
        return Command(0.25, (0.0, 0.0, 0.0))


def sample_time(i):
    return T0 + i / IMU_RATE


def feed(samples, per_turn, attitude, ahead=0, image_time=None):
    """The client's run, given `per_turn` more samples each time round its loop.

    The newest ATTITUDE that has arrived is `ahead` samples past the newest IMU sample.
    """
    mavlink_port, vision_port = free_port(), free_port()
    pilot = Sensing()
    client = Client(pilot, mavlink_port=mavlink_port, vision_port=vision_port)
    simulator = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    class Out:
        def write(self, data):
            simulator.sendto(data, ("127.0.0.1", mavlink_port))

    mav = mavlink.MAVLink(Out(), srcSystem=1, srcComponent=1)
    sent = attitudes = 0
    end = None

    def send_attitude(i):
        mav.attitude_send(round(sample_time(i) * 1e6) // 1000, 0, 0, i / 1000, 0, 0, 0)

    def running():
        nonlocal sent, attitudes, end
        time.sleep(0.002)
        for i in range(sent, min(sent + per_turn, samples)):
            usec = round(sample_time(i) * 1e6)
            while attitude and attitudes <= i:
                send_attitude(attitudes)
                attitudes += 1
            mav.highres_imu_send(usec, i / 100, 0, -9.81, 0, i / 1000, 0,
                                 0, 0, 0, 0, 0, 0, 0, 0b111111)
            sent += 1
        while attitude and attitudes < sent + ahead:
            send_attitude(attitudes)
            attitudes += 1
        if sent < samples:
            return True
        end = end or time.perf_counter() + 0.2
        return time.perf_counter() < end

    if image_time is not None:
        jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
        for packet in split_frame(jpeg, 0, round(image_time * 1e9)):
            simulator.sendto(packet, ("127.0.0.1", vision_port))
    try:
        client.run(30, running=running)
    finally:
        simulator.close()
    return pilot


def assert_every_sample_once_in_order(pilot, samples):
    index = np.arange(samples)
    assert [o.time for o in pilot.sensed] == pytest.approx(list(sample_time(index)), abs=1e-5)
    np.testing.assert_allclose([o.accel[0] for o in pilot.sensed], index / 100, atol=1e-5)
    np.testing.assert_allclose([o.gyro[1] for o in pilot.sensed], index / 1000, atol=1e-5)
    # a step comes after the sense of its own newest sample
    assert pilot.sensed_at_step == [o.time for o in pilot.stepped]


@pytest.mark.parametrize("per_turn, ahead", [(1, 0), (7, 0), (1, 1)])
def test_sense_gets_every_sample_with_the_attitude_of_its_time(per_turn, ahead):
    pilot = feed(240, per_turn, attitude=True, ahead=ahead)
    assert_every_sample_once_in_order(pilot, 240)
    assert pilot.stepped
    for seen in (pilot.sensed, pilot.stepped):
        yaws = [Rotation.from_quat(np.roll(o.attitude, -1)).as_euler("ZYX")[0] for o in seen]
        expected = [(o.time - T0) * IMU_RATE / 1000 for o in seen]
        np.testing.assert_allclose(yaws, expected, atol=1e-5)
    # no wait when the attitude is there
    assert pilot.stepped[0].time - T0 < 0.5


def test_without_attitude_messages_commands_start_after_1_s_of_samples():
    pilot = feed(360, 1, attitude=False)  # 3 s of samples, sent faster than real time
    assert pilot.stepped, "no command without ATTITUDE messages"
    assert pilot.stepped[0].time - T0 >= 1.0 - 1e-5
    assert_every_sample_once_in_order(pilot, 360)
    assert all(o.attitude is None for o in pilot.sensed + pilot.stepped)


@pytest.mark.parametrize("image_time, handed_on", [(T0 - 0.1, False), (T0, True)])
def test_no_image_older_than_the_first_motion_sample(image_time, handed_on):
    """The estimator has no attitude for an earlier image."""
    pilot = feed(60, 1, attitude=True, image_time=image_time)
    assert pilot.stepped
    assert all((obs.frame is not None) == handed_on for obs in pilot.stepped)
