import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.course import random_course
from autopilot.dcl.check import verdict
from autopilot.dcl.client import Client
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
