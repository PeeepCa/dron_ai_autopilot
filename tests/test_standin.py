import json
import os
import select
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil

from autopilot.dcl.vision import Reassembler

SECONDS = 5
IDLE, IGNORED, ROLL = 1.5, 1.0, 0.6  # phase lengths, from the first IMU message
TELEMETRY = {"HEARTBEAT", "ATTITUDE", "HIGHRES_IMU"}


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def phase_at(elapsed):
    if elapsed < IDLE:
        return "idle"
    if elapsed < IDLE + IGNORED:
        return "ignored"
    if elapsed < IDLE + IGNORED + ROLL:
        return "roll"
    return "after"


def send_command(conn, phase):
    mask, roll_rate, thrust = {
        "ignored": (7, 1.0, 0.9),
        "roll": (128, 0.5, 0.25),
        "after": (128, 0.0, 0.25),
    }[phase]
    conn.mav.set_attitude_target_send(
        0, 1, 1, mask, [1, 0, 0, 0], roll_rate, 0.0, 0.0, thrust
    )


@pytest.fixture(scope="module")
def session():
    """One stand-in run with a client that listens, then commands."""
    vision = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vision.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    vision.bind(("127.0.0.1", 0))
    vision.setblocking(False)
    port = free_port()
    conn = mavutil.mavlink_connection(f"udpin:127.0.0.1:{port}", dialect="common")
    command = [
        sys.executable, "-m", "autopilot.dcl.standin",
        "--seconds", str(SECONDS), "--seed", "0", "--host", "127.0.0.1",
        "--mavlink-port", str(port), "--vision-port", str(vision.getsockname()[1]),
    ]
    proc = subprocess.Popen(
        command,
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    reassembler, frames = Reassembler(), []
    messages = []  # (arrival time, phase, message)
    sent = {"ignored": 0, "roll": 0, "after": 0}
    start = None
    next_command = next_heartbeat = 0.0
    deadline = time.perf_counter() + 25
    try:
        running = True
        while running:
            running = proc.poll() is None  # one more drain after it exits
            assert time.perf_counter() < deadline, "stand-in did not exit"
            select.select([conn.fd, vision], [], [], 0.005)
            while (msg := conn.recv_msg()) is not None:
                now = time.perf_counter()
                if start is None and msg.get_type() == "HIGHRES_IMU":
                    start = now
                phase = phase_at(0 if start is None else now - start)
                messages.append((now, phase, msg))
            while True:
                try:
                    packet = vision.recv(2048)
                except BlockingIOError:
                    break
                if frame := reassembler.add(packet):
                    frames.append(frame)
            now = time.perf_counter()
            # Stop sending near the end, when the stand-in may already be gone.
            if start is None or now - start > SECONDS - 0.5:
                continue
            if now >= next_heartbeat:
                next_heartbeat = now + 0.2
                conn.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0,
                )
            phase = phase_at(now - start)
            if phase != "idle" and now >= next_command:
                next_command = max(next_command + 0.02, now)
                send_command(conn, phase)
                sent[phase] += 1
        out, err = proc.communicate()
        assert proc.returncode == 0, err
    finally:
        proc.kill()
        proc.wait()
        conn.close()
        vision.close()
    return {
        "messages": messages,
        "frames": frames,
        "lost": reassembler.lost,
        "malformed": reassembler.malformed,
        "sent": sent,
        "summary": json.loads(out.strip().splitlines()[-1]),
    }


def of_type(session, name, phase=None):
    return [
        (t, m) for t, p, m in session["messages"]
        if m.get_type() == name and phase in (None, p)
    ]


def test_only_attitude_imu_and_heartbeat_over_mavlink_2(session):
    assert {m.get_type() for _, _, m in session["messages"]} == TELEMETRY
    assert all(m.get_msgbuf()[0] == 0xFD for _, _, m in session["messages"])


def test_telemetry_rates(session):
    imu = [m for _, m in of_type(session, "HIGHRES_IMU")]
    span = (imu[-1].time_usec - imu[0].time_usec) / 1e6
    assert span > SECONDS - 0.5
    assert 100 < (len(imu) - 1) / span < 132
    assert 100 < len(of_type(session, "ATTITUDE")) / span < 132
    beats = [t for t, _ in of_type(session, "HEARTBEAT")]
    assert (len(beats) - 1) / (beats[-1] - beats[0]) >= 1.9


def test_sim_time_keeps_up_with_wall_time(session):
    imu = of_type(session, "HIGHRES_IMU")
    (first_wall, first), (last_wall, last) = imu[0], imu[-1]
    assert last_wall - first_wall > 3
    sim = (last.time_usec - first.time_usec) / 1e6
    assert sim == pytest.approx(last_wall - first_wall, rel=0.05)


def test_camera_frames(session):
    frames = session["frames"]
    assert session["malformed"] == 0
    assert session["summary"]["frames_sent"] == pytest.approx(30 * SECONDS, rel=0.1)
    assert len(frames) >= 0.9 * session["summary"]["frames_sent"]
    for frame in frames:
        image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (360, 640, 3)


def test_holds_level_hover_before_any_command(session):
    for _, m in of_type(session, "ATTITUDE", "idle"):
        assert (m.roll, m.pitch) == pytest.approx((0, 0), abs=0.01)
    imu = of_type(session, "HIGHRES_IMU", "idle")
    assert imu
    for _, m in imu:
        assert (m.xacc, m.yacc, m.zacc) == pytest.approx((0, 0, -9.81), abs=0.1)
        assert (m.xgyro, m.ygyro, m.zgyro) == pytest.approx((0, 0, 0), abs=0.01)
        # accelerometer and gyro only: no magnetometer, pressure or temperature
        assert m.fields_updated == 0b111111


def test_other_type_masks_are_ignored(session):
    attitude = of_type(session, "ATTITUDE", "ignored")
    assert attitude
    assert max(abs(m.roll) for _, m in attitude) < 0.01
    for _, m in of_type(session, "HIGHRES_IMU", "ignored"):
        assert m.zacc == pytest.approx(-9.81, abs=0.1)


def test_commanded_roll_rate_rolls_right(session):
    _, last = of_type(session, "ATTITUDE", "roll")[-1]
    assert 0.1 < last.roll < 0.6
    assert last.pitch == pytest.approx(0, abs=0.05)
    _, imu = of_type(session, "HIGHRES_IMU", "roll")[-1]
    assert imu.xgyro == pytest.approx(0.5, abs=0.1)


def test_summary_line(session):
    summary, sent = session["summary"], session["sent"]
    assert set(summary) == {
        "frames_sent", "commands_received", "command_rate_hz", "heartbeat_rate_hz"
    }
    total = sum(sent.values())
    accepted = sent["roll"] + sent["after"]
    assert 0.9 * accepted <= summary["commands_received"] <= total
    assert 35 < summary["command_rate_hz"] < 60  # sent at 50 Hz
    assert 3.5 < summary["heartbeat_rate_hz"] < 6  # sent at 5 Hz
