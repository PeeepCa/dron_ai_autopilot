import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil

from autopilot import tracks
from autopilot.controller import Controller
from autopilot.course import Course, Gate
from autopilot.dcl import standin
from autopilot.dcl.vision import Reassembler
from autopilot.race import EXPOSURE
from autopilot.sim.rotorpy_link import MAX_THRUST_TO_WEIGHT
from autopilot.sim.scenery import Scenery
from autopilot.types import Command, ExactState, Observation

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


# Races (--race), in real time.

WAIT = 1.5  # s without any command, from the first IMU message
# Seed 0: nominal hover thrust would read 9.0 m/s^2 in the air, standing still reads 9.81.
RACE_SEED = 0
# The stand-in with one near gate as its random course, which tells the test the exact state.
CHILD = """
import json, socket, sys
import numpy as np
import autopilot.course as course
from autopilot.sim.rotorpy_link import RotorpyLink

port = int(sys.argv.pop(1))
gate = course.Gate(np.array([6.0, 0.0, -2.5]), 0.0)
near = course.Course(np.array([0.0, 0.0, -2.5]), 0.0, (gate,))
course.random_course = lambda seed, n_gates=10: near
side = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
step = RotorpyLink.step

def tell(link, command):
    obs = step(link, command)
    state = [obs.time, *obs.attitude, *obs.exact.position, *obs.exact.velocity]
    side.sendto(json.dumps([float(v) for v in state]).encode(), ("127.0.0.1", port))
    return obs

RotorpyLink.step = tell
from autopilot.dcl import standin
if slow := float(sys.argv.pop(1)):
    sys.path.append("tests")  # the drawing process gets this path too
    from functools import partial
    from test_standin import slow_draw
    standin._draw = partial(slow_draw, slow)
standin.main()
"""

SLOW = 0.15  # s per image, several times the 33 ms between two


def slow_draw(seconds, *view):
    begun = time.perf_counter()
    image = standin._draw(*view)
    time.sleep(max(0.0, begun + seconds - time.perf_counter()))
    return image


def fly_race(options, policy, slow=0.0):
    """One race; after WAIT s, `policy(exact state or None)` gives thrust and rates."""
    vision = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    side = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for sock in (vision, side):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        sock.bind(("127.0.0.1", 0))
        sock.setblocking(False)
    port = free_port()
    conn = mavutil.mavlink_connection(f"udpin:127.0.0.1:{port}", dialect="common")
    command = [
        sys.executable, "-c", CHILD, str(side.getsockname()[1]), str(slow),
        "--race", "--seed", str(RACE_SEED), "--host", "127.0.0.1",
        "--mavlink-port", str(port), "--vision-port", str(vision.getsockname()[1]),
        *options,
    ]
    proc = subprocess.Popen(
        command,
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    reassembler, frames, ages = Reassembler(), [], []
    still, types = [], set()
    state = imu_time = start = commanded = None
    next_command = 0.0
    deadline = time.perf_counter() + 30
    try:
        running = True
        while running:
            running = proc.poll() is None  # one more drain after it exits
            assert time.perf_counter() < deadline, "the race did not end"
            select.select([conn.fd, vision, side], [], [], 0.005)
            # Images first: the telemetry of their sending step is then already there.
            arrived = []
            while True:
                try:
                    packet = vision.recv(2048)
                except BlockingIOError:
                    break
                if frame := reassembler.add(packet):
                    arrived.append(frame)
            while (msg := conn.recv_msg()) is not None:
                types.add(msg.get_type())
                if msg.get_type() == "HIGHRES_IMU":
                    imu_time = msg.time_usec / 1e6
                    start = start or time.perf_counter()
                if commanded is None:
                    still.append(msg)
            for frame in arrived:
                frames.append(frame)
                ages.append(imu_time - frame.sim_time_ns / 1e9)
            while True:
                try:
                    state = json.loads(side.recv(2048))
                except BlockingIOError:
                    break
            now = time.perf_counter()
            if running and start and now - start >= WAIT and now >= next_command:
                next_command = now + 1 / 60
                commanded = commanded or now
                thrust, rates = policy(state)
                conn.mav.set_attitude_target_send(
                    0, 1, 1, 128, [1, 0, 0, 0], *rates, thrust
                )
        ended = time.perf_counter()
        out, err = proc.communicate()
        assert proc.returncode == 0, err
    finally:
        proc.kill()
        proc.wait()
        conn.close()
        vision.close()
        side.close()
    return {
        "summary": json.loads(out.strip().splitlines()[-1]),
        "still": still,
        "types": types,
        "frames": frames,
        "ages": ages,
        "imu_time": imu_time,
        "lost": reassembler.lost,
        "flown": ended - commanded,
    }


def gate_controller():
    """The exact-position controller on the child's one gate."""
    gate = Gate(np.array([6.0, 0.0, -2.5]), 0.0)
    controller = Controller(Course(np.array([0.0, 0.0, -2.5]), 0.0, (gate,)))

    def policy(state):
        if state is None:
            return 0.25, (0.0, 0.0, 0.0)
        values = np.array(state)
        obs = Observation(
            time=state[0], gyro=np.zeros(3), accel=np.zeros(3), attitude=values[1:5],
            exact=ExactState(values[5:8], values[8:11]),
        )
        command = controller.step(obs)
        return command.thrust, command.body_rates

    return policy


@pytest.fixture(scope="module")
def finished():
    """Through the one near gate, without attitude messages."""
    return fly_race(["--no-attitude"], gate_controller())


@pytest.fixture(scope="module")
def crashed():
    """No thrust on the first qualifier in the red look: down from 27.5 m."""
    return fly_race(
        ["--track", "qualifier1", "--look", "red"], lambda state: (0.0, (0.0, 0.0, 0.0))
    )


def hover(state):
    """Hold the height for 6 s of flight, then drop, which ends the race."""
    thrust = 1 / MAX_THRUST_TO_WEIGHT
    if state is not None:
        thrust = thrust + 0.08 * state[10] if state[0] < 6.0 else 0.0
    return min(max(thrust, 0.0), 1.0), (0.0, 0.0, 0.0)


def test_race_does_not_wait_for_a_slow_drawing():
    """Physics stays on time; images are late or skipped, in order, and none is lost."""
    race = fly_race(["--track", "qualifier1", "--look", "red"], hover, slow=SLOW)
    summary, frames = race["summary"], race["frames"]
    assert summary["time"] > 6.0
    assert summary["late_ms"] < 100
    assert race["lost"] == 0
    assert len(frames) == summary["frames_sent"] > 20
    assert (np.diff([frame.sim_time_ns for frame in frames]) > 0).all()
    assert np.median(race["ages"]) > SLOW  # the time it shows, not the time it was sent
    assert summary["frames_skipped"] > summary["frames_sent"]
    # one image per 4 steps: sent, skipped or still on its way at the end
    due = 30 * race["imu_time"]
    assert due - 8 < summary["frames_sent"] + summary["frames_skipped"] <= due + 1


def test_race_skips_few_images_when_a_drawing_takes_longer_than_a_frame():
    """On the Jetson at 50 W a drawing takes 43 ms, with 33 ms between two images."""
    summary = fly_race([], hover, slow=0.045)["summary"]
    assert summary["time"] > 1.0
    assert summary["frames_skipped"] <= 0.1 * summary["frames_sent"]


def test_killed_standin_leaves_no_process():
    """Whatever it started holds its output pipe open as long as it lives."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(20)
        port = str(listener.getsockname()[1])
        proc = subprocess.Popen(
            [sys.executable, "-m", "autopilot.dcl.standin", "--race",
             "--mavlink-port", port, "--vision-port", str(free_port())],
            cwd=Path(__file__).parents[1], stdout=subprocess.PIPE,
        )
        try:
            listener.recv(2048)  # the race is being served
        finally:
            proc.kill()
        proc.communicate(timeout=10)


def test_the_wide_track_reaches_the_standins_race(monkeypatch, capsys):
    flown = []
    monkeypatch.setattr(standin, "race", lambda **options: flown.append(options) or {})
    monkeypatch.setattr(sys, "argv", ["standin", "--race", "--seed", "3", "--track", "wide"])
    standin.main()
    assert [(options["seed"], options["track"]) for options in flown] == [(3, "wide")]


def test_the_sensor_seed_reaches_the_standins_race(monkeypatch, capsys):
    flown = []
    monkeypatch.setattr(standin, "race", lambda **options: flown.append(options) or {})
    monkeypatch.setattr(sys, "argv",
                        ["standin", "--race", "--seed", "3", "--sensor-seed", "503"])
    standin.main()
    assert [(options["seed"], options["sensor_seed"]) for options in flown] == [(3, 503)]


def test_the_sensor_seed_changes_the_standins_errors_and_images_only(monkeypatch):
    """A short real race, with no thrust and nothing drawn."""
    seeds = {}

    class Noisy(standin.Sensors):
        def __init__(self, seed):
            seeds["sensors"] = seed
            super().__init__(seed)

    def scenery(seed, *args, **kwargs):
        seeds["images"] = seed
        return SimpleNamespace(draw=lambda *view: None)

    class Pool:
        """One drawing process, in this one; it draws nothing."""

        def __init__(self, workers, context, initializer, initargs):
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def submit(self, fn, *args):
            future = Future()
            future.set_result(b"image")
            return future

    def link(seed, course):
        seeds["drone and course"] = seed
        return real_link(seed, course)

    real_link = standin._link
    processes = SimpleNamespace(
        parent_process=lambda: SimpleNamespace(join=threading.Event().wait),
        get_context=lambda method: SimpleNamespace(
            Barrier=lambda parties: SimpleNamespace(wait=lambda: None)),
    )
    monkeypatch.setattr(standin, "multiprocessing", processes)
    monkeypatch.setattr(standin, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(standin, "Sensors", Noisy)
    monkeypatch.setattr(standin, "Scenery", scenery)
    monkeypatch.setattr(standin, "_scenery", None, raising=False)
    monkeypatch.setattr(standin, "_link", link)
    monkeypatch.setattr(standin, "_receive", lambda *args: Command(0.0, (0.0, 0.0, 0.0)))
    threads = cv2.getNumThreads()
    try:
        summary = standin.race(3, "127.0.0.1", free_port(), free_port(), sensor_seed=503)
    finally:
        cv2.setNumThreads(threads)

    assert summary["reason"] == "ground hit"
    assert seeds == {"sensors": 503, "images": 503, "drone and course": 3}


def test_race_images_are_the_scenerys(crashed):
    layout, course = tracks.track("qualifier1", RACE_SEED)
    scenery = Scenery(RACE_SEED, EXPOSURE, look="red")
    drawn = []
    for _ in range(4):  # standing still: the same view each time, with other noise
        image = scenery.draw(course.gates, course.start, np.array([1.0, 0.0, 0.0, 0.0]))
        drawn.append(cv2.imencode(".jpg", image)[1].tobytes())
    # Each drawing process has its own Scenery and draws one image before the race.
    assert all(frame.jpeg in drawn[1:] for frame in crashed["frames"][:3])


def test_images_do_not_depend_on_which_process_drew_the_one_before(monkeypatch):
    course = tracks.track("qualifier1", RACE_SEED)[1]
    turned = np.array([np.cos(0.05), 0.0, 0.0, np.sin(0.05)])
    images = []
    for before in (np.array([1.0, 0.0, 0.0, 0.0]), turned):  # what this process drew last
        scenery = Scenery(RACE_SEED, EXPOSURE, look="red")
        scenery.draw(course.gates, course.start, before)
        monkeypatch.setattr(standin, "_scenery", scenery, raising=False)
        images.append(standin._draw(turned, course.gates, course.start, turned))
    assert images[0] == images[1]


def still_values(race, name, *fields):
    return np.array(
        [[getattr(m, f) for f in fields] for m in race["still"] if m.get_type() == name]
    )


def test_race_stands_still_until_the_first_command(finished):
    accel = still_values(finished, "HIGHRES_IMU", "xacc", "yacc", "zacc")
    gyro = still_values(finished, "HIGHRES_IMU", "xgyro", "ygyro", "zgyro")
    assert len(accel) > 0.8 * 120 * WAIT
    # Medians, because the sensors give a wild or missing sample now and then.
    assert np.nanmedian(accel, axis=0) == pytest.approx([0, 0, -9.81], abs=0.3)
    assert np.nanmedian(gyro, axis=0) == pytest.approx([0, 0, 0], abs=0.02)
    # with the sensor errors of our races
    spread = np.nanmedian(np.abs(accel - np.nanmedian(accel, axis=0)), axis=0)
    assert (spread > 0.1).all()


def test_race_without_attitude_messages(finished):
    assert finished["types"] == {"HEARTBEAT", "HIGHRES_IMU"}


def test_race_images_are_67_ms_old(finished):
    # sent while standing too, and none lost
    assert len(finished["frames"]) > 30 * WAIT
    assert finished["lost"] == 0
    assert len(finished["frames"]) >= 0.9 * finished["summary"]["frames_sent"]
    assert min(finished["ages"]) > 0.065
    assert np.median(finished["ages"]) < 0.1


def test_finished_race(finished):
    summary = finished["summary"]
    assert set(summary) == {
        "frames_sent", "commands_received", "command_rate_hz", "heartbeat_rate_hz",
        "reason", "gates", "time", "late_ms", "frames_skipped",
    }
    assert (summary["reason"], summary["gates"]) == ("finished", 1)
    # flight time counts from the first command, not from the start of the stand-in
    assert 1.0 < summary["time"] < 6.0
    assert summary["time"] == pytest.approx(finished["flown"], abs=0.5)
    assert summary["late_ms"] >= 0


def test_crashed_race(crashed):
    summary = crashed["summary"]
    assert (summary["reason"], summary["gates"]) == ("ground hit", 0)
    # a fall of 27.3 m from rest, with some drag
    assert 2.0 < summary["time"] < 3.3


def test_track_race_starts_north_with_attitude_and_red_images(crashed):
    attitude = still_values(crashed, "ATTITUDE", "roll", "pitch", "yaw")
    assert len(attitude) > 0.8 * 120 * WAIT
    assert np.median(attitude, axis=0) == pytest.approx([0, 0, 0], abs=0.02)
    assert np.ptp(attitude, axis=0).max() < 0.01  # it does not move
    jpeg = np.frombuffer(crashed["frames"][0].jpeg, np.uint8)
    b, g, r = cv2.split(cv2.imdecode(jpeg, cv2.IMREAD_COLOR).astype(int))
    assert ((r > 90) & (r > 2 * g) & (r > 2 * b)).sum() > 100  # gates
    assert ((b > 90) & (g > 80) & (b > 2 * r)).sum() > 500  # track line
