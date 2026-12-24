"""The race through a flight controller, mostly with a small fake board for the program."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.controller import Controller
from autopilot.course import Course, random_course
from autopilot.fc import ardupilot, betaflight
from autopilot.fc import race as fc_race
from autopilot.pilot import VisionPilot
from autopilot.race import Result, VisionResult
from autopilot.sim.motor_link import DT
from autopilot.types import Command, Observation

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["ardupilot", "betaflight"]
GAINS = {"ardupilot": 6.0, "betaflight": 10.0}
SEED = 2  # its start heading is far from north
STEER = Command(0.25, (0.0, 0.0, 0.5))  # what the fake controller and pilot answer
# what the board's accelerometer shows of the lift-off (z), from 1.5 s on
BUMPS = [-13.0, -13.0, -9.81, -13.0, -13.0, -9.81]


class Board:
    """Instead of a flight controller: four equal motors from the thrust, no rotation.

    `failsafe` is the thrust once commands stop, `drop` the time the motors stop anyway.
    """

    def __init__(self, link, failsafe, drop):
        self.link, self.failsafe, self.drop = link, failsafe, drop
        self.armed = False
        self.command = None
        self.sent = []  # (link time, command)
        self.samples = 0  # telemetry from 1.5 s on
        self.lift_seen = None  # time of the third low sample in a row
        self.rest_accel = None
        self.pushed = self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.closed = True

    def send(self, command):
        now = self.link.steps * DT
        self.sent.append((now, command))
        self.command = command

    def step(self):
        now = self.link.steps * DT
        self.armed = now >= 0.5
        thrust = 0.0
        if self.armed and self.command is not None and now < self.drop:
            silent = now - self.sent[-1][0] > 0.1
            thrust = self.failsafe if silent else self.command.thrust
        self.link.step(np.full(4, np.sqrt(thrust)))
        if self.link.flying and not self.pushed:
            self.link.state["v"] = np.array([2.0, 0.0, 0.0])  # drift north
            self.pushed = True
        if self.link.steps % 4:
            return []
        now = self.link.steps * DT
        gyro, accel = self.link.sensors()
        if self.rest_accel is None:
            self.rest_accel = accel
        z = -9.81
        if now >= 1.5:
            z = BUMPS[self.samples] if self.samples < len(BUMPS) else -13.0
            if self.samples == len(BUMPS) + 2:
                self.lift_seen = now
            self.samples += 1
        # a board's attitude that is far off
        x, y, z_, w = Rotation.from_euler("ZYX", [2.5, 0.0, 0.5]).as_quat()
        return [Observation(now, gyro, np.array([accel[0], accel[1], z]),
                            np.array([w, x, y, z_]))]


class Fakes:
    """The fake boards, controllers and pilots of a test."""

    def __init__(self, monkeypatch):
        self.boards, self.gains, self.controlled, self.sensed, self.stepped = [], [], [], [], []
        self.pilots = []  # (detector, speed)
        self.monkeypatch = monkeypatch
        fakes = self

        class FakeController:
            def __init__(self, course, tilt_gain=10.0):
                fakes.gains.append(tilt_gain)

            def step(self, obs):
                truth = fakes.boards[-1].link.observe()
                fakes.controlled.append((obs, truth))
                return STEER

        class FakePilot:
            def __init__(self, detector=None, tilt_gain=10.0, speed=4.0):
                fakes.gains.append(tilt_gain)
                fakes.pilots.append((detector, speed))
                self.estimator = self
                self.found, self.partials = [], []

            def now(self):
                """The truth, in a frame with heading 0 at the start."""
                link = fakes.boards[-1].link
                course = random_course(SEED)
                turn = Rotation.from_euler("z", -course.start_yaw)
                return turn.apply(link.observe().exact.position - course.start), np.zeros(3)

            def sense(self, obs):
                fakes.sensed.append(obs)

            def step(self, obs):
                fakes.stepped.append(obs)
                return STEER

        monkeypatch.setattr(fc_race, "Controller", FakeController)
        monkeypatch.setattr(fc_race, "VisionPilot", FakePilot)

    def use(self, name, failsafe=0.25, drop=np.inf):
        def board(link):
            self.boards.append(Board(link, failsafe, drop))
            return self.boards[-1]

        self.monkeypatch.setitem(fc_race.BOARDS, name, board)


@pytest.fixture
def fakes(monkeypatch):
    # No built program is needed where the board is fake.
    for module in (ardupilot, betaflight):
        monkeypatch.setattr(module, "PROGRAM", Path(sys.executable))
    return Fakes(monkeypatch)


def steering_started(board):
    """The time of the first command that came from the controller or pilot."""
    return next(time for time, command in board.sent if command == STEER)


def check_start(board):
    assert board.closed
    before = [command for time, command in board.sent if time < board.lift_seen]
    assert before
    # Level and a bit more than hover until the accelerometer shows the lift-off.
    for command in before:
        assert command.body_rates == (0.0, 0.0, 0.0)
        assert 0.25 < command.thrust <= 0.5
    assert board.lift_seen <= steering_started(board) < board.lift_seen + 0.05
    steps = np.diff([time for time, _ in board.sent]) / DT
    assert np.median(steps) == pytest.approx(7)
    assert steps.max() < 8.5


def test_boards():
    assert fc_race.BOARDS == {"ardupilot": ardupilot.ArduPilot,
                              "betaflight": betaflight.Betaflight}


def test_exact_race_steers_by_the_link_state_from_lift_off(fakes):
    fakes.use("ardupilot", drop=3.0)
    result = fc_race.fly("ardupilot", SEED)
    assert type(result) is Result
    assert (result.seed, result.reason, result.gates) == (SEED, "ground hit", 0)
    board, = fakes.boards
    assert result.time == pytest.approx(board.link.steps * DT)
    assert fakes.gains == [GAINS["ardupilot"]]
    check_start(board)
    assert fakes.controlled
    for obs, truth in fakes.controlled:
        assert obs.exact.position == pytest.approx(truth.exact.position, abs=0.1)
        assert obs.exact.velocity == pytest.approx(truth.exact.velocity, abs=0.2)
        assert obs.attitude == pytest.approx(truth.attitude, abs=0.02)


def test_vision_race_has_its_own_attitude_late_images_and_no_exact_state(fakes):
    fakes.use("betaflight", drop=3.0)
    result = fc_race.fly("betaflight", SEED, vision=True)
    assert type(result) is VisionResult
    assert (result.seed, result.reason, result.gates) == (SEED, "ground hit", 0)
    board, = fakes.boards
    assert fakes.gains == [GAINS["betaflight"]]
    check_start(board)
    # Sensor errors are on.
    assert not np.allclose(board.rest_accel, [0, 0, -9.81], atol=1e-3)
    assert fakes.sensed and fakes.stepped
    for obs in fakes.sensed + fakes.stepped:
        assert obs.exact is None
    for obs in fakes.stepped:
        w, x, y, z = obs.attitude
        yaw, pitch, roll = Rotation.from_quat([x, y, z, w]).as_euler("ZYX", degrees=True)
        # level with heading 0, not the board's attitude nor the course's heading
        assert max(abs(yaw), abs(pitch), abs(roll)) < 6
    pictured = [obs for obs in fakes.sensed if obs.frame is not None]
    assert pictured[-1].frame.shape == (360, 640, 3)
    ages = [obs.time - obs.frame_time for obs in pictured]
    assert 0.066 < min(ages) and max(ages) < 0.12
    assert len({obs.frame_time for obs in pictured}) > 30
    # The estimate is turned by the course's start heading before it is scored.
    assert result.worst_error < 0.2
    assert result.last_error < 0.2


@pytest.mark.parametrize("name, vision, failsafe", [
    ("betaflight", False, 0.0),  # motors off
    ("ardupilot", True, 0.2),  # motors on, down to the ground
])
def test_cut_passes_with_motors_off_or_on_the_ground(fakes, name, vision, failsafe):
    fakes.use(name, failsafe=failsafe)
    result = fc_race.fly(name, SEED, vision=vision, cut=2.5)
    assert result.reason == "down"
    assert 2.5 < result.time <= 17.5
    board, = fakes.boards
    assert board.closed
    assert 2.4 < board.sent[-1][0] <= 2.5
    assert fakes.gains == [GAINS[name]]


def test_cut_fails_when_the_drone_never_lifted_off(fakes):
    fakes.use("ardupilot", drop=0.0)
    assert fc_race.fly("ardupilot", SEED, cut=2.5).reason == "time limit"


def test_cut_fails_when_the_drone_is_still_in_the_air_after_15_s(fakes):
    fakes.use("ardupilot", failsafe=0.25)
    result = fc_race.fly("ardupilot", SEED, cut=2.5)
    assert result.reason != "down"
    assert result.time == pytest.approx(17.5, abs=0.1)
    board, = fakes.boards
    assert board.link.observe().exact.position[2] < -1
    assert board.sent[-1][0] <= 2.5


def command_line(monkeypatch, capsys, argv, reason=lambda seed: "finished",
                 times=lambda seed: 26.4, options=None):
    """Exit code, printed text and the flights of `main(argv)` with faked flights."""
    flown = []

    def fake(fc, seed, vision=False, cut=None, speed=None, detector=None):
        flown.append((fc, seed, vision, cut))
        if options is not None:
            options.append((speed, detector))
        if vision:
            return VisionResult(seed, reason(seed), 7, times(seed), 1.43, 0.58, 12.0)
        return Result(seed, reason(seed), 7, times(seed))

    monkeypatch.setattr(fc_race, "fly", fake)
    with pytest.raises(SystemExit) as stop:
        fc_race.main(argv)
    return stop.value.code or 0, capsys.readouterr().out, flown


@pytest.mark.parametrize("vision, failures, passes", [
    (False, 0, True), (False, 1, False), (True, 1, True), (True, 2, False),
])
def test_exit_code(fakes, monkeypatch, capsys, vision, failures, passes):
    argv = ["--fc", "betaflight", "--start", "30", "--seeds", "10"]
    code, out, flown = command_line(
        monkeypatch, capsys, argv + ["--vision"] * vision,
        lambda seed: "gate hit" if seed < 30 + failures else "finished")
    assert flown == [("betaflight", seed, vision, None) for seed in range(30, 40)]
    assert (code == 0) == passes
    assert f"finished {10 - failures}/10" in out
    if failures:
        assert "seed 30: gate hit" in out
    if vision:
        assert "seed 39: finished" in out and "ms per image" in out


@pytest.mark.parametrize("reason, passes", [("down", True), ("time limit", False)])
def test_exit_code_of_a_cut(fakes, monkeypatch, capsys, reason, passes):
    code, _, flown = command_line(
        monkeypatch, capsys, ["--fc", "ardupilot", "--cut", "14", "--seeds", "1"],
        lambda seed: reason)
    assert flown == [("ardupilot", 0, False, 14.0)]
    assert (code == 0) == passes


@pytest.mark.parametrize("cut", ["nan", "inf", "0", "-1"])
def test_impossible_cut_is_a_usage_error(fakes, monkeypatch, capsys, cut):
    code, _, flown = command_line(
        monkeypatch, capsys, ["--fc", "ardupilot", "--cut", cut, "--seeds", "1"],
        lambda seed: "down")
    assert code == 2
    assert not flown


@pytest.mark.parametrize("name", NAMES)
def test_missing_program_is_one_line_naming_the_build_script(tmp_path, name):
    run = subprocess.run(
        [sys.executable, "-m", "autopilot.fc.race", "--fc", name, "--seeds", "1"],
        cwd=ROOT, env={**os.environ, "FC_DIR": str(tmp_path)},
        capture_output=True, text=True, timeout=60)
    assert run.returncode != 0
    line, = (run.stdout + run.stderr).strip().splitlines()
    assert "scripts/build_fc.sh" in line


@pytest.mark.parametrize("options, speed, exposure", [
    ({}, 4.0, 0.0), ({"speed": 6.0}, 6.0, 0.01),
])
def test_speed_and_detector_reach_the_pilot_and_the_images(
        fakes, monkeypatch, options, speed, exposure):
    exposures = []

    class Watched(fc_race.Scenery):
        def __init__(self, seed, exposure=0.0):
            exposures.append(exposure)
            super().__init__(seed, exposure)

    monkeypatch.setattr(fc_race, "Scenery", Watched)
    monkeypatch.setattr(fc_race, "VISION_TIME_LIMIT", 2.0)
    fakes.use("betaflight")
    detector = object()
    fc_race.fly("betaflight", SEED, vision=True, detector=detector, **options)
    assert fakes.pilots == [(detector, speed)]
    assert exposures == [exposure]


@pytest.mark.parametrize("argv, speed", [
    ([], None), (["--speed", "2"], 2.0), (["--speed", "8"], 8.0),
])
def test_the_speed_and_the_average_time_of_the_finished_races(
        fakes, monkeypatch, capsys, argv, speed):
    options = []
    threads = cv2.getNumThreads()
    try:
        _, out, _ = command_line(
            monkeypatch, capsys, ["--fc", "ardupilot", "--vision", "--seeds", "3", *argv],
            lambda seed: "gate hit" if seed == 1 else "finished",
            lambda seed: (20.0, 5.0, 23.0)[seed], options)
    finally:
        cv2.setNumThreads(threads)
    assert options == [(speed, None)] * 3
    summary = out.strip().splitlines()[-1]
    assert summary.startswith("finished 2/3, 12.0 ms per image")
    if speed is None:
        assert "average" not in summary
    else:
        assert summary.endswith(", 21.5 s on average")


@pytest.mark.parametrize("argv, option", [
    (["--speed", "6"], "--speed"), (["--gpu"], "--gpu"),
    (["--vision", "--speed", "1.9"], "--speed"), (["--vision", "--speed", "8.1"], "--speed"),
    (["--vision", "--speed", "nan"], "--speed"),
])
def test_bad_speed_or_gpu_without_vision_is_a_usage_error(
        fakes, monkeypatch, capsys, argv, option):
    monkeypatch.setattr(fc_race, "fly", lambda *a, **k: pytest.fail("flew"))
    with pytest.raises(SystemExit) as stop:
        fc_race.main(["--fc", "ardupilot", "--seeds", "1", *argv])
    error = capsys.readouterr().err
    assert stop.value.code == 2
    assert option in error and "unrecognized" not in error


def test_gpu_gives_the_flights_a_gpu_detector(fakes, monkeypatch, capsys):
    class Session:
        def __init__(self, path, providers):
            pass

        def get_providers(self):
            return ["CUDAExecutionProvider"]

    runtime = SimpleNamespace(preload_dlls=lambda: None, InferenceSession=Session)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    options = []
    threads = cv2.getNumThreads()
    try:
        code, _, _ = command_line(
            monkeypatch, capsys, ["--fc", "betaflight", "--vision", "--gpu", "--seeds", "2"],
            options=options)
    finally:
        cv2.setNumThreads(threads)
    assert code == 0 and len(options) == 2
    assert all(detector.gpu for _, detector in options)


def tilted():
    """An observation rolled by a few degrees, without exact state."""
    x, y, z, w = Rotation.from_euler("x", 0.1).as_quat()
    return Observation(0.0, np.zeros(3), np.array([0.0, 0.0, -9.81]), np.array([w, x, y, z]))


def test_controller_and_pilot_take_a_tilt_gain():
    course = Course(np.zeros(3), 0.0, ())
    for make in (lambda **k: Controller(course, **k), lambda **k: VisionPilot(object(), **k)):
        usual, gentle = make().step(tilted()), make(tilt_gain=6.0).step(tilted())
        assert usual.body_rates[0] == pytest.approx(-1.0, abs=0.05)
        assert gentle.body_rates == pytest.approx(
            (0.6 * usual.body_rates[0], 0.6 * usual.body_rates[1], usual.body_rates[2]))


# One flight of each real program: to lift-off, a moment of steering, then the cut.
# Commands are stopped at a time of the run: ArduPilot lifts off at about 11 s, Betaflight at 5 s.


@pytest.mark.parametrize("name, module, cut", [
    ("ardupilot", ardupilot, 13.0),
    ("betaflight", betaflight, 7.0),
])
def test_real_program_is_flown_and_comes_down_after_the_cut(monkeypatch, name, module, cut):
    if not module.PROGRAM.exists():
        pytest.skip(f"{module.PROGRAM} not built")
    steered = []

    class Watched(Controller):
        def step(self, obs):
            steered.append(obs.time)
            return super().step(obs)

    monkeypatch.setattr(fc_race, "Controller", Watched)
    result = fc_race.fly(name, 0, cut=cut)
    assert steered and min(steered) < cut  # it lifted off and was steered
    assert result.reason == "down"
    assert cut < result.time <= cut + 15
