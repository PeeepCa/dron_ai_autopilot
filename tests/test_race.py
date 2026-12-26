import dataclasses
import os
import subprocess
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autopilot import race
from autopilot.course import Course, Gate, random_course
from autopilot.types import Command

ROOT = Path(__file__).resolve().parents[1]


class Constant:
    """Always the same thrust and no rotation."""

    def __init__(self, thrust):
        self.command = Command(thrust, (0.0, 0.0, 0.0))
        self.calls = 0

    def step(self, obs):
        self.calls += 1
        return self.command


def test_seed_0_finishes_all_10_gates_and_reports_every_step():
    seen = []

    def on_step(obs, tracker):
        seen.append((obs.time, tracker.next_gate))

    result = race.fly(0, on_step=on_step)

    assert (result.seed, result.reason, result.gates) == (0, "finished", 10)
    assert 0 < result.time < race.TIME_LIMIT == 480.0
    # Once at the start, then after every 120 Hz physics step.
    times = [time for time, _ in seen]
    assert times[0] == 0
    assert np.diff(times) == pytest.approx(1 / 120)
    assert times[-1] == pytest.approx(result.time)
    assert seen[-1][1] == 10
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.gates = 0


def test_no_thrust_is_a_ground_hit():
    result = race.fly(0, controller=Constant(0.0))
    assert (result.reason, result.gates) == ("ground hit", 0)
    assert 0 < result.time < 2


def test_hovering_runs_into_the_time_limit_at_60_commands_a_second(monkeypatch):
    monkeypatch.setattr(race, "TIME_LIMIT", 0.5)
    controller = Constant(0.25)
    result = race.fly(0, controller=controller)
    assert (result.reason, result.gates) == ("time limit", 0)
    assert result.time == pytest.approx(0.5, abs=1 / 60)
    assert controller.calls == pytest.approx(30, abs=1)


def test_same_seed_gives_the_same_result():
    first, second = (race.fly(3, controller=Constant(0.15)) for _ in range(2))
    assert first == second


class Enough(Exception):
    pass


def thrust_per_mass(seed):
    """Thrust factor over mass factor, read from the accelerometer early in a hover."""

    def on_step(obs, tracker):
        if obs.time > 0.049:
            raise Enough(-obs.accel[2] / 9.81)

    with pytest.raises(Enough) as stop:
        race.fly(seed, controller=Constant(0.25), on_step=on_step)
    return stop.value.args[0]


def test_physics_factors_are_seeded_apart_from_the_course():
    seeds = range(5)
    measured = np.array([thrust_per_mass(seed) for seed in seeds])
    # The course generator's own first draws, used as mass and thrust factors.
    draws = [np.random.default_rng(seed).uniform(0.9, 1.1, 2) for seed in seeds]
    reused = np.array([thrust / mass for mass, thrust in draws])
    assert np.ptp(measured) > 0.02, f"mass and thrust do not vary with the seed: {measured}"
    assert np.abs(measured - reused).max() > 0.02, f"factors repeat course draws: {measured}"


def test_command_line_flies_the_seeds_and_reports():
    run = subprocess.run(
        [sys.executable, "-m", "autopilot.race", "--seeds", "2"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "finished 2/2"


@pytest.mark.parametrize("seeds", ["0", "-2"])
def test_seed_count_below_one_is_a_usage_error(seeds):
    run = subprocess.run([sys.executable, "-m", "autopilot.race", "--seeds", seeds],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 2
    assert "at least 1" in run.stderr


def test_a_negative_start_is_a_usage_error():
    run = subprocess.run([sys.executable, "-m", "autopilot.race", "--seeds", "1", "--start", "-1"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 2
    assert "at least 0" in run.stderr


# Flights by vision, with a fake pilot: the real one is too slow to fly here.

SPIKE = np.array([3.0, 0.0, 0.0])


def estimate(time):
    """The fake pilot's position estimate: wrong by 3 m for a while, else zero."""
    return SPIKE if 0.3 <= time < 0.4 else np.zeros(3)


class FakePilot:
    """Records what it is given and holds one command."""

    thrust = 0.25
    image_seconds = 0.0

    def __init__(self, detector=None, tilt_gain=10.0, speed=4.0, layout=None, start_yaw=0.0,
                 line=False):
        self.detector, self.speed, self.layout = detector, speed, layout
        self.line = line
        self.start_yaw = start_yaw
        self.found, self.partials = [], []
        self.estimator = self
        self.sensed, self.stepped = [], []
        self.frame_time = None

    def now(self):
        return estimate(self.sensed[-1].time if self.sensed else 0.0), np.zeros(3)

    def learned(self):
        return ()

    def sense(self, obs):
        self.sensed.append(obs)

    def step(self, obs):
        assert obs is self.sensed[-1], "step comes after sense, with the same Observation"
        self.stepped.append(obs)
        if obs.frame_time != self.frame_time:
            self.frame_time = obs.frame_time
            time.sleep(self.image_seconds)
        return Command(self.thrust, (0.0, 0.0, 0.0))


def by_vision(monkeypatch, seed=0, limit=1.0, pilot=FakePilot, detector=None, **options):
    """A flight by vision: its result, the pilot and what on_step saw."""
    monkeypatch.setattr(race, "VisionPilot", pilot)
    monkeypatch.setattr(race, "VISION_TIME_LIMIT", limit)
    seen, pilots = [], []

    def on_step(obs, tracker, pilot, image):
        seen.append((obs, image))
        pilots.append(pilot)

    result = race.fly_by_vision(seed, detector=detector, on_step=on_step, **options)
    assert all(p is pilots[0] for p in pilots)
    return result, pilots[0], seen


def test_vision_time_limit_is_120_seconds():
    assert race.VISION_TIME_LIMIT == 120.0
    assert race.TIME_LIMIT == 480.0


def test_vision_flight_ends_at_its_time_limit(monkeypatch):
    detector = object()
    result, pilot, seen = by_vision(monkeypatch, detector=detector)
    assert pilot.detector is detector
    assert (result.seed, result.reason, result.gates) == (0, "time limit", 0)
    assert result.time == pytest.approx(1.0, abs=1 / 60)
    times = [obs.time for obs, _ in seen]
    assert times[0] == 0
    assert np.diff(times) == pytest.approx(1 / 120)
    assert times[-1] == pytest.approx(result.time)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.gates = 1


def test_a_falling_drone_is_a_ground_hit_by_vision(monkeypatch):
    class Falling(FakePilot):
        thrust = 0.0

    result, _, _ = by_vision(monkeypatch, limit=5.0, pilot=Falling)
    assert (result.reason, result.gates) == ("ground hit", 0)
    assert 0 < result.time < 2


def test_pilot_senses_every_step_commands_every_2nd_and_never_gets_exact(monkeypatch):
    _, pilot, seen = by_vision(monkeypatch)
    times = [obs.time for obs, _ in seen]
    sensed = [obs.time for obs in pilot.sensed]
    # The observation that ends the race need not be sensed.
    assert len(times) - 1 <= len(sensed) <= len(times)
    assert sensed == times[: len(sensed)]
    assert [obs.time for obs in pilot.stepped] == sensed[::2]
    assert all(obs.exact is None for obs in pilot.sensed)
    assert all(obs.exact is not None for obs, _ in seen)
    # Sensor errors are on.
    assert not np.allclose(pilot.sensed[5].gyro, seen[5][0].gyro, atol=1e-6)


def test_images_are_drawn_at_30_hz_and_reach_the_pilot_late(monkeypatch):
    _, pilot, seen = by_vision(monkeypatch)
    drawn = [i for i, (_, image) in enumerate(seen[:-1]) if image is not None]
    assert drawn == list(range(0, len(seen) - 1, 4))
    assert seen[0][1].shape == (360, 640, 3) and seen[0][1].dtype == np.uint8
    for step, obs in enumerate(pilot.sensed):
        if step < 8:
            assert obs.frame is None and obs.frame_time is None
        else:
            taken = (step - 8) // 4 * 4
            assert obs.frame_time == pytest.approx(taken / 120)
            assert np.array_equal(obs.frame, seen[taken][1])


def test_images_have_no_gates_while_they_are_hidden(monkeypatch):
    seeds, draws = [], []

    class Hiding(race.Sensors):
        def __init__(self, seed):
            seeds.append(seed)
            super().__init__(seed)

        def gates_hidden(self, time):
            return 0.2 <= time < 0.4

    class Watched(race.Scenery):
        def __init__(self, seed, exposure=0.0, place=None, look=None):
            seeds.append(seed)
            super().__init__(seed, exposure, place, look)

        def draw(self, gates, position, attitude):
            draws.append((len(gates), np.array(position)))
            return super().draw(gates, position, attitude)

    monkeypatch.setattr(race, "Sensors", Hiding)
    monkeypatch.setattr(race, "Scenery", Watched)
    _, _, seen = by_vision(monkeypatch, seed=3)
    assert seeds == [3, 3]
    drawn = [obs for obs, image in seen if image is not None]
    assert len(draws) >= len(drawn) >= 29
    for obs, (gates, position) in zip(drawn, draws):
        assert gates == (0 if 0.2 <= obs.time < 0.4 else 10), obs.time
        assert position == pytest.approx(obs.exact.position)


def test_position_errors_are_estimate_plus_start_against_the_truth(monkeypatch):
    result, _, seen = by_vision(monkeypatch)
    start = random_course(0).start
    errors = [np.linalg.norm(estimate(obs.time) + start - obs.exact.position)
              for obs, _ in seen]
    assert max(errors) > 2.5 > 1.5 > errors[-1]
    assert result.worst_error == pytest.approx(max(errors), abs=0.05)
    assert result.last_error == pytest.approx(errors[-1], abs=0.05)


def test_image_ms_is_the_time_the_pilot_spends_on_a_new_image(monkeypatch):
    class Slow(FakePilot):
        image_seconds = 0.02

    result, _, _ = by_vision(monkeypatch, pilot=Slow)
    assert 19 <= result.image_ms < 100


# The command line, with the flights faked and the worker pool run in this process.


class InlinePool:
    def __init__(self, *args, initializer=None, initargs=(), **kwargs):
        if initializer:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def map(self, fn, *iterables, **kwargs):
        return map(fn, *iterables)

    def submit(self, fn, *args, **kwargs):
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


def command_line(monkeypatch, capsys, argv):
    """Exit code and printed lines of `main(argv)`."""
    monkeypatch.setattr(race, "ProcessPoolExecutor", InlinePool)
    with pytest.raises(SystemExit) as stop:
        race.main(argv)
    return stop.value.code or 0, capsys.readouterr().out.strip().splitlines()


def vision_results(monkeypatch, failed=(), image_ms=lambda seed: 12.0,
                   times=lambda seed: 26.4, options=None):
    """Fake `fly_by_vision`; returns the seeds it was asked to fly."""
    flown = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None):
        assert attitude, "no attitude without the option"
        assert not line, "a line without the option"
        assert place is None, "a place without --place"
        assert track is None and look is None, "a track or a look without the option"
        assert known is None, "gates without the option"
        flown.append(seed)
        if options is not None:
            options.append((speed, detector))
        reason = "gate hit" if seed in failed else "finished"
        return race.VisionResult(seed=seed, reason=reason, gates=7, time=times(seed),
                                 worst_error=1.43, last_error=0.58,
                                 image_ms=image_ms(seed))

    monkeypatch.setattr(race, "fly_by_vision", fake)
    return flown


def test_vision_prints_each_race_the_share_and_the_median_time(monkeypatch, capsys):
    flown = vision_results(monkeypatch, failed=(3001,),
                           image_ms=lambda seed: {3000: 11.0, 3001: 12.0, 3002: 46.0}[seed])
    code, lines = command_line(monkeypatch, capsys,
                               ["--vision", "--start", "3000", "--seeds", "3"])
    assert flown == [3000, 3001, 3002]
    assert code == 1
    for seed, reason in ((3000, "finished"), (3001, "gate hit"), (3002, "finished")):
        line, = [line for line in lines if str(seed) in line]
        for part in (reason, "7", "26.4", "1.4"):
            assert part in line
        assert "0.58" in line or "0.6" in line
    summary = "\n".join(line for line in lines if "300" not in line)
    assert "2/3" in summary
    assert "12" in summary and "23" not in summary  # the median, not the mean


@pytest.mark.parametrize("failures, code", [(0, 0), (1, 0), (2, 1)])
def test_vision_exits_0_only_from_95_percent_finished(monkeypatch, capsys, failures, code):
    flown = vision_results(monkeypatch, failed=range(failures))
    got, lines = command_line(monkeypatch, capsys, ["--vision", "--seeds", "20"])
    assert flown == list(range(20))
    assert got == code
    assert f"{20 - failures}/20" in "\n".join(lines)


def test_vision_workers_use_one_opencv_thread(monkeypatch, capsys):
    threads = []
    before = cv2.getNumThreads()
    cv2.setNumThreads(4)
    vision_results(monkeypatch, image_ms=lambda seed: threads.append(cv2.getNumThreads()) or 12.0)
    try:
        command_line(monkeypatch, capsys, ["--vision", "--seeds", "2"])
    finally:
        cv2.setNumThreads(before)
    assert threads == [1, 1]


@pytest.mark.parametrize("seeds", [1, 2])
def test_only_several_vision_races_are_limited_to_one_thread(monkeypatch, capsys, seeds):
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
    for name in names:
        # Set first, so that whatever main leaves there is removed after the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    seen = []

    def threads(seed):
        seen.append((cv2.getNumThreads(), *(os.environ.get(name) for name in names)))
        return 12.0

    vision_results(monkeypatch, image_ms=threads)
    before = cv2.getNumThreads()
    cv2.setNumThreads(4)
    try:
        command_line(monkeypatch, capsys, ["--vision", "--seeds", str(seeds)])
    finally:
        cv2.setNumThreads(before)
    if seeds == 1:
        (opencv, *blas), = seen
        assert opencv > 1 and "1" not in blas, seen
    else:
        assert seen == [(1, "1", "1")] * seeds


@pytest.mark.parametrize("options, seeds", [([], range(20)), (["--start", "5"], range(5, 25))])
def test_exact_race_output_and_exit_code_stay(monkeypatch, capsys, options, seeds):
    bad = seeds[1]
    flown = []

    def fake(seed):
        flown.append(seed)
        return race.Result(seed, "ground hit" if seed == bad else "finished", 10, 30.0)

    monkeypatch.setattr(race, "fly", fake)
    code, lines = command_line(monkeypatch, capsys, [*options, "--seeds", "20"])
    assert flown == list(seeds)
    # 19 of 20 is not enough without --vision.
    assert code == 1
    assert lines == [f"seed {bad}: ground hit", "finished 19/20"]


@pytest.mark.parametrize("options, speed, exposure", [
    ({}, 4.0, 0.0), ({"speed": None}, 4.0, 0.0),
    ({"speed": 4.0}, 4.0, 0.01), ({"speed": 8.0}, 8.0, 0.01),
])
def test_a_chosen_speed_reaches_the_pilot_and_blurs_the_images(
        monkeypatch, options, speed, exposure):
    exposures = []

    class Watched(race.Scenery):
        def __init__(self, seed, exposure=0.0, place=None, look=None):
            exposures.append(exposure)
            super().__init__(seed, exposure, place, look)

    monkeypatch.setattr(race, "Scenery", Watched)
    _, pilot, _ = by_vision(monkeypatch, limit=0.1, **options)
    assert (pilot.speed, exposures) == (speed, [exposure])


@pytest.mark.parametrize("argv, speed", [
    ([], None), (["--speed", "2"], 2.0), (["--speed", "8"], 8.0),
])
def test_the_speed_and_the_average_time_of_the_finished_races(monkeypatch, capsys, argv, speed):
    options = []
    vision_results(monkeypatch, failed=(1,), options=options,
                   times=lambda seed: (20.0, 5.0, 23.0)[seed])
    _, lines = command_line(monkeypatch, capsys, ["--vision", "--seeds", "3", *argv])
    assert options == [(speed, None)] * 3
    assert lines[-1].startswith("finished 2/3, 12.0 ms per image")
    if speed is None:
        assert "average" not in lines[-1]
    else:
        assert lines[-1].endswith(", 21.5 s on average")


def usage_error(monkeypatch, capsys, argv, option):
    """`main(argv)` refuses the value or use of a known option and flies nothing."""
    flown = vision_results(monkeypatch)
    monkeypatch.setattr(race, "fly", lambda seed: flown.append(seed))
    monkeypatch.setattr(race, "ProcessPoolExecutor", InlinePool)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", *argv])
    error = capsys.readouterr().err
    assert stop.value.code == 2 and not flown
    assert option in error and "unrecognized" not in error


@pytest.mark.parametrize("speed", ["1.9", "8.1", "nan"])
def test_a_speed_outside_2_to_8_is_a_usage_error(monkeypatch, capsys, speed):
    usage_error(monkeypatch, capsys, ["--vision", "--speed", speed], "--speed")


@pytest.mark.parametrize("option", [["--speed", "6"], ["--gpu"]])
def test_speed_and_gpu_need_vision(monkeypatch, capsys, option):
    usage_error(monkeypatch, capsys, option, option[0])


def test_gpu_gives_the_flights_a_gpu_detector_made_in_the_worker(monkeypatch, capsys):
    sessions, early, options = [], [], []

    class Session:
        def __init__(self, path, providers):
            sessions.append(providers)

        def get_providers(self):
            return ["CUDAExecutionProvider"]

    class Pool(InlinePool):
        def __init__(self, *args, **kwargs):
            early.extend(sessions)
            super().__init__(*args, **kwargs)

    runtime = SimpleNamespace(preload_dlls=lambda: None, InferenceSession=Session)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = cv2.getNumThreads()
    vision_results(monkeypatch, options=options)
    monkeypatch.setattr(race, "ProcessPoolExecutor", Pool)
    try:
        with pytest.raises(SystemExit) as stop:
            race.main(["--vision", "--gpu", "--seeds", "2"])
    finally:
        cv2.setNumThreads(threads)
    assert not stop.value.code
    assert len(options) == 2
    assert all(detector.gpu for _, detector in options)
    assert sessions and not early, "the detector belongs to the worker, not the parent"


# Races in a place, with a stand-in for the scan: a gray wall too far away to hide anything.


class StandInPlace:
    """What a race asks of a Place: images with distances, and a course by the seed."""

    def __init__(self):
        self.seeds, self.draws = [], 0

    def draw(self, position, attitude):
        self.draws += 1
        return np.full((360, 640, 3), 90, np.uint8), np.full((360, 640), np.inf)

    def course(self, seed):
        """Two gates straight ahead, away from where the random courses start."""
        self.seeds.append(seed)
        yaw = 1.0
        start, ahead = np.array([5.0, -3.0, -2.0]), np.array([np.cos(yaw), np.sin(yaw), 0.0])
        return Course(start, yaw, tuple(Gate(start + d * ahead, yaw) for d in (8.0, 16.0)))


def test_a_whole_race_by_vision_in_a_place():
    place, seen = StandInPlace(), []

    def on_step(obs, tracker, pilot, image):
        seen.append((obs.exact.position, image))

    result = race.fly_by_vision(0, on_step=on_step, place=place)

    assert (result.seed, result.reason, result.gates) == (0, "finished", 2)
    assert set(place.seeds) == {0}
    assert seen[0][0] == pytest.approx(place.course(0).start)
    assert place.draws >= sum(image is not None for _, image in seen) > 30
    # The estimate is counted from the place's start.
    assert result.worst_error < 3


@pytest.mark.parametrize("speed, exposure", [(None, 0.0), (6.0, 0.01)])
def test_a_place_and_a_speed_reach_the_images(monkeypatch, speed, exposure):
    made = []

    class Watched(race.Scenery):
        def __init__(self, seed, exposure=0.0, place=None, look=None):
            made.append((exposure, place))
            super().__init__(seed, exposure, place, look)

    monkeypatch.setattr(race, "Scenery", Watched)
    place = StandInPlace()
    by_vision(monkeypatch, limit=0.1, place=place, speed=speed)
    assert made == [(exposure, place)]
    assert place.draws > 0


def place_races(monkeypatch, capsys, argv, failed=()):
    """`main(argv)` with faked flights and place: exit code, lines, names asked for, flights."""
    names, flights = [], []

    def make(name):
        names.append(name)
        return StandInPlace()

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None):
        assert attitude, "no attitude without the option"
        assert not line, "a line without the option"
        assert track is None and look is None, "a track or a look without the option"
        assert known is None, "gates without the option"
        flights.append((seed, detector, speed, place))
        reason = "gate hit" if seed in failed else "finished"
        return race.VisionResult(seed, reason, 7, 20.0 + seed, 1.43, 0.58, 12.0)

    monkeypatch.setattr(race, "Place", make)
    monkeypatch.setattr(race, "fly_by_vision", fake)
    # The scan is on the graphics chip: no worker processes.
    monkeypatch.setattr(race, "ProcessPoolExecutor",
                        lambda *args, **kwargs: pytest.fail("made a process pool"))
    with pytest.raises(SystemExit) as stop:
        race.main(argv)
    return stop.value.code or 0, capsys.readouterr().out.strip().splitlines(), names, flights


@pytest.mark.parametrize("seeds", [1, 3])
def test_the_seeds_in_a_place_are_flown_in_one_process_with_one_place(monkeypatch, capsys, seeds):
    code, lines, names, flights = place_races(
        monkeypatch, capsys,
        ["--vision", "--place", "train", "--start", "4", "--seeds", str(seeds)], failed=(5,))
    assert names == ["train"]
    assert [seed for seed, *_ in flights] == list(range(4, 4 + seeds))
    place = flights[0][3]
    assert isinstance(place, StandInPlace)
    assert all(flight[1:] == (None, None, place) for flight in flights)
    assert code == (seeds > 1)
    assert len(lines) == seeds + 1
    assert lines[-1] == f"finished {seeds - (seeds > 1)}/{seeds}, 12.0 ms per image"


def test_place_speed_and_gpu_are_all_passed_on(monkeypatch, capsys):
    class Session:
        def __init__(self, path, providers):
            pass

        def get_providers(self):
            return ["CUDAExecutionProvider"]

    runtime = SimpleNamespace(preload_dlls=lambda: None, InferenceSession=Session)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    code, lines, names, flights = place_races(
        monkeypatch, capsys,
        ["--vision", "--place", "truck", "--speed", "6", "--gpu", "--seeds", "2"])
    assert code == 0
    assert names == ["truck"]
    assert [(seed, speed) for seed, _, speed, _ in flights] == [(0, 6.0), (1, 6.0)]
    assert all(detector.gpu for _, detector, _, _ in flights)
    assert all(isinstance(place, StandInPlace) and place is flights[0][3]
               for *_, place in flights)
    assert lines[-1].endswith(", 20.5 s on average")


def test_no_place_is_made_without_the_option(monkeypatch, capsys):
    monkeypatch.setattr(race, "Place", lambda name: pytest.fail("made a place"))
    flown = vision_results(monkeypatch)
    code, _ = command_line(monkeypatch, capsys, ["--vision", "--seeds", "2"])
    assert (code, flown) == (0, [0, 1])


def test_place_needs_vision(monkeypatch, capsys):
    usage_error(monkeypatch, capsys, ["--place", "train"], "--place")


def test_an_unknown_place_is_a_usage_error(monkeypatch, capsys):
    usage_error(monkeypatch, capsys, ["--vision", "--place", "nowhere"], "train, truck")


def test_a_missing_scan_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.delenv("PLACES_DIR", raising=False)
    usage_error(monkeypatch, capsys, ["--vision", "--place", "train"], "PLACES_DIR")


# The competition tracks and the red look.


@pytest.mark.parametrize("name, look", [
    ("qualifier1", None), ("california", "red"), ("wide", "red"), (None, "red"), (None, None),
])
def test_a_track_gives_the_pilot_the_layout_the_race_the_course_and_the_images_the_look(
        monkeypatch, name, look):
    looks, draws, judged = [], [], []

    class Watched(race.Scenery):
        def __init__(self, seed, exposure=0.0, place=None, look=None):
            looks.append(look)
            super().__init__(seed, exposure, place, look)

        def draw(self, gates, position, attitude):
            draws.append(gates)
            return super().draw(gates, position, attitude)

    class Judge(race.Tracker):
        def __init__(self, course):
            judged.append(course)
            super().__init__(course)

    def same(gates, expected):
        assert len(gates) == len(expected)
        for gate, wanted in zip(gates, expected):
            assert np.array_equal(gate.center, wanted.center) and gate.yaw == wanted.yaw

    monkeypatch.setattr(race, "Scenery", Watched)
    monkeypatch.setattr(race, "Tracker", Judge)
    _, pilot, seen = by_vision(monkeypatch, seed=3, limit=0.1, track=name, look=look)

    layout, course = None, random_course(3)
    if name:
        from autopilot.tracks import track

        layout, course = track(name, 3)
    if layout:
        same(pilot.layout, layout)  # the rough one, not the gates as they stand
    else:
        assert not pilot.layout
    assert looks == [look]
    flown, = judged
    same(flown.gates, course.gates)
    same(draws[0], course.gates)
    assert seen[0][0].exact.position == pytest.approx(course.start)


def option_races(monkeypatch, capsys, argv):
    """`main(argv)` with faked flights: exit code, lines and what each flight was given."""
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None):
        assert attitude, "no attitude without the option"
        assert not line, "a line without the option"
        assert place is None
        assert known is None, "gates without the option"
        flights.append((seed, detector, speed, track, look))
        return race.VisionResult(seed, "finished", 11, 34.0, 0.4, 0.2, 12.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = cv2.getNumThreads()
    try:
        code, lines = command_line(monkeypatch, capsys, argv)
    finally:
        cv2.setNumThreads(threads)
    return code, lines, flights


@pytest.mark.parametrize("argv, name, look", [
    (["--track", "qualifier1"], "qualifier1", None),
    (["--track", "california", "--look", "red"], "california", "red"),
    (["--look", "red"], None, "red"),
    (["--track", "wide"], "wide", None),
])
def test_track_and_look_reach_every_flight(monkeypatch, capsys, argv, name, look):
    code, lines, flights = option_races(
        monkeypatch, capsys, ["--vision", "--speed", "6", "--seeds", "2", *argv])
    assert code == 0
    assert flights == [(seed, None, 6.0, name, look) for seed in (0, 1)]
    assert lines[-1] == "finished 2/2, 12.0 ms per image, 34.0 s on average"


def test_track_and_look_reach_the_flights_with_a_gpu(monkeypatch, capsys):
    monkeypatch.setattr(race, "Detector", lambda gpu=False: SimpleNamespace(gpu=gpu))
    _, _, flights = option_races(
        monkeypatch, capsys,
        ["--vision", "--gpu", "--track", "california", "--look", "red", "--seeds", "1"])
    (_, detector, _, name, look), = flights
    assert detector.gpu
    assert (name, look) == ("california", "red")


@pytest.mark.parametrize("argv, words", [
    (["--track", "california"], ["--track", "--vision"]),
    (["--look", "red"], ["--look", "--vision"]),
    (["--vision", "--place", "train", "--track", "california"], ["--track", "--place"]),
    (["--vision", "--place", "train", "--look", "red"], ["--look", "--place"]),
    (["--vision", "--track", "nowhere"], ["--track", "qualifier1", "california", "wide"]),
    (["--vision", "--look", "blue"], ["--look", "red"]),
])
def test_wrong_use_of_track_or_look_is_a_usage_error(monkeypatch, capsys, argv, words):
    monkeypatch.setattr(race, "Place", lambda name: StandInPlace())
    flown = vision_results(monkeypatch)
    monkeypatch.setattr(race, "fly", lambda seed: flown.append(seed))
    monkeypatch.setattr(race, "ProcessPoolExecutor", InlinePool)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", *argv])
    # The last line alone: the usage above it names every option.
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not flown
    assert "unrecognized" not in message
    assert all(word in message for word in words), message


# Without the simulator's attitude (T70).


def test_without_an_attitude_the_drone_first_stands_still_for_a_second(monkeypatch):
    class Falling(FakePilot):
        thrust = 0.0  # it falls as soon as the physics runs

    result, pilot, seen = by_vision(
        monkeypatch, seed=3, limit=5.0, pilot=Falling, attitude=False)

    assert result.reason == "ground hit"
    assert all(obs.attitude is None and obs.exact is None for obs in pilot.sensed)
    times = np.array([obs.time for obs in pilot.sensed])
    assert times[0] == 0
    assert np.diff(times) == pytest.approx(1 / 120)
    # At rest: gravity and no rotation, with the sensor errors as always.
    standing = times < 1.0 - 1e-6
    accel = np.array([obs.accel for obs in pilot.sensed])
    gyro = np.array([obs.gyro for obs in pilot.sensed])
    assert np.nanmedian(accel[standing], axis=0) == pytest.approx([0, 0, -9.81], abs=0.3)
    assert np.median(gyro[standing], axis=0) == pytest.approx([0, 0, 0], abs=0.02)
    assert (gyro[standing].std(axis=0) > 0.01).all()
    for obs, _ in seen:
        if obs.time <= 1.0:
            assert obs.exact.position == pytest.approx(random_course(3).start)
    # Then it flies, here falls.
    assert np.abs(np.nanmedian(accel[times > 1.2], axis=0)).max() < 5


def test_the_pilot_gets_the_start_yaw_of_the_course(monkeypatch):
    course = dataclasses.replace(random_course(3), start_yaw=0.7)
    monkeypatch.setattr(race, "random_course", lambda seed: course)
    _, pilot, _ = by_vision(monkeypatch, seed=3, limit=0.1, attitude=False)
    assert pilot.start_yaw == 0.7


@pytest.mark.parametrize("argv", [[], ["--track", "california", "--look", "red"], ["--gpu"]])
def test_no_attitude_reaches_every_flight(monkeypatch, capsys, argv):
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None):
        assert not line, "a line without the option"
        assert known is None, "gates without the option"
        flights.append((seed, attitude))
        return race.VisionResult(seed, "finished", 11, 34.0, 0.4, 0.2, 12.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    monkeypatch.setattr(race, "Detector", lambda gpu=False: None)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = cv2.getNumThreads()
    try:
        code, _ = command_line(
            monkeypatch, capsys, ["--vision", "--no-attitude", "--seeds", "2", *argv])
    finally:
        cv2.setNumThreads(threads)
    assert code == 0
    assert flights == [(0, False), (1, False)]


def test_no_attitude_needs_vision(monkeypatch, capsys):
    usage_error(monkeypatch, capsys, ["--no-attitude"], "--no-attitude")


def test_no_attitude_cannot_be_used_with_a_place(monkeypatch, capsys):
    monkeypatch.setattr(race, "Place", lambda name: StandInPlace())
    usage_error(monkeypatch, capsys, ["--vision", "--place", "train", "--no-attitude"],
                "--no-attitude")


# The racing line (T78).


@pytest.mark.parametrize("options, line", [({}, False), ({"line": True}, True)])
def test_racing_line_choice_reaches_the_pilot(monkeypatch, options, line):
    _, pilot, _ = by_vision(monkeypatch, limit=0.1, **options)
    assert pilot.line is line


def line_races(monkeypatch, capsys, argv):
    """`main(argv)` with faked flights, detector and place: exit code and each flight's options."""
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None):
        assert known is None, "gates without the option"
        flights.append({"line": line, "speed": speed, "track": track, "look": look,
                        "attitude": attitude, "gpu": detector is not None,
                        "place": place is not None})
        return race.VisionResult(seed, "finished", 11, 34.0, 0.4, 0.2, 12.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    monkeypatch.setattr(race, "Detector", lambda gpu=False: SimpleNamespace(gpu=gpu))
    monkeypatch.setattr(race, "Place", lambda name: StandInPlace())
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = cv2.getNumThreads()
    try:
        code, _ = command_line(monkeypatch, capsys, argv)
    finally:
        cv2.setNumThreads(threads)
    return code, flights


@pytest.mark.parametrize("argv, expected", [
    ([], {}),
    (["--speed", "2"], {"speed": 2.0}),
    (["--speed", "8.1"], {"speed": 8.1}),
    (["--speed", "12"], {"speed": 12.0}),
    (["--gpu", "--speed", "10", "--track", "california", "--look", "red", "--no-attitude"],
     {"gpu": True, "speed": 10.0, "track": "california", "look": "red", "attitude": False}),
    (["--place", "train", "--speed", "10"], {"place": True, "speed": 10.0}),
])
def test_racing_line_option_reaches_every_flight(monkeypatch, capsys, argv, expected):
    code, flights = line_races(
        monkeypatch, capsys, ["--vision", "--line", "--seeds", "2", *argv])
    flight = {"line": True, "speed": None, "track": None, "look": None, "attitude": True,
              "gpu": False, "place": False, **expected}
    assert code == 0
    assert flights == [flight] * 2


@pytest.mark.parametrize("argv, words", [
    (["--line"], ["--line", "--vision"]),
    (["--vision", "--line", "--speed", "1.9"], ["--speed", "2 to 12"]),
    (["--vision", "--line", "--speed", "12.1"], ["--speed", "2 to 12"]),
    (["--vision", "--line", "--speed", "nan"], ["--speed", "2 to 12"]),
    (["--vision", "--speed", "8.1"], ["--speed", "2 to 8"]),
    (["--vision", "--speed", "12"], ["--speed", "2 to 8"]),
])
def test_racing_line_usage_errors(monkeypatch, capsys, argv, words):
    flown = vision_results(monkeypatch)
    monkeypatch.setattr(race, "fly", lambda seed: flown.append(seed))
    monkeypatch.setattr(race, "ProcessPoolExecutor", InlinePool)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", *argv])
    # The last line alone: the usage above it names every option.
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not flown
    assert "unrecognized" not in message
    assert all(word in message for word in words), message


# Without the track's layout (T83).

MADE_UP = (Gate(np.array((9.0, 1.0, 0.5)), 0.2), Gate(np.array((18.0, -2.0, 0.0)), -0.3))


@pytest.mark.parametrize("known", [(), MADE_UP], ids=["none", "others"])
def test_known_gates_replace_the_layout_and_the_course_stays(monkeypatch, known):
    judged, draws = [], []

    class Watched(race.Scenery):
        def draw(self, gates, position, attitude):
            draws.append(gates)
            return super().draw(gates, position, attitude)

    class Judge(race.Tracker):
        def __init__(self, course):
            judged.append(course)
            super().__init__(course)

    monkeypatch.setattr(race, "Scenery", Watched)
    monkeypatch.setattr(race, "Tracker", Judge)
    _, pilot, seen = by_vision(monkeypatch, seed=3, limit=0.1, track="qualifier1", known=known)

    from autopilot.tracks import track

    course = track("qualifier1", 3)[1]
    assert tuple(pilot.layout or ()) == known
    assert pilot.start_yaw == course.start_yaw
    flown, = judged
    for gates in (flown.gates, draws[0]):
        assert len(gates) == len(course.gates)
        for gate, wanted in zip(gates, course.gates):
            assert np.array_equal(gate.center, wanted.center) and gate.yaw == wanted.yaw
    assert seen[0][0].exact.position == pytest.approx(course.start)


@pytest.mark.parametrize("argv", [[], ["--gpu"], ["--line", "--speed", "12"]])
def test_no_layout_reaches_every_flight(monkeypatch, capsys, argv):
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None):
        flights.append((seed, track, known))
        return race.VisionResult(seed, "finished", 6, 26.0, 0.4, 0.2, 12.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    monkeypatch.setattr(race, "Detector", lambda gpu=False: None)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = cv2.getNumThreads()
    try:
        code, _ = command_line(monkeypatch, capsys, [
            "--vision", "--track", "qualifier1", "--no-layout", "--seeds", "2", *argv])
    finally:
        cv2.setNumThreads(threads)
    assert code == 0
    assert flights == [(0, "qualifier1", ()), (1, "qualifier1", ())]


@pytest.mark.parametrize("argv", [["--vision"], ["--vision", "--look", "red"], []])
def test_no_layout_needs_a_track(monkeypatch, capsys, argv):
    flown = vision_results(monkeypatch)
    monkeypatch.setattr(race, "fly", lambda seed: flown.append(seed))
    monkeypatch.setattr(race, "ProcessPoolExecutor", InlinePool)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", "--no-layout", *argv])
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not flown
    assert "unrecognized" not in message
    assert "--no-layout" in message and "--track" in message, message


# Flown twice: first to learn the gates, then to race them (T86).


@pytest.mark.parametrize("sensor_seed, used", [(None, 3), (503, 503)])
def test_the_sensor_seed_changes_errors_and_images_only(monkeypatch, sensor_seed, used):
    seeds, links = {}, []

    class Watched(race.Scenery):
        def __init__(self, seed, exposure=0.0, place=None, look=None):
            seeds["images"] = seed
            super().__init__(seed, exposure, place, look)

    class Noisy(race.Sensors):
        def __init__(self, seed):
            seeds["sensors"] = seed
            super().__init__(seed)

    class Link(race.RotorpyLink):
        def __init__(self, *args, **kwargs):
            links.append(kwargs["seed"])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(race, "Scenery", Watched)
    monkeypatch.setattr(race, "Sensors", Noisy)
    monkeypatch.setattr(race, "RotorpyLink", Link)
    _, _, seen = by_vision(monkeypatch, seed=3, limit=0.1, sensor_seed=sensor_seed)
    race._link(3, random_course(3))

    assert seeds == {"images": used, "sensors": used}
    assert links[0] == links[1]  # the drone of the race's seed
    assert seen[0][0].exact.position == pytest.approx(random_course(3).start)


@pytest.mark.parametrize("event", [None, "gate hit"], ids=["finished", "failed"])
def test_learn_flies_again_with_the_learned_gates_only_after_a_finish(monkeypatch, event):
    pilots, seeds = [], []

    class Learner(FakePilot):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pilots.append(self)

        def learned(self):
            return MADE_UP

    class Soon(race.Tracker):
        """The race ends at the 20th physics step, after the first image."""

        def __init__(self, course):
            self.count, self.steps = len(course.gates), 0
            super().__init__(course)

        def update(self, p0, p1):
            self.steps += 1
            if self.steps < 20:
                return None
            if event is None:
                self.next_gate = self.count
            return event

    class Noisy(race.Sensors):
        def __init__(self, seed):
            seeds.append(seed)
            super().__init__(seed)

    monkeypatch.setattr(race, "VisionPilot", Learner)
    monkeypatch.setattr(race, "Tracker", Soon)
    monkeypatch.setattr(race, "Sensors", Noisy)

    result = race.learn_by_vision(3, speed=12.0, track="qualifier1", line=True)

    flights = [(tuple(p.layout or ()), p.speed, p.line) for p in pilots]
    if event:
        assert flights == [((), 8.0, False)]
        assert result.reason != "finished"
    else:
        assert flights == [((), 8.0, False), (MADE_UP, 12.0, True)]
        assert seeds == [3, 503]
        assert (result.seed, result.reason) == (3, "finished")


def learn_command_line(monkeypatch, capsys, argv, failed=()):
    """`main(argv)` with faked flights: exit code, lines and what each flight was given.

    The second flight takes 20 s, the first 40 s; seeds in `failed` fail the first.
    """
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             attitude=True, line=False, known=None, sensor_seed=None):
        first = known == ()
        flights.append((seed, seed if sensor_seed is None else sensor_seed, speed, line, known,
                        track, look, attitude, detector is not None))
        if on_step:
            on_step(None, None, SimpleNamespace(learned=lambda: MADE_UP), None)
        reason = "gate hit" if first and seed in failed else "finished"
        return race.VisionResult(seed, reason, 6, 40.0 if first else 20.0, 0.4, 0.2, 12.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    monkeypatch.setattr(race, "Detector", lambda gpu=False: SimpleNamespace(gpu=gpu))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = cv2.getNumThreads()
    try:
        code, lines = command_line(monkeypatch, capsys, argv)
    finally:
        cv2.setNumThreads(threads)
    return code, lines, flights


@pytest.mark.parametrize("argv, first, second, line, rest", [
    (["--speed", "12", "--line"], 8.0, 12.0, True, (None, True, False)),
    (["--speed", "6", "--look", "red", "--no-attitude", "--gpu"], 6.0, 6.0, False,
     ("red", False, True)),
    ([], None, None, False, (None, True, False)),
])
def test_learn_gives_each_flight_its_options(monkeypatch, capsys, argv, first, second, line,
                                             rest):
    code, lines, flights = learn_command_line(
        monkeypatch, capsys,
        ["--vision", "--learn", "--track", "qualifier1", "--start", "3", "--seeds", "2", *argv])
    assert code == 0
    look, attitude, gpu = rest
    assert flights == [
        flight
        for seed in (3, 4)
        for flight in [
            (seed, seed, first, False, (), "qualifier1", look, attitude, gpu),
            (seed, seed + 500, second, line, MADE_UP, "qualifier1", look, attitude, gpu),
        ]
    ]
    assert lines[-1].startswith("finished 2/2")
    if second:
        assert lines[-1].endswith(", 20.0 s on average")  # the second flight's


def test_learn_counts_a_failed_first_flight_and_says_so(monkeypatch, capsys):
    code, lines, flights = learn_command_line(
        monkeypatch, capsys,
        ["--vision", "--learn", "--track", "qualifier1", "--speed", "8", "--seeds", "2"],
        failed=(1,))
    assert code == 1
    assert [(flight[0], flight[4]) for flight in flights] == [(0, ()), (0, MADE_UP), (1, ())]
    said, = [line for line in lines if line.startswith("seed 1:")]
    assert "first" in said.lower() and "gate hit" in said
    assert lines[-1].startswith("finished 1/2")
    assert lines[-1].endswith(", 20.0 s on average")


@pytest.mark.parametrize("argv, other", [
    (["--vision"], "--track"),
    (["--vision", "--track", "qualifier1", "--no-layout"], "--no-layout"),
])
def test_wrong_use_of_learn_is_a_usage_error(monkeypatch, capsys, argv, other):
    flown = vision_results(monkeypatch)
    monkeypatch.setattr(race, "ProcessPoolExecutor", InlinePool)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", "--learn", *argv])
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not flown
    assert "unrecognized" not in message
    assert "--learn" in message and other in message, message
