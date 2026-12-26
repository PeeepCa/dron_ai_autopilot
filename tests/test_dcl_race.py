import gc
import re
import subprocess
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from autopilot import tracks
from autopilot.dcl import race
from autopilot.course import Gate
from autopilot.dcl.client import Client
from autopilot.pilot import VisionPilot
from autopilot.types import Command


@pytest.fixture
def children(monkeypatch):
    """The processes started during the test; none outlives it."""
    started = []
    init = subprocess.Popen.__init__

    def spy(self, *args, **kwargs):
        init(self, *args, **kwargs)
        started.append(self)

    monkeypatch.setattr(subprocess.Popen, "__init__", spy)
    # A race that never gets a command does not end by itself.
    watchdog = threading.Timer(60, lambda: [p.kill() for p in started])
    watchdog.start()
    yield started
    watchdog.cancel()
    for process in started:
        process.kill()
        process.wait()
    gc.collect()  # a failed race's client may still hold the ports


def test_fly_kills_the_standin_on_an_error(monkeypatch, children):
    def broken(*args, **kwargs):
        raise RuntimeError("broken client")

    monkeypatch.setattr(Client, "run", broken)
    with pytest.raises(RuntimeError, match="broken client"):
        race.fly(0)
    assert children
    assert all(p.poll() is not None for p in children)


@pytest.mark.parametrize("known", [None, ()], ids=["layout", "no layout"])
def test_fly_flies_one_race_through_the_interface(monkeypatch, children, known):
    """A real race: the pilot gives no thrust, so the drone falls from the qualifier's start."""
    pilots, sensed, stepped = [], [], []
    init, sense = VisionPilot.__init__, VisionPilot.sense

    def made(self, *args, **kwargs):
        pilots.append(kwargs)
        init(self, *args, **kwargs)

    def sensing(self, obs):
        sensed.append(obs.time)
        sense(self, obs)

    def fall(self, obs):
        stepped.append((len(sensed), obs.attitude, obs.frame))
        return Command(0.0, (0.0, 0.0, 0.0))

    monkeypatch.setattr(VisionPilot, "__init__", made)
    monkeypatch.setattr(VisionPilot, "sense", sensing)
    monkeypatch.setattr(VisionPilot, "step", fall)

    result = race.fly(0, speed=6.0, track="qualifier1", look="red", attitude=False,
                      known=known)

    assert set(result) == {
        "frames_sent", "commands_received", "command_rate_hz", "heartbeat_rate_hz",
        "reason", "gates", "time", "late_ms", "frames_skipped", "frames_received",
    }
    assert (result["reason"], result["gates"]) == ("ground hit", 0)
    assert 2.0 < result["time"] < 3.3  # 27.3 m, only on the track
    assert 0 < result["frames_received"] <= result["frames_sent"]
    assert result["commands_received"] > 0

    layout, course = tracks.track("qualifier1", 0)
    (options,) = pilots
    assert options["speed"] == 6.0
    assert len(options["layout"] or ()) == (len(layout) if known is None else 0)
    assert options.get("start_yaw", 0.0) == course.start_yaw
    assert options["background"] is True
    assert stepped[0][0] >= 100  # samples sensed while standing, before the first command
    assert (np.diff(sensed) > 0).all()
    assert all(attitude is None for _, attitude, _ in stepped)
    frame = next(f for _, _, f in stepped if f is not None).astype(int)
    b, g, r = frame[..., 0], frame[..., 1], frame[..., 2]
    assert ((r > 90) & (r > 2 * g) & (r > 2 * b)).sum() > 100  # red look
    assert children and all(p.poll() is not None for p in children)


# The command line, with a stand-in `fly`.


def summary(**changes):
    return {
        "frames_sent": 900,
        "frames_received": 900,
        "commands_received": 1800,
        "command_rate_hz": 60.0,
        "heartbeat_rate_hz": 4.0,
        "reason": "finished",
        "gates": 10,
        "time": 20.0,
        "late_ms": 3.0,
        "frames_skipped": 0,
        **changes,
    }


def command_line(monkeypatch, capsys, argv, result=lambda seed: summary()):
    """Run main; return the exit code, the output and the calls of `fly`."""
    calls = []

    def fake(seed, speed=4.0, track=None, look=None, attitude=True, gpu=False, line=False,
             known=None):
        assert not line, "a line without the option"
        assert known is None, "gates without the option"
        calls.append((seed, speed, track, look, attitude, gpu))
        return result(seed)

    monkeypatch.setattr(race, "fly", fake)
    code = 0
    try:
        race.main(argv)
    except SystemExit as exit:
        code = int(exit.code or 0)
    return code, capsys.readouterr().out, calls


def test_flies_each_seed_in_turn_with_the_defaults(monkeypatch, capsys):
    code, _, calls = command_line(monkeypatch, capsys, ["--seeds", "3"])
    assert code == 0
    assert calls == [(seed, 4.0, None, None, True, False) for seed in (0, 1, 2)]


def test_options_reach_the_race(monkeypatch, capsys):
    argv = ["--seeds", "2", "--start", "3000", "--speed", "6", "--track", "california",
            "--look", "red", "--no-attitude", "--gpu"]
    _, _, calls = command_line(monkeypatch, capsys, argv)
    assert calls == [(seed, 6.0, "california", "red", False, True) for seed in (3000, 3001)]


def test_prints_each_race_and_the_summary(monkeypatch, capsys):
    results = {
        3000: summary(time=19.0),
        3001: summary(reason="gate hit", gates=4, time=73.4, frames_received=893,
                      command_rate_hz=57.3, late_ms=137.0, frames_skipped=31),
        3002: summary(time=22.0),
    }
    _, out, _ = command_line(
        monkeypatch, capsys, ["--seeds", "3", "--start", "3000"], results.get
    )
    (line,) = [line for line in out.splitlines() if "3001" in line]
    assert "gate hit" in line
    assert re.search(r"\b4 gates|gates\D{0,3}4\b", line)
    assert "73.4" in line
    assert re.search(r"lost\D{0,10}\b7\b|\b7 lost", line)
    assert "57.3" in line
    assert "137" in line
    assert re.search(r"\b31 skipped", line)
    (total,) = [line for line in out.splitlines() if "finished 2/3" in line]
    assert "20.5" in total  # the average of the finished races


@pytest.mark.parametrize("failed, code", [(0, 0), (1, 0), (2, 1), (10, 1)])
def test_exits_0_only_from_90_percent_finished(monkeypatch, capsys, failed, code):
    def result(seed):
        return summary(reason="ground hit") if seed < failed else summary()

    got, out, _ = command_line(monkeypatch, capsys, ["--seeds", "10"], result)
    assert got == code
    assert f"finished {10 - failed}/10" in out


@pytest.mark.parametrize(
    "changes, code",
    [
        ({"frames_received": 899}, 1),
        ({"command_rate_hz": 50.0}, 0),
        ({"command_rate_hz": 99.0}, 0),
        ({"command_rate_hz": 49.9}, 1),
        ({"command_rate_hz": 99.1}, 1),
    ],
)
def test_one_race_with_a_lost_image_or_a_wrong_rate_fails(monkeypatch, capsys, changes, code):
    def result(seed):
        return summary(**changes) if seed == 1 else summary()

    got, _, _ = command_line(monkeypatch, capsys, ["--seeds", "3"], result)
    assert got == code


@pytest.mark.parametrize("late, code", [(100.0, 0), (101.0, 1)])
def test_a_race_more_than_100_ms_late_fails_and_says_so(monkeypatch, capsys, late, code):
    def result(seed):
        return summary(late_ms=late) if seed == 1 else summary()

    got, out, _ = command_line(monkeypatch, capsys, ["--seeds", "3"], result)
    assert got == code
    said = [line for line in out.splitlines() if "not real time" in line]
    assert len(said) == code
    assert all("seed 1:" in line for line in said)


@pytest.mark.parametrize("skipped, code", [(100, 0), (101, 1)])
def test_a_race_with_over_10_percent_skipped_images_fails_and_says_so(
    monkeypatch, capsys, skipped, code
):
    def result(seed):
        return summary(frames_skipped=skipped) if seed == 1 else summary()

    got, out, _ = command_line(monkeypatch, capsys, ["--seeds", "3"], result)
    assert got == code
    said = [line for line in out.splitlines() if "too many skipped" in line]
    assert len(said) == code
    assert all("seed 1:" in line for line in said)


# The racing line, and the limits of --speed and --start (T78).


@pytest.mark.parametrize("options, line", [({}, False), ({"line": True}, True)])
def test_racing_line_choice_of_fly_reaches_the_pilot(monkeypatch, options, line):
    class PilotMade(Exception):
        pass

    made = []

    def make(*args, **kwargs):
        made.append(kwargs)
        raise PilotMade  # before the client and the stand-in

    monkeypatch.setattr(race, "Detector", lambda gpu=False: SimpleNamespace(raw=lambda image: None))
    monkeypatch.setattr(race, "VisionPilot", make)
    with pytest.raises(PilotMade):
        race.fly(0, **options)
    (kwargs,) = made
    assert kwargs.get("line", False) is line


@pytest.mark.parametrize("argv, speed, line", [
    (["--speed", "2"], 2.0, False),
    (["--speed", "8", "--start", "0"], 8.0, False),
    (["--line"], 4.0, True),
    (["--line", "--speed", "2"], 2.0, True),
    (["--line", "--speed", "12"], 12.0, True),
])
def test_racing_line_option_and_the_speed_reach_the_race(monkeypatch, capsys, argv, speed, line):
    calls = []

    def fake(seed, speed=4.0, track=None, look=None, attitude=True, gpu=False, line=False,
             known=None):
        assert known is None, "gates without the option"
        calls.append((seed, speed, line))
        return summary()

    monkeypatch.setattr(race, "fly", fake)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", *argv])
    assert not stop.value.code
    assert calls == [(0, speed, line)]


@pytest.mark.parametrize("argv, words", [
    (["--speed", "1.9"], ["--speed", "2 to 8"]),
    (["--speed", "8.1"], ["--speed", "2 to 8"]),
    (["--speed", "nan"], ["--speed", "2 to 8"]),
    (["--line", "--speed", "1.9"], ["--speed", "2 to 12"]),
    (["--line", "--speed", "12.1"], ["--speed", "2 to 12"]),
    (["--line", "--speed", "nan"], ["--speed", "2 to 12"]),
    (["--start", "-1"], ["--start"]),
])
def test_racing_line_speed_limits_and_a_negative_start_are_usage_errors(
        monkeypatch, capsys, argv, words):
    flown = []
    monkeypatch.setattr(race, "fly", lambda *args, **kwargs: flown.append(args) or summary())
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", *argv])
    message = capsys.readouterr().err.strip().splitlines()[-1:]
    assert stop.value.code == 2 and not flown, "flew instead of refusing"
    assert "unrecognized" not in message[0]
    assert all(word in message[0] for word in words), message


def test_the_wide_track_reaches_the_race(monkeypatch, capsys):
    code, _, calls = command_line(monkeypatch, capsys, ["--seeds", "1", "--track", "wide"])
    assert code == 0
    assert calls == [(0, 4.0, "wide", None, True, False)]


# Without the track's layout (T83).


def test_other_known_gates_of_fly_are_the_pilots_layout(monkeypatch):
    class PilotMade(Exception):
        pass

    made = []

    def make(*args, **kwargs):
        made.append(kwargs)
        raise PilotMade  # before the client and the stand-in

    monkeypatch.setattr(race, "Detector", lambda gpu=False: SimpleNamespace(raw=lambda image: None))
    monkeypatch.setattr(race, "VisionPilot", make)
    known = (Gate(np.array((9.0, 1.0, 0.5)), 0.2),)
    with pytest.raises(PilotMade):
        race.fly(0, track="qualifier1", known=known)
    (kwargs,) = made
    assert tuple(kwargs["layout"]) == known


def test_no_layout_reaches_every_race(monkeypatch, capsys):
    calls = []

    def fake(seed, speed=4.0, track=None, look=None, attitude=True, gpu=False, line=False,
             known=None):
        calls.append((seed, track, known))
        return summary()

    monkeypatch.setattr(race, "fly", fake)
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "2", "--track", "qualifier1", "--no-layout"])
    assert not stop.value.code
    assert calls == [(0, "qualifier1", ()), (1, "qualifier1", ())]


def test_no_layout_needs_a_track(monkeypatch, capsys):
    flown = []
    monkeypatch.setattr(race, "fly", lambda *args, **kwargs: flown.append(args) or summary())
    with pytest.raises(SystemExit) as stop:
        race.main(["--seeds", "1", "--no-layout"])
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not flown
    assert "unrecognized" not in message
    assert "--no-layout" in message and "--track" in message, message
