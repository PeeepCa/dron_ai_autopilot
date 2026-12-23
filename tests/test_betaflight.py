import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from autopilot.fc.betaflight import PROGRAM, Betaflight
from autopilot.fc.msp import Parser, pack
from autopilot.sim.motor_link import DT, MotorLink
from autopilot.types import Command

needs_program = pytest.mark.skipif(not PROGRAM.is_file(), reason=f"no {PROGRAM}")


def reply(command, payload=b""):
    body = bytes([len(payload), command]) + payload
    checksum = 0
    for byte in body:
        checksum ^= byte
    return b"$M>" + body + bytes([checksum])


def test_pack_request():
    assert pack(102) == b"$M<\x00\x66\x66"
    assert pack(200, b"\x01\x02") == b"$M<\x02\xc8\x01\x02\xc9"


def test_parser_joined_messages():
    data = reply(102, b"$M>abc") + reply(200)
    assert Parser().feed(data) == [(102, b"$M>abc"), (200, b"")]


@pytest.mark.parametrize("size", [1, 2, 5])
def test_parser_split_messages(size):
    data = reply(102, bytes(range(18))) + reply(108, b"123456")
    parser, found = Parser(), []
    for i in range(0, len(data), size):
        found += parser.feed(data[i : i + size])
    assert found == [(102, bytes(range(18))), (108, b"123456")]


def test_parser_skips_damaged_messages():
    good = reply(102, b"abc")
    wrong_checksum = good[:-1] + bytes([good[-1] ^ 1])
    wrong_payload = good[:5] + b"x" + good[6:]
    data = b"noise$M" + wrong_checksum + b"\x00$" + wrong_payload + reply(108, b"z")
    assert Parser().feed(data) == [(108, b"z")]


def new_link():
    return MotorLink(np.array([0.0, 0.0, -2.0]), 0.0)


def running():
    """Folders of this process's running copies of the program, by process id."""
    found = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            parent = int((proc / "stat").read_text().rpartition(")")[2].split()[1])
            if parent == os.getpid() and (proc / "exe").samefile(PROGRAM):
                found[int(proc.name)] = (proc / "cwd").readlink()
        except OSError:
            pass
    return found


class Flight:
    def __init__(self, fc, link):
        self.fc, self.link = fc, link
        self.command = None
        self.telemetry = []

    def step(self):
        if self.command and self.link.steps % 7 == 0:
            self.fc.send(self.command)
        new = self.fc.step()
        self.telemetry += new
        for obs in new:
            assert obs.time <= self.link.steps * DT + 1e-9

    def run(self, seconds, until=lambda: False):
        """Step until `until` holds, at most `seconds` of link time."""
        end = self.link.steps + round(seconds / DT)
        while self.link.steps < end and not until():
            self.step()
        return until()


@pytest.fixture(scope="module")
def flight():
    """One flight: arm, lift off, then a rate pulse and its reverse on each axis."""
    link = new_link()
    record = {"rates": []}
    with Betaflight(link) as fc:
        flown = Flight(fc, link)
        flown.step()
        record["armed_at_once"] = fc.armed
        record["folders"] = list(running().values())
        assert flown.run(20, lambda: fc.armed), "not armed within 20 s"
        record["flying_before_command"] = link.flying
        record["stand"] = flown.telemetry[-20:]
        lift_start = len(flown.telemetry)
        flown.command = Command(0.35, (0.0, 0.0, 0.0))
        record["lifted"] = flown.run(2, lambda: link.flying)
        flown.run(1)
        record["lift"] = flown.telemetry[lift_start:]
        for axis in range(3):
            for sign in (1, -1):
                rates = [0.0, 0.0, 0.0]
                rates[axis] = sign * 2.0
                flown.command = Command(0.3, tuple(rates))
                start, first = link.steps, len(flown.telemetry)
                reached = flown.run(
                    0.2, lambda: sign * link.observe().gyro[axis] >= 1.6
                )
                flown.run((start - link.steps) * DT + 0.25)
                seen = [sign * o.gyro[axis] for o in flown.telemetry[first:]]
                record["rates"].append((axis, sign, reached, max(seen, default=0.0)))
                flown.command = Command(0.3, (0.0, 0.0, 0.0))
                flown.run(0.2)
        thrusts = []
        for sign in (1, -1) * 5:
            flown.command = Command(0.11, (0.0, sign * 6.0, 0.0))
            for _ in range(60):
                flown.step()
                speeds = link.state["rotor_speeds"] / link.drone.rotor_speed_max
                thrusts.append(np.mean(speeds**2))
        record["low_thrust"] = np.mean(thrusts)
        record["armed_at_end"] = fc.armed
        record["telemetry"] = flown.telemetry
        record["end"] = link.steps * DT
    record["left"] = running()
    return record


@needs_program
def test_arms_by_itself_and_lifts_off(flight):
    assert not flight["armed_at_once"]
    assert not flight["flying_before_command"]
    assert flight["lifted"]
    assert flight["armed_at_end"]


@needs_program
def test_telemetry(flight):
    telemetry = flight["telemetry"]
    times = np.array([o.time for o in telemetry])
    assert np.all(np.diff(times) >= 0)
    assert flight["end"] - times[-1] < 0.1
    for obs in telemetry:
        assert obs.exact is None
        assert np.linalg.norm(obs.attitude) == pytest.approx(1, abs=1e-3)
    assert flight["stand"]
    for obs in flight["stand"]:
        assert obs.accel == pytest.approx([0, 0, -9.81], abs=0.5)
        assert obs.gyro == pytest.approx([0, 0, 0], abs=0.1)
        # level, whatever the heading
        w, x, y, z = obs.attitude
        assert 1 - 2 * (x * x + y * y) > np.cos(np.radians(3))
    # the lift-off that the race waits for
    lift = [o.accel[2] < -11.5 for o in flight["lift"]]
    assert any(all(lift[i : i + 3]) for i in range(len(lift) - 2))


@needs_program
def test_body_rates(flight):
    for axis, sign, reached, seen in flight["rates"]:
        assert reached, f"axis {axis}, sign {sign}: not 1.6 rad/s within 0.2 s"
        assert seen > 1.5, f"axis {axis}, sign {sign}: telemetry shows {seen}"


@needs_program
def test_hard_turns_add_little_to_low_thrust(flight):
    # measured 0.28 with airmode off, 0.51 with it on; hard turns always add some
    assert flight["low_thrust"] < 0.4


@needs_program
def test_exit_stops_program_and_removes_folder(flight):
    assert len(flight["folders"]) == 1
    assert not flight["left"]
    assert not flight["folders"][0].exists()


@needs_program
def test_stops_program_after_error():
    with pytest.raises(KeyError):
        with Betaflight(new_link()) as fc:
            fc.step()
            folders = list(running().values())
            raise KeyError
    assert len(folders) == 1
    assert not running()
    assert not folders[0].exists()


@needs_program
def test_dead_program_raises():
    with pytest.raises(RuntimeError):
        with Betaflight(new_link()) as fc:
            fc.step()
            (pid,) = running()
            os.kill(pid, signal.SIGKILL)
            end = time.monotonic() + 15
            while time.monotonic() < end:
                fc.step()
    assert not running()


@pytest.mark.parametrize("value", ["fc", ""], ids=["relative", "empty"])
def test_fc_dir_from_another_folder(value, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    folder = tmp_path / value if value else repo.parent / "fc"
    code = "from autopilot.fc.betaflight import PROGRAM; print(PROGRAM)"
    env = {**os.environ, "FC_DIR": value, "PYTHONPATH": str(repo)}
    printed = subprocess.check_output(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, text=True
    )
    assert Path(printed.strip()) == folder / "betaflight/obj/main/betaflight_SITL.elf"
