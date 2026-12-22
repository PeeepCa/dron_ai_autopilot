import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autopilot import race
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
