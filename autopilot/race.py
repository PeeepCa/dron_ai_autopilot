"""Races by seed: `python -m autopilot.race --seeds N`."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from autopilot.controller import Controller
from autopilot.course import Tracker, random_course
from autopilot.sim.rotorpy_link import RotorpyLink

TIME_LIMIT = 480.0  # s of simulation


@dataclass(frozen=True)
class Result:
    seed: int
    reason: str  # "finished", "gate hit", "ground hit" or "time limit"
    gates: int  # passed
    time: float  # s of simulation


def fly(seed, controller=None, on_step=None):
    """One race; `on_step(obs, tracker)` sees the start and every physics step."""
    course = random_course(seed)
    controller = controller or Controller(course)
    # Not the course seed itself, or the factors would repeat the course's draws.
    physics_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    link = RotorpyLink(course.start, course.start_yaw, seed=physics_seed)
    tracker = Tracker(course)
    obs = link.observe()
    if on_step:
        on_step(obs, tracker)
    while True:
        if link.steps % 2 == 0:
            command = controller.step(obs)
        before = obs.exact.position
        obs = link.step(command)
        event = tracker.update(before, obs.exact.position)
        if on_step:
            on_step(obs, tracker)
        if event in ("gate hit", "ground hit"):
            reason = event
        elif tracker.finished:
            reason = "finished"
        elif obs.time >= TIME_LIMIT:
            reason = "time limit"
        else:
            continue
        return Result(seed, reason, tracker.next_gate, obs.time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, required=True, help="fly seeds 0 to N-1")
    seeds = parser.parse_args().seeds
    if seeds < 1:
        parser.error("--seeds must be at least 1")

    finished = 0
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
        for result in pool.map(fly, range(seeds)):
            if result.reason == "finished":
                finished += 1
            else:
                print(f"seed {result.seed}: {result.reason}", flush=True)
    print(f"finished {finished}/{seeds}")
    sys.exit(finished != seeds)


if __name__ == "__main__":
    main()
