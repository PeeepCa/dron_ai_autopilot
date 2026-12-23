"""Races by seed: `python -m autopilot.race [--vision] [--start N] --seeds N`."""

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from autopilot.controller import Controller
from autopilot.course import Tracker, random_course
from autopilot.pilot import VisionPilot
from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.sim.scenery import Scenery
from autopilot.sim.sensors import Sensors

TIME_LIMIT = 480.0  # s of simulation
VISION_TIME_LIMIT = 120.0


@dataclass(frozen=True)
class Result:
    seed: int
    reason: str  # "finished", "gate hit", "ground hit" or "time limit"
    gates: int  # passed
    time: float  # s of simulation


@dataclass(frozen=True)
class VisionResult(Result):
    worst_error: float  # m, largest distance of the estimated position from the true one
    last_error: float  # m, at the end
    image_ms: float  # median time the pilot spends on a new image


def _link(seed, course):
    # Not the course seed itself, or the factors would repeat the course's draws.
    physics_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    return RotorpyLink(course.start, course.start_yaw, seed=physics_seed)


def _end(event, tracker, sim_time, limit):
    """Why the race is over, or None while it is not."""
    if event in ("gate hit", "ground hit"):
        return event
    if tracker.finished:
        return "finished"
    return "time limit" if sim_time >= limit else None


def fly(seed, controller=None, on_step=None):
    """One race; `on_step(obs, tracker)` sees the start and every physics step."""
    course = random_course(seed)
    controller = controller or Controller(course)
    link = _link(seed, course)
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
        reason = _end(event, tracker, obs.time, TIME_LIMIT)
        if reason:
            return Result(seed, reason, tracker.next_gate, obs.time)


def fly_by_vision(seed, detector=None, on_step=None):
    """One race by images and motion samples; exact state only feeds the simulator and score.

    `on_step(obs, tracker, pilot, image)` sees the start and every physics step.
    """
    course = random_course(seed)
    link = _link(seed, course)
    sensors, scenery = Sensors(seed), Scenery(seed)
    tracker, pilot = Tracker(course), VisionPilot(detector)
    obs = link.observe()
    reason = frame_time = None
    worst, image_times = 0.0, []
    while True:
        image = None
        if link.steps % 4 == 0:
            gates = () if sensors.gates_hidden(obs.time) else course.gates
            image = scenery.draw(gates, obs.exact.position, obs.attitude)
        sensed = sensors.observe(obs, image)
        pilot.sense(sensed)
        estimate = pilot.estimator.now()[0] + course.start
        error = float(np.linalg.norm(estimate - obs.exact.position))
        worst = max(worst, error)
        if on_step:
            on_step(obs, tracker, pilot, image)
        if link.steps % 2 == 0:
            before_step = time.perf_counter()
            command = pilot.step(sensed)
            if sensed.frame_time != frame_time:
                frame_time = sensed.frame_time
                image_times.append(time.perf_counter() - before_step)
        if reason:
            break
        before = obs.exact.position
        obs = link.step(command)
        event = tracker.update(before, obs.exact.position)
        reason = _end(event, tracker, obs.time, VISION_TIME_LIMIT)
    return VisionResult(seed, reason, tracker.next_gate, obs.time,
                        worst, error, 1000 * float(np.median(image_times)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, required=True, help="fly N seeds")
    parser.add_argument("--start", type=int, default=0, help="the first seed")
    parser.add_argument("--vision", action="store_true", help="fly by images and motion samples")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.start < 0:
        parser.error("--start must be at least 0")
    workers = {}
    if args.vision and args.seeds > 1:
        # The races share the cores, so each worker gets one BLAS and one OpenCV thread.
        os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
        workers = {"initializer": cv2.setNumThreads, "initargs": (1,)}

    finished, image_times = 0, []
    seeds = range(args.start, args.start + args.seeds)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(mp_context=context, **workers) as pool:
        for result in pool.map(fly_by_vision if args.vision else fly, seeds):
            finished += result.reason == "finished"
            if args.vision:
                image_times.append(result.image_ms)
                print(f"seed {result.seed}: {result.reason}, {result.gates} gates, "
                      f"{result.time:.1f} s, position error {result.worst_error:.2f} m largest, "
                      f"{result.last_error:.2f} m last", flush=True)
            elif result.reason != "finished":
                print(f"seed {result.seed}: {result.reason}", flush=True)
    summary = f"finished {finished}/{args.seeds}"
    if args.vision:
        summary += f", {np.median(image_times):.1f} ms per image"
    print(summary)
    needed = 95 if args.vision else 100  # percent
    sys.exit(100 * finished < needed * args.seeds)


if __name__ == "__main__":
    main()
