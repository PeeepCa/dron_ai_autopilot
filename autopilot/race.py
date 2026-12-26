"""Races by seed: `python -m autopilot.race [--vision [--line] [--speed V] [--gpu] [--no-attitude] [--place NAME | --track NAME [--no-layout | --learn] --look red]] [--start N] --seeds N`."""

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import count

import cv2
import numpy as np

from autopilot import tracks
from autopilot.controller import CRUISE, Controller
from autopilot.course import Tracker, random_course
from autopilot.pilot import VisionPilot
from autopilot.sim.place import Place
from autopilot.sim.rotorpy_link import DT, RotorpyLink
from autopilot.sim.scenery import Scenery
from autopilot.sim.sensors import Sensors
from autopilot.vision.detector import Detector

TIME_LIMIT = 480.0  # s of simulation
VISION_TIME_LIMIT = 120.0
EXPOSURE = 0.01  # s, at a chosen speed
STILL_STEPS = 120  # 1 s of standing before a race without attitude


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


def fly_by_vision(seed, detector=None, on_step=None, speed=None, place=None, track=None,
                  look=None, attitude=True, line=False, known=None, sensor_seed=None):
    """One race by images and motion samples; exact state only feeds the simulator and score.

    Without `attitude` the drone first stands still and the pilot gets none; the result's time
    is that of the flight.

    `known` replaces the track's layout for the pilot: `()` for none, or gates from the start.
    `sensor_seed` is the seed of the sensor errors and images, by default `seed`.

    `on_step(obs, tracker, pilot, image)` sees the start and every physics step.
    """
    layout = None
    if track:
        layout, course = tracks.track(track, seed)
    else:
        course = place.course(seed) if place else random_course(seed)
    if known is not None:
        layout = known
    link = _link(seed, course)
    noise_seed = seed if sensor_seed is None else sensor_seed
    sensors = Sensors(noise_seed)
    scenery = Scenery(noise_seed, 0.0 if speed is None else EXPOSURE, place, look)
    tracker = Tracker(course)
    pilot = VisionPilot(detector, speed=CRUISE if speed is None else speed,
                        layout=layout, start_yaw=course.start_yaw, line=line)
    obs = link.observe()
    reason = frame_time = None
    worst, image_times = 0.0, []
    wait = 0 if attitude else STILL_STEPS
    for tick in count():
        image = None
        if tick % 4 == 0:
            gates = () if sensors.gates_hidden(obs.time) else course.gates
            image = scenery.draw(gates, obs.exact.position, obs.attitude)
        sensed = sensors.observe(obs, image)
        if not attitude:
            sensed = replace(sensed, attitude=None)
        pilot.sense(sensed)
        estimate = pilot.estimator.now()[0] + course.start
        error = float(np.linalg.norm(estimate - obs.exact.position))
        worst = max(worst, error)
        if on_step:
            on_step(obs, tracker, pilot, image)
        if tick < wait:  # time runs, physics does not
            obs = replace(obs, time=(tick + 1) * DT)
            continue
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
        obs = replace(obs, time=obs.time + wait * DT)
        event = tracker.update(before, obs.exact.position)
        reason = _end(event, tracker, obs.time - wait * DT, VISION_TIME_LIMIT)
    return VisionResult(seed, reason, tracker.next_gate, obs.time - wait * DT,
                        worst, error, 1000 * float(np.median(image_times)))


def learn_by_vision(seed, detector=None, speed=None, track=None, look=None, attitude=True,
                    line=False):
    """Fly without a layout at 8 m/s at most, then race with the learned gates.

    The result is the second flight's, or the first's if that did not finish.
    """
    seen = {}
    options = {"detector": detector, "track": track, "look": look, "attitude": attitude}
    first = fly_by_vision(seed, speed=None if speed is None else min(speed, 8.0), known=(),
                          on_step=lambda obs, tracker, pilot, image: seen.update(pilot=pilot),
                          **options)
    if first.reason != "finished":
        return replace(first, reason=f"{first.reason} in the first flight")
    return fly_by_vision(seed, speed=speed, line=line, known=seen["pilot"].learned(),
                         sensor_seed=seed + 500, **options)


def _learn_on_gpu(seed, speed, track, look, attitude, line):
    return learn_by_vision(seed, Detector(gpu=True), speed, track, look, attitude, line)


def _fly_on_gpu(seed, speed, track, look, attitude, line, known):
    return fly_by_vision(seed, detector=Detector(gpu=True), speed=speed, track=track, look=look,
                         attitude=attitude, line=line, known=known)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, required=True, help="fly N seeds")
    parser.add_argument("--start", type=int, default=0, help="the first seed")
    parser.add_argument("--vision", action="store_true", help="fly by images and motion samples")
    parser.add_argument("--line", action="store_true", help="fly the racing line")
    parser.add_argument("--speed", type=float,
                        help="top speed in m/s, 2 to 8 (12 with --line), with 10 ms exposure")
    parser.add_argument("--gpu", action="store_true", help="run the detector with CUDA")
    parser.add_argument("--place", metavar="NAME", help="race in the 3D scan of a real place")
    parser.add_argument("--track", choices=tracks.NAMES, help="race on a competition track")
    parser.add_argument("--look", choices=("red",), help="red gates before a dark world")
    parser.add_argument("--no-layout", action="store_true",
                        help="do not give the pilot the layout of the --track")
    parser.add_argument("--learn", action="store_true",
                        help="fly each seed without a layout, then with the learned gates")
    parser.add_argument("--no-attitude", action="store_true",
                        help="stand still for 1 s, then fly without the attitude")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.start < 0:
        parser.error("--start must be at least 0")
    if args.line and not args.vision:
        parser.error("--line needs --vision")
    top = 12 if args.line else 8
    if args.speed is not None and not (args.vision and 2 <= args.speed <= top):
        parser.error(f"--speed needs --vision and must be from 2 to {top}")
    if args.gpu and not args.vision:
        parser.error("--gpu needs --vision")
    for option, value in (("--track", args.track), ("--look", args.look)):
        if value and not args.vision:
            parser.error(f"{option} needs --vision")
        if value and args.place is not None:
            parser.error(f"{option} cannot be used with --place")
    if args.no_layout and not args.track:
        parser.error("--no-layout needs --track")
    if args.learn and not args.track:
        parser.error("--learn needs --track")
    if args.learn and args.no_layout:
        parser.error("--learn cannot be used with --no-layout")
    if args.no_attitude and not args.vision:
        parser.error("--no-attitude needs --vision")
    if args.no_attitude and args.place is not None:
        parser.error("--no-attitude cannot be used with --place")
    place = None
    if args.place is not None:
        if not args.vision:
            parser.error("--place needs --vision")
        try:
            place = Place(args.place)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
    workers = {}
    if args.vision and args.seeds > 1:
        # The races share the cores, so each worker gets one BLAS and one OpenCV thread.
        os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
        workers = {"initializer": cv2.setNumThreads, "initargs": (1,)}

    race = fly
    if args.vision:
        race = partial(_fly_on_gpu if args.gpu else fly_by_vision, speed=args.speed,
                       track=args.track, look=args.look, attitude=not args.no_attitude,
                       line=args.line, known=() if args.no_layout else None)
    if args.learn:
        race = partial(_learn_on_gpu if args.gpu else learn_by_vision, speed=args.speed,
                       track=args.track, look=args.look, attitude=not args.no_attitude,
                       line=args.line)
    if place:
        # The scan is on the graphics chip: the seeds are flown here, one after another.
        race = partial(fly_by_vision, detector=Detector(gpu=True) if args.gpu else None,
                       speed=args.speed, place=place, line=args.line)

    finished, image_times, times = 0, [], []
    seeds = range(args.start, args.start + args.seeds)
    context = multiprocessing.get_context("spawn")
    with nullcontext() if place else ProcessPoolExecutor(mp_context=context, **workers) as pool:
        for result in (pool.map if pool else map)(race, seeds):
            finished += result.reason == "finished"
            if result.reason == "finished":
                times.append(result.time)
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
    if args.speed is not None and times:
        summary += f", {np.mean(times):.1f} s on average"
    print(summary)
    needed = 95 if args.vision else 100  # percent
    sys.exit(100 * finished < needed * args.seeds)


if __name__ == "__main__":
    main()
