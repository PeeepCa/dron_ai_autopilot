"""Races through a flight controller: `python -m autopilot.fc.race --fc NAME --seeds N`."""

import argparse
import sys
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.controller import CRUISE, Controller
from autopilot.course import DRONE_RADIUS, Tracker, random_course
from autopilot.fc import ardupilot, betaflight
from autopilot.fc.attitude import GyroAttitude
from autopilot.pilot import VisionPilot
from autopilot.race import EXPOSURE, TIME_LIMIT, VISION_TIME_LIMIT, Result, VisionResult, _end
from autopilot.sim.motor_link import MotorLink
from autopilot.sim.scenery import Scenery
from autopilot.types import Command
from autopilot.vision.detector import Detector

BOARDS = {"ardupilot": ardupilot.ArduPilot, "betaflight": betaflight.Betaflight}
PROGRAMS = {"ardupilot": ardupilot, "betaflight": betaflight}
TILT_GAINS = {"ardupilot": 6.0, "betaflight": 10.0}  # D60
SEND_STEPS = 7  # physics steps per command
IMAGE_STEPS = 13  # physics steps per image
IMAGE_DELAY = 0.067  # s
LIFT_OFF = Command(0.4, (0.0, 0.0, 0.0))
LIFT_ACCEL = -11.5  # m/s^2, body down
LIFT_SAMPLES = 3  # in a row
CUT_TIME = 15.0  # s to come down after the commands stop


def fly(fc, seed, vision=False, cut=None, speed=None, detector=None):
    """One race; with `cut`, commands stop then and the drone has to come down."""
    course = random_course(seed)
    physics_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    link = MotorLink(course.start, course.start_yaw, seed=physics_seed,
                     sensor_seed=seed if vision else None)
    tracker = Tracker(course)
    if vision:
        pilot = VisionPilot(detector, tilt_gain=TILT_GAINS[fc],
                            speed=CRUISE if speed is None else speed)
        scenery = Scenery(seed, 0.0 if speed is None else EXPOSURE)
        own_attitude = GyroAttitude()
        to_world = Rotation.from_euler("z", course.start_yaw)
    else:
        controller = Controller(course, tilt_gain=TILT_GAINS[fc])
    lifted, held = False, []  # held: samples that may be the lift-off
    frames, frame, frame_time = deque(), None, None
    sensed = seen_time = reason = None
    worst, image_times = 0.0, []
    with BOARDS[fc](link) as board:
        position = link.observe().exact.position
        while not reason:
            samples = board.step()
            state = link.observe()
            for sample in samples:
                if lifted:
                    new = [sample]
                else:
                    held.append(sample)
                    if sample.accel[2] >= LIFT_ACCEL:
                        if vision:
                            for still in held:
                                own_attitude.rest(still.gyro, still.accel)
                        held = []
                        continue
                    if len(held) < LIFT_SAMPLES:
                        continue
                    lifted, new = True, held
                if not vision:
                    continue
                for one in new:
                    while frames and frames[0][0] <= one.time - IMAGE_DELAY:
                        frame_time, frame = frames.popleft()
                    sensed = replace(one, attitude=own_attitude.turn(one.time, one.gyro),
                                     frame=frame, frame_time=frame_time)
                    pilot.sense(sensed)
            event = tracker.update(position, state.exact.position) if link.flying else None
            position = state.exact.position
            if vision:
                if lifted and link.steps % IMAGE_STEPS == 0:
                    image = scenery.draw(course.gates, position, state.attitude)
                    frames.append((state.time, image))
                estimate = to_world.apply(pilot.estimator.now()[0]) + course.start
                error = float(np.linalg.norm(estimate - position))
                worst = max(worst, error)
            if link.steps % SEND_STEPS == 0 and (cut is None or state.time <= cut):
                if not lifted:
                    command = LIFT_OFF
                elif vision:
                    before_step = time.perf_counter()
                    command = pilot.step(sensed)
                    if sensed.frame_time != seen_time:
                        seen_time = sensed.frame_time
                        image_times.append(time.perf_counter() - before_step)
                else:
                    command = controller.step(state)
                board.send(command)
            if cut is None or state.time <= cut:
                limit = VISION_TIME_LIMIT if vision else TIME_LIMIT
                reason = _end(event, tracker, state.time, limit)
            elif link.flying and (
                position[2] >= -DRONE_RADIUS or not link.control["cmd_motor_speeds"].any()
            ):
                reason = "down"
            elif state.time >= cut + CUT_TIME:
                reason = "time limit"
    if not vision:
        return Result(seed, reason, tracker.next_gate, state.time)
    return VisionResult(seed, reason, tracker.next_gate, state.time,
                        worst, error, 1000 * float(np.median(image_times)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fc", choices=BOARDS, required=True, help="the flight controller")
    parser.add_argument("--seeds", type=int, required=True, help="fly N seeds")
    parser.add_argument("--start", type=int, default=0, help="the first seed")
    parser.add_argument("--vision", action="store_true", help="fly by images and motion samples")
    parser.add_argument("--cut", type=float, help="stop all commands after S seconds")
    parser.add_argument("--speed", type=float, help="top speed in m/s, 2 to 8, with 10 ms exposure")
    parser.add_argument("--gpu", action="store_true", help="run the detector with CUDA")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.start < 0:
        parser.error("--start must be at least 0")
    if args.cut is not None and not 0 < args.cut < np.inf:
        parser.error("--cut must be a finite number above 0")
    if args.speed is not None and not (args.vision and 2 <= args.speed <= 8):
        parser.error("--speed needs --vision and must be from 2 to 8")
    if args.gpu and not args.vision:
        parser.error("--gpu needs --vision")
    program = PROGRAMS[args.fc].PROGRAM
    if not program.exists():
        sys.exit(f"{program} not found: build it with scripts/build_fc.sh")
    if args.vision:
        cv2.setNumThreads(1)  # the program and another race need cores too

    goal = "finished" if args.cut is None else "down"
    detector = Detector(gpu=True) if args.gpu else None
    passed, image_times, times = 0, [], []
    for seed in range(args.start, args.start + args.seeds):
        result = fly(args.fc, seed, vision=args.vision, cut=args.cut,
                     speed=args.speed, detector=detector)
        passed += result.reason == goal
        if result.reason == "finished":
            times.append(result.time)
        if args.vision:
            image_times.append(result.image_ms)
            print(f"seed {result.seed}: {result.reason}, {result.gates} gates, "
                  f"{result.time:.1f} s, position error {result.worst_error:.2f} m largest, "
                  f"{result.last_error:.2f} m last", flush=True)
        elif args.cut is not None:
            print(f"seed {result.seed}: {result.reason}, {result.time:.1f} s", flush=True)
        elif result.reason != goal:
            print(f"seed {result.seed}: {result.reason}", flush=True)
    summary = f"{goal} {passed}/{args.seeds}"
    if args.vision:
        summary += f", {np.median(image_times):.1f} ms per image"
    if args.speed is not None and times:
        summary += f", {np.mean(times):.1f} s on average"
    print(summary)
    needed = 90 if args.vision and args.cut is None else 100  # percent
    sys.exit(100 * passed < needed * args.seeds)


if __name__ == "__main__":
    main()
