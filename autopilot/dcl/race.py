"""Races through the simulator interface, against the stand-in in real time:
`python -m autopilot.dcl.race --seeds N [--start N] [--line] [--speed V]
[--track NAME [--no-layout | --learn]] [--look red] [--no-attitude] [--gpu]`.
"""

import os

if __name__ == "__main__":  # one BLAS thread; read when numpy loads, and by the stand-in
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import subprocess
import sys

import numpy as np

from autopilot import tracks
from autopilot.camera import HEIGHT, WIDTH
from autopilot.course import random_course
from autopilot.dcl.client import Client
from autopilot.pilot import VisionPilot
from autopilot.vision.detector import Detector


def fly(seed, speed=4.0, track=None, look=None, attitude=True, gpu=False, line=False,
        known=None, sensor_seed=None):
    """One race; return the stand-in's summary with "frames_received".

    `known` replaces the track's layout for the pilot: `()` for none, or gates from the start.
    `sensor_seed` is the seed of the sensor errors and images, by default `seed`.
    """
    return _fly(seed, speed, track, look, attitude, gpu, line, known, sensor_seed)[0]


def _fly(seed, speed, track, look, attitude, gpu, line=False, known=None, sensor_seed=None):
    """`fly`, which also returns the pilot."""
    layout, course = tracks.track(track, seed) if track else (None, random_course(seed))
    if known is not None:
        layout = known
    detector = Detector(gpu=gpu)
    detector.raw(np.zeros((HEIGHT, WIDTH, 3), np.uint8))  # the first run is slow
    pilot = VisionPilot(detector, speed=speed, layout=layout, start_yaw=course.start_yaw,
                        background=True, line=line)
    client = Client(pilot)  # bound before the child sends
    command = [sys.executable, "-m", "autopilot.dcl.standin", "--race", "--seed", str(seed)]
    command += ["--track", track] if track else []
    command += ["--look", look] if look else []
    command += [] if attitude else ["--no-attitude"]
    command += [] if sensor_seed is None else ["--sensor-seed", str(sensor_seed)]
    child = None
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        client.run(float("inf"), running=lambda: child.poll() is None)
        # Take the last images until the child is gone and nothing is left.
        while True:
            exited = child.poll() is not None
            if not client.receive(0.1) and exited:
                break
        out = child.stdout.read()
    finally:
        if child:
            child.kill()
            child.wait()
        client.close()
    if child.returncode:
        raise RuntimeError(f"stand-in exited with code {child.returncode}")
    summary = json.loads(out.strip().splitlines()[-1])
    return {**summary, "frames_received": client.frames_received}, pilot


def learn(seed, speed=4.0, track=None, look=None, attitude=True, gpu=False, line=False):
    """Fly without a layout at 8 m/s at most, then race with the learned gates.

    Return the summaries of the flights flown: one if the first did not finish, else two.
    """
    options = {"track": track, "look": look, "attitude": attitude, "gpu": gpu}
    first, pilot = _fly(seed, speed=min(speed, 8.0), known=(), **options)
    if first["reason"] != "finished":
        return [first]
    second, _ = _fly(seed, speed=speed, line=line, known=pilot.learned(),
                     sensor_seed=seed + 500, **options)
    return [first, second]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, required=True, help="fly N seeds, one at a time")
    parser.add_argument("--start", type=int, default=0, help="the first seed")
    parser.add_argument("--line", action="store_true", help="fly the racing line")
    parser.add_argument("--speed", type=float, default=4.0,
                        help="top speed in m/s, 2 to 8 (12 with --line)")
    parser.add_argument("--track", choices=tracks.NAMES, help="race on a competition track")
    parser.add_argument("--look", choices=("red",), help="red gates before a dark world")
    parser.add_argument("--no-layout", action="store_true",
                        help="do not give the pilot the layout of the --track")
    parser.add_argument("--learn", action="store_true",
                        help="fly each seed without a layout, then with the learned gates")
    parser.add_argument("--no-attitude", action="store_true", help="fly without ATTITUDE messages")
    parser.add_argument("--gpu", action="store_true", help="run the detector with CUDA")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.start < 0:
        parser.error("--start must be at least 0")
    top = 12 if args.line else 8
    if not 2 <= args.speed <= top:
        parser.error(f"--speed must be from 2 to {top}")

    if args.no_layout and not args.track:
        parser.error("--no-layout needs --track")
    if args.learn and not args.track:
        parser.error("--learn needs --track")
    if args.learn and args.no_layout:
        parser.error("--learn cannot be used with --no-layout")

    times, failed = [], False
    for seed in range(args.start, args.start + args.seeds):
        options = {"speed": args.speed, "track": args.track, "look": args.look,
                   "attitude": not args.no_attitude, "gpu": args.gpu, "line": args.line}
        if args.learn:
            flights = learn(seed, **options)
        else:
            flights = [fly(seed, known=() if args.no_layout else None, **options)]
        note = " (first flight, counted as failed)" if args.learn and len(flights) == 1 else ""
        for result in flights:
            lost = result["frames_sent"] - result["frames_received"]
            rate = result["command_rate_hz"]
            late = result["late_ms"]
            skipped = result["frames_skipped"]
            starved = 10 * skipped > result["frames_sent"] + skipped
            failed = failed or lost != 0 or not 50 <= rate <= 99 or late > 100 or starved
            print(f"seed {seed}: {result['reason']}, {result['gates']} gates, "
                  f"{result['time']:.1f} s, {lost} lost images, {skipped} skipped, "
                  f"commands at {rate:.1f} Hz, "
                  f"{late:.0f} ms late at most"
                  f"{' (not real time)' if late > 100 else ''}"
                  f"{' (too many skipped images)' if starved else ''}"
                  f"{note}", flush=True)
        if flights[-1]["reason"] == "finished":
            times.append(flights[-1]["time"])
    summary = f"finished {len(times)}/{args.seeds}"
    if times:
        summary += f", {np.mean(times):.1f} s on average"
    print(summary)
    sys.exit(failed or 100 * len(times) < 90 * args.seeds)


if __name__ == "__main__":
    main()
