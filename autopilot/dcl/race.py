"""Races through the simulator interface, against the stand-in in real time:
`python -m autopilot.dcl.race --seeds N [--start N] [--line] [--speed V] [--track NAME [--no-layout]]
[--look red] [--no-attitude] [--gpu]`.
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
        known=None):
    """One race; return the stand-in's summary with "frames_received".

    `known` replaces the track's layout for the pilot: `()` for none, or gates from the start.
    """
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
    return {**summary, "frames_received": client.frames_received}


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

    times, failed = [], False
    for seed in range(args.start, args.start + args.seeds):
        result = fly(seed, speed=args.speed, track=args.track, look=args.look,
                     attitude=not args.no_attitude, gpu=args.gpu, line=args.line,
                     known=() if args.no_layout else None)
        lost = result["frames_sent"] - result["frames_received"]
        rate = result["command_rate_hz"]
        late = result["late_ms"]
        skipped = result["frames_skipped"]
        starved = 10 * skipped > result["frames_sent"] + skipped
        failed = failed or lost != 0 or not 50 <= rate <= 99 or late > 100 or starved
        if result["reason"] == "finished":
            times.append(result["time"])
        print(f"seed {seed}: {result['reason']}, {result['gates']} gates, "
              f"{result['time']:.1f} s, {lost} lost images, {skipped} skipped, commands at {rate:.1f} Hz, "
              f"{late:.0f} ms late at most"
              f"{' (not real time)' if late > 100 else ''}"
              f"{' (too many skipped images)' if starved else ''}", flush=True)
    summary = f"finished {len(times)}/{args.seeds}"
    if times:
        summary += f", {np.mean(times):.1f} s on average"
    print(summary)
    sys.exit(failed or 100 * len(times) < 90 * args.seeds)


if __name__ == "__main__":
    main()
