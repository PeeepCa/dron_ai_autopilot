"""Fly our autopilot in gate-race-sim, which is started separately; race after race until Ctrl-C."""

import os

if __name__ == "__main__":  # one BLAS thread; read when numpy loads
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np

from autopilot.camera import HEIGHT, WIDTH
from autopilot.course import Gate
from autopilot.dcl.client import Client
from autopilot.pilot import VisionPilot
from autopilot.vision.detector import Detector

SILENCE = 1.0  # s without a packet: the race is over


class _Listener(Client):
    heard = None  # time of the newest packet

    def receive(self, timeout):
        got = super().receive(timeout)
        if got:
            self.heard = time.perf_counter()
        return got


def layout(path):
    """The gates of a track file, seen from the start, and the start yaw."""
    track = json.loads(Path(path).read_text(encoding="utf-8"))
    start = np.array(track["start"])
    return tuple(Gate(np.array(gate["center"]) - start, gate["yaw"]) for gate in track["gates"]), track["start_yaw"]


def finished(pilot):
    """Whether the race ended in the opening of a gate: only passing the last one ends a race there."""
    position = pilot.estimator.now()[0]
    n = pilot._controller.next_gate
    for gate in pilot._route[max(n - 1, 0): n + 1]:
        north, east, down = position - gate.center
        along = north * np.cos(gate.yaw) + east * np.sin(gate.yaw)
        right = east * np.cos(gate.yaw) - north * np.sin(gate.yaw)
        if abs(along) < 0.8 and max(abs(right), abs(down)) < 0.5:
            return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=8.0, help="top speed in m/s, 2 to 8 (12 with --track-file or --learn)")
    parser.add_argument("--track-file", help="the track's JSON file: fly the racing line through its known gates")
    parser.add_argument("--learn", action="store_true",
                        help="find the gates in the first races, 8 m/s at most, then race through them at --speed")
    parser.add_argument("--races", type=int, help="stop after so many races")
    args = parser.parse_args(argv)
    if args.learn and args.track_file:
        parser.error("--learn cannot be used with --track-file")
    top = 12 if args.track_file or args.learn else 8
    if not 2 <= args.speed <= top:
        parser.error(f"--speed must be from 2 to {top}")
    gates, start_yaw = layout(args.track_file) if args.track_file else (None, 0.0)

    detector = Detector()
    detector.raw(np.zeros((HEIGHT, WIDTH, 3), np.uint8))  # the first run is slow
    print("Ready. Press Start on the page of gate-race.", flush=True)
    race = failed = 0
    while race != args.races:
        race += 1
        # Without the gates there are two ways to search for them; learning takes them in turn.
        line = bool(gates) or args.learn and race % 2 == 0
        pilot = VisionPilot(detector, speed=args.speed if gates else min(args.speed, 8.0), layout=gates,
                            start_yaw=start_yaw, background=True, line=line)
        client = _Listener(pilot)
        try:
            client.run(float("inf"), running=lambda: client.heard is None
                       or time.perf_counter() - client.heard < SILENCE)
        finally:
            client.close()
        print(f"race {race} over, {client.frames_received} images", flush=True)
        if not args.learn:
            continue
        failed = 0 if finished(pilot) else failed + 1
        if gates is None and not failed:
            gates = pilot.learned()
            print(f"learned {len(gates)} gates, now racing through them", flush=True)
        elif gates and failed == 2:
            gates = None
            print("failed twice, learning again", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
