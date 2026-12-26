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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=8.0, help="top speed in m/s, 2 to 8 (12 with --track-file)")
    parser.add_argument("--track-file", help="the track's JSON file: fly the racing line through its known gates")
    parser.add_argument("--races", type=int, help="stop after so many races")
    args = parser.parse_args(argv)
    top = 12 if args.track_file else 8
    if not 2 <= args.speed <= top:
        parser.error(f"--speed must be from 2 to {top}")
    gates, start_yaw = layout(args.track_file) if args.track_file else (None, 0.0)

    detector = Detector()
    detector.raw(np.zeros((HEIGHT, WIDTH, 3), np.uint8))  # the first run is slow
    print("Ready. Press Start on the page of gate-race.", flush=True)
    race = 0
    while race != args.races:
        race += 1
        client = _Listener(VisionPilot(detector, speed=args.speed, layout=gates, start_yaw=start_yaw,
                                       background=True, line=bool(gates)))
        try:
            client.run(float("inf"), running=lambda: client.heard is None
                       or time.perf_counter() - client.heard < SILENCE)
        finally:
            client.close()
        print(f"race {race} over, {client.frames_received} images", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
