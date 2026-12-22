"""Connection check against the stand-in: `python -m autopilot.dcl.check --seconds 60`."""

import argparse
import json
import subprocess
import sys

from autopilot.controller import Controller
from autopilot.course import random_course
from autopilot.dcl.client import Client

FRAME_RATE = 30  # Hz
SEED = 0


def verdict(received, stats, seconds):
    """Return one message per failed requirement."""
    failures = []
    lost = stats["frames_sent"] - received
    if lost:
        failures.append(f"{lost} lost frames")
    if received < 0.9 * FRAME_RATE * seconds:
        failures.append(f"only {received} of {FRAME_RATE * seconds:g} expected frames")
    if not 50 <= stats["command_rate_hz"] <= 99:
        failures.append(f"command rate {stats['command_rate_hz']:.1f} Hz is not 50 to 99 Hz")
    if stats["heartbeat_rate_hz"] < 2:
        failures.append(f"heartbeat rate {stats['heartbeat_rate_hz']:.1f} Hz is below 2 Hz")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, required=True)
    seconds = parser.parse_args().seconds

    client = Client(Controller(random_course(SEED)))  # bound before the child sends
    child = subprocess.Popen(
        [sys.executable, "-m", "autopilot.dcl.standin",
         "--seconds", str(seconds), "--seed", str(SEED)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        client.run(seconds, running=lambda: child.poll() is None)
        # Take the last frames, without commanding, until the child is gone and nothing is left.
        while True:
            exited = child.poll() is not None
            if not client.receive(0.1) and exited:
                break
        out = child.stdout.read()
    finally:
        child.kill()
        child.wait()
    if child.returncode:
        sys.exit(f"stand-in exited with code {child.returncode}")

    stats = json.loads(out.strip().splitlines()[-1])
    received = client.frames_received
    print(f"frames received {received}, lost {stats['frames_sent'] - received}")
    print(f"command rate {stats['command_rate_hz']:.1f} Hz")
    print(f"heartbeat rate {stats['heartbeat_rate_hz']:.1f} Hz")
    failures = verdict(received, stats, seconds)
    for failure in failures:
        print(f"FAIL: {failure}")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
