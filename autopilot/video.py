"""One race filmed from the drone: `python -m autopilot.video --seed N --out FILE.mp4`."""

import argparse
import sys

import cv2
import numpy as np

from autopilot import camera, race
from autopilot.course import random_course

FPS = 30
STEPS_PER_FRAME = 4  # of the 120 Hz physics


def _overlay(image, lines):
    """White text with a black outline, at the top left."""
    for row, text in enumerate(lines):
        origin = (10, 28 + 28 * row)
        for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness,
                        cv2.LINE_AA)


def record(seed, path):
    """Fly one race into an MP4; returns its race.Result and the frame count."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                             (camera.WIDTH, camera.HEIGHT))
    if not writer.isOpened():
        sys.exit(f"cannot open video writer for {path}")
    gates = random_course(seed).gates
    steps = frames = 0

    def film(obs, tracker):
        nonlocal steps, frames
        if steps % STEPS_PER_FRAME == 0:
            image = camera.draw(gates, obs.exact.position, obs.attitude)
            _overlay(image, (
                f"time {obs.time:.2f} s",
                f"speed {np.linalg.norm(obs.exact.velocity):.1f} m/s",
                f"gate {min(tracker.next_gate + 1, len(gates))}/{len(gates)}",
            ))
            writer.write(image)
            frames += 1
        steps += 1

    result = race.fly(seed, on_step=film)
    writer.release()
    return result, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="MP4 file to write")
    args = parser.parse_args(argv)

    result, frames = record(args.seed, args.out)
    print(f"seed {result.seed}: {result.reason}, {result.gates} gates in {result.time:.2f} s, "
          f"{frames} frames in {args.out}")
    sys.exit(result.reason != "finished")


if __name__ == "__main__":
    main()
