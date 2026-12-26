"""One race filmed from the drone: `python -m autopilot.video --seed N --out FILE.mp4 [--detect | --vision [--line] [--speed V] [--place NAME | --track NAME [--no-layout] --look red]]`."""

import argparse
import sys
from collections import deque

import cv2
import numpy as np

from autopilot import camera, race, tracks
from autopilot.course import random_course
from autopilot.sim.place import Place
from autopilot.vision.detector import Detector
from autopilot.vision.pose import locate

FPS = 30
STEPS_PER_FRAME = 4  # of the 120 Hz physics
# One per detection of a frame: green, magenta, cyan, white, yellow, light blue.
COLORS = ((0, 255, 0), (255, 0, 255), (255, 255, 0), (255, 255, 255), (0, 255, 255), (255, 160, 90))
TEXT_RIGHT, TEXT_BOTTOM = 200, 96  # the area of the text at the top left
VISION_TEXT_AREA = (260, 124)  # its (right, bottom) with the position error
PARTIAL_COLOR = (0, 140, 255)  # orange


def _overlay(image, lines):
    """White text with a black outline, at the top left."""
    for row, text in enumerate(lines):
        origin = (10, 28 + 28 * row)
        for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness,
                        cv2.LINE_AA)


def _mark(image, detections, attitude, text_area=(TEXT_RIGHT, TEXT_BOTTOM)):
    """Outline and corners of each found gate, with its distance and score beside it."""
    labels = []  # (x, y, width) of those already written
    for i, found in enumerate(detections):
        color = COLORS[i % len(COLORS)]
        corners = np.round(found.corners).astype(np.int32)
        cv2.polylines(image, [corners], True, color, 1, cv2.LINE_AA)
        for corner in corners:
            cv2.circle(image, corner.tolist(), 3, color, 1, cv2.LINE_AA)
        pose = locate(found.corners, attitude)
        text = f"{found.score:.2f}"
        if pose is not None:
            text = f"{np.linalg.norm(pose[0]):.1f} m {text}"
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        (left, top), (right, _) = corners.min(axis=0).tolist(), corners.max(axis=0).tolist()
        # Right of the gate, or left of it at the image's edge.
        x = right + 8 if right + 8 + width <= camera.WIDTH else left - 8 - width
        x = min(max(x, 2), camera.WIDTH - width - 2)
        y = min(max(top + height, height + 2), camera.HEIGHT - 6)
        if x < text_area[0] and y - height < text_area[1]:
            y = text_area[1] + height
        # Below any label it would cover.
        for other_x, other_y, other_width in sorted(labels, key=lambda label: label[1]):
            if x < other_x + other_width and other_x < x + width and abs(y - other_y) < height + 4:
                y = other_y + height + 4
        labels.append((x, y, width))
        for ink, thickness in (((0, 0, 0), 3), (color, 1)):
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, thickness,
                        cv2.LINE_AA)


def _mark_partials(image, partials):
    """The corners of each gate partly in view, joined by an open line."""
    for names, points, _ in partials:
        # Along the square, starting after the missing corner.
        order = np.argsort((names - (6 - names.sum())) % 4)
        corners = np.round(points[order]).astype(np.int32)
        cv2.polylines(image, [corners], False, PARTIAL_COLOR, 2, cv2.LINE_AA)
        for corner in corners:
            cv2.circle(image, corner.tolist(), 5, PARTIAL_COLOR, 2, cv2.LINE_AA)


def _writer(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                             (camera.WIDTH, camera.HEIGHT))
    if not writer.isOpened():
        sys.exit(f"cannot open video writer for {path}")
    return writer


def record(seed, path, detector=None):
    """Fly one race into an MP4; returns its race.Result and the frame count."""
    writer = _writer(path)
    gates = random_course(seed).gates
    steps = frames = 0

    def film(obs, tracker):
        nonlocal steps, frames
        if steps % STEPS_PER_FRAME == 0:
            image = camera.draw(gates, obs.exact.position, obs.attitude)
            if detector:
                _mark(image, detector(image), obs.attitude)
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


def record_vision(seed, path, detector=None, speed=None, place=None, track=None,
                  look=None, line=False, known=None):
    """Fly one race by vision into an MP4; returns its race.VisionResult and the frame count."""
    writer = _writer(path)
    if track:
        course = tracks.track(track, seed)[1]
    else:
        course = place.course(seed) if place else random_course(seed)
    drawn = deque()  # (image, attitude), from the one last looked at on
    frames = 0

    def film(obs, tracker, pilot, image):
        nonlocal frames
        if image is None:
            return
        drawn.append((image, obs.attitude))
        if pilot.looked is None:
            shown = image.copy()
        else:
            while drawn[0][0] is not pilot.looked:
                drawn.popleft()
            shown = pilot.looked.copy()
            _mark_partials(shown, pilot.partials)
            _mark(shown, pilot.found, drawn[0][1], VISION_TEXT_AREA)
        error = np.linalg.norm(pilot.estimator.now()[0] + course.start - obs.exact.position)
        _overlay(shown, (
            f"time {obs.time:.2f} s",
            f"speed {np.linalg.norm(obs.exact.velocity):.1f} m/s",
            f"gate {min(tracker.next_gate + 1, len(course.gates))}/{len(course.gates)}",
            f"position error {error:.2f} m",
        ))
        writer.write(shown)
        frames += 1

    result = race.fly_by_vision(seed, detector=detector or Detector(), on_step=film, speed=speed,
                                place=place, track=track, look=look, line=line,
                                known=known)
    writer.release()
    return result, frames


def main(argv=None, detector=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="MP4 file to write")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detect", action="store_true", help="draw the gates the detector finds")
    mode.add_argument("--vision", action="store_true", help="film a flight by vision")
    parser.add_argument("--line", action="store_true", help="fly the racing line")
    parser.add_argument("--speed", type=float,
                        help="top speed in m/s, 2 to 8 (12 with --line), with 10 ms exposure")
    parser.add_argument("--place", metavar="NAME", help="race in the 3D scan of a real place")
    parser.add_argument("--track", choices=tracks.NAMES, help="race on a competition track")
    parser.add_argument("--look", choices=("red",), help="red gates before a dark world")
    parser.add_argument("--no-layout", action="store_true",
                        help="do not give the pilot the layout of the --track")
    args = parser.parse_args(argv)
    if args.line and not args.vision:
        parser.error("--line needs --vision")
    top = 12 if args.line else 8
    if args.speed is not None and not (args.vision and 2 <= args.speed <= top):
        parser.error(f"--speed needs --vision and must be from 2 to {top}")
    for option, value in (("--track", args.track), ("--look", args.look)):
        if value and not args.vision:
            parser.error(f"{option} needs --vision")
        if value and args.place is not None:
            parser.error(f"{option} cannot be used with --place")
    if args.no_layout and not args.track:
        parser.error("--no-layout needs --track")
    place = None
    if args.place is not None:
        if not args.vision:
            parser.error("--place needs --vision")
        try:
            place = Place(args.place)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))

    hits = []
    detect = None
    if args.detect:
        detector = detector or Detector()

        def detect(image):
            found = detector(image)
            hits.append(bool(found))
            return found

    if args.vision:
        result, frames = record_vision(args.seed, args.out, detector, args.speed, place,
                                       args.track, args.look, line=args.line,
                                       known=() if args.no_layout else None)
    else:
        result, frames = record(args.seed, args.out, detect)
    print(f"seed {result.seed}: {result.reason}, {result.gates} gates in {result.time:.2f} s, "
          f"{frames} frames in {args.out}")
    if args.detect:
        print(f"gate found in {sum(hits)} of {frames} frames")
    sys.exit(result.reason != "finished")


if __name__ == "__main__":
    main()
