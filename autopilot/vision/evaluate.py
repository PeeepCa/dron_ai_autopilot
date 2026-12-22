"""The spec's figures of the detector and pose on test scenes; exit 0 only if all hold."""

import argparse
import sys
import time

import cv2
import numpy as np

from autopilot.vision import scenes
from autopilot.vision.detector import MODEL, Detector
from autopilot.vision.pose import locate

SMALL = 12  # px: smaller gates count neither for corner error nor as false
NEAR_RANGE = (3, 10)  # m: the gates of the found share, distance and yaw figures


def match(found, gates, complete):
    """Detections against gate corners (M, 4, 2) by the rules of D34.

    complete (M,) marks the gates whose four corners are all visible. Returns
    {gate: (detection, corner errors (4,))} and the number of false detections.
    """
    sizes = [np.sqrt(cv2.contourArea(np.float32(gate))) for gate in gates]
    pairs = []
    for g in np.flatnonzero(complete):
        for d, detection in enumerate(found):
            errors = np.linalg.norm(detection.corners - gates[g], axis=1)
            if errors.mean() < max(5, 0.15 * sizes[g]):
                pairs.append((errors.mean(), int(g), d, errors))
    matches, used, repeats = {}, set(), set()
    for _, g, d, errors in sorted(pairs, key=lambda pair: pair[0]):
        if g not in matches and d not in used:
            matches[g] = d, errors
            used.add(d)
        if sizes[g] >= SMALL:
            repeats.add(d)

    false = 0
    for d, detection in enumerate(found):
        excused = d not in repeats and any(
            (not whole or size < SMALL)
            and np.linalg.norm(detection.corners.mean(axis=0) - gate.mean(axis=0))
            < max(8, 0.3 * size)
            for gate, whole, size in zip(gates, complete, sizes))
        false += d not in used and not excused
    return matches, false


def main(argv=None, detector=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, required=True)
    parser.add_argument("--model", default=MODEL, help="ONNX file")
    parser.add_argument("--start", type=int, default=0, help="first test seed")
    args = parser.parse_args(argv)
    detector = detector or Detector(args.model)

    corner, distance, direction, times = [], [], [], []
    near = false = 0
    for seed in range(args.start, args.start + args.images):
        scene = scenes.scene(seed, test=True)
        began = time.perf_counter()
        found = detector(scene.image)
        poses = [locate(d.corners, scene.attitude) for d in found]
        times.append(time.perf_counter() - began)

        gates = [label.corners for label in scene.labels]
        complete = [label.visible.all() for label in scene.labels]
        matches, wrong = match(found, gates, complete)
        false += wrong
        for g, label in enumerate(scene.labels):
            true = np.linalg.norm(label.offset)
            counted = complete[g] and NEAR_RANGE[0] <= true <= NEAR_RANGE[1]
            near += counted
            if g not in matches:
                continue
            d, errors = matches[g]
            if cv2.contourArea(np.float32(label.corners)) >= SMALL**2:
                corner.extend(errors)
            if not counted:
                continue
            if poses[d] is None:
                distance.append(np.inf)
                direction.append(np.inf)
            else:
                center, yaw = poses[d]
                distance.append(abs(np.linalg.norm(center) - true) / true)
                direction.append(abs((yaw - label.yaw + np.pi) % (2 * np.pi) - np.pi))

    median, high = np.percentile(corner, (50, 90)) if corner else (np.inf, np.inf)
    share = len(distance) / near if near else 0.0
    # name, value, limit, whether the limit is a minimum
    figures = (
        ("median corner error, px", median, 2, False),
        ("90th percentile corner error, px", high, 4, False),
        (f"gates found at {NEAR_RANGE[0]} to {NEAR_RANGE[1]} m, %", 100 * share, 95, True),
        ("median distance error, %", 100 * np.median(distance or [np.inf]), 3, False),
        ("median yaw error, degrees", np.degrees(np.median(direction or [np.inf])), 5, False),
        ("false gates per 100 images", 100 * false / args.images, 2, False),
    )
    passed = True
    for name, value, limit, minimum in figures:
        holds = value >= limit if minimum else value <= limit
        passed &= bool(holds)
        print(f"{name:34}{value:8.2f}  {'>=' if minimum else '<='} {limit:<3}"
              f"{'ok' if holds else 'FAIL'}")
    print(f"{'median time per image':34}{1000 * np.median(times):8.1f} ms")
    print(f"{near} near gates in {args.images} images")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
