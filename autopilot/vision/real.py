"""Flights of the TII drone racing dataset as images and gate labels of our camera."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from autopilot.camera import HEIGHT, WIDTH, F
from autopilot.course import OPENING, OUTER

TEST_FLIGHTS = ("06a", "12a", "18a")
EVERY = 5  # frames
MAX_ROLL = 0.6  # rad
_OURS = np.array([(F, 0, WIDTH / 2), (0, F, HEIGHT / 2), (0, 0, 1)])
_SQUARE = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])  # TL, TR, BR, BL
# Edges from left to right, then from top to bottom.
_EDGES = ((0, 1, 1), (3, 2, 1), (0, 3, -1j), (1, 2, -1j))


class load:
    """(image, corners (N, 4, 2), visible (N, 4), centres (N, 2)) of each converted frame.

    A corner that the dataset does not mark is only a rough place from the gate's box,
    and the centre of a gate without two opposite marked corners is NaN.
    """

    def __init__(self, folder, test=False):
        self.paths = sorted(Path(folder, "test" if test else "train").glob("*.jpg"))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path.with_suffix(".npz")) as labels:
            return cv2.imread(str(path)), labels["corners"], labels["visible"], labels["centres"]


def _gate(row, size, K, distortion):
    """Corners, marked corners and centre of one label line, in our camera."""
    values = np.array(row.split(), float)
    marks = values[5:].reshape(4, 3)
    known = marks[:, 2] > 0
    # An unmarked corner is written as 0 0 and must not be used as a place.
    box = values[1:3] + _SQUARE * values[3:5] / 2 * OPENING / OUTER
    raw = np.where(known[:, None], marks[:, :2], box) * size
    # Two corners marked at one place cannot both be right.
    known &= ((raw[:, None] == raw).all(axis=2) & known).sum(axis=1) <= 1
    stop = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)
    corners = cv2.undistortPointsIter(raw[:, None], K, distortion, None, _OURS, stop)[:, 0]
    # Far out the lens model has no inverse, and the place found does not project back.
    rays = cv2.convertPointsToHomogeneous(corners)[:, 0] @ np.linalg.inv(_OURS).T
    back = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, distortion)[0][:, 0]
    known &= np.linalg.norm(back - raw, axis=1) <= 1
    centre = np.full(2, np.nan)
    if known.all():
        # Where the diagonals cross.
        first, second = corners[2] - corners[0], corners[3] - corners[1]
        along = np.linalg.solve(np.column_stack((first, -second)), corners[1] - corners[0])[0]
        centre = corners[0] + along * first
    else:
        for a, b in ((0, 2), (1, 3)):
            if known[a] and known[b]:
                centre = (corners[a] + corners[b]) / 2
    return corners, known, centre


def _roll(corners, known):
    """Angle of a gate in the image from its marked edges, 0 if there is none."""
    total = 0j
    for a, b, turn in _EDGES:
        if known[a] and known[b]:
            edge = complex(*(corners[b] - corners[a]))
            total += turn * edge / abs(edge)
    return np.angle(total)


def convert(source, out):
    """Writes every EVERY-th frame of the flights in source/autonomous into out."""
    cameras = {}
    for name in ("a-trackRATM", "ap-ellipse-lemniscate"):
        text = Path(source, "camera_calibration", f"calib_{name}.json").read_text()
        K, distortion = (np.array(json.loads(text)[key], float) for key in ("mtx", "dist"))
        cameras[name] = K, distortion
    for flight in sorted(Path(source, "autonomous").glob("flight-*")):
        K, distortion = cameras["a-trackRATM" if "trackRATM" in flight.name else "ap-ellipse-lemniscate"]
        maps = cv2.initUndistortRectifyMap(K, distortion, None, _OURS, (WIDTH, HEIGHT), cv2.CV_16SC2)
        split = Path(out, "test" if flight.name.split("-")[1] in TEST_FLIGHTS else "train")
        split.mkdir(parents=True, exist_ok=True)
        labels = {path.stem: path for path in flight.rglob("*.txt")}
        for path in sorted(flight.rglob("*.jpg"), key=lambda p: p.name)[::EVERY]:
            if path.stem not in labels:
                continue
            image = cv2.imread(str(path))
            size = image.shape[1::-1]
            rows = labels[path.stem].read_text().splitlines()
            gates = [_gate(row, size, K, distortion) for row in rows]
            if any(abs(_roll(corners, known)) > MAX_ROLL for corners, known, _ in gates):
                continue
            corners = np.reshape([g[0] for g in gates], (-1, 4, 2))
            known = np.reshape([g[1] for g in gates], (-1, 4)).astype(bool)
            visible = known & ((corners >= 0) & (corners < (WIDTH, HEIGHT))).all(axis=2)
            target = split / f"{flight.name}_{path.name}"
            cv2.imwrite(str(target), cv2.remap(image, *maps, cv2.INTER_LINEAR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            np.savez(target.with_suffix(".npz"), corners=corners, visible=visible,
                     centres=np.reshape([g[2] for g in gates], (-1, 2)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="extracted dataset")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    convert(args.source, args.out)


if __name__ == "__main__":
    main()
