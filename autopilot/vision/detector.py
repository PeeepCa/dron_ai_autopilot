"""Gate detector: training maps, their decoding, and the network run by OpenCV."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from autopilot import camera

STRIDE = 4
SIZE = (384, 640)  # network input: the image padded at the bottom
GRID = (SIZE[0] // STRIDE, SIZE[1] // STRIDE)
VECTOR = 64.0  # pixels per unit of the corner-to-centre vectors
THRESHOLD = 0.3
MODEL = Path(__file__).resolve().parents[2] / "models" / "gates.onnx"


@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) pixels: TL, TR, BR, BL
    score: float  # 0 to 1


def encode(corners, visible, centres):
    """Maps (20, 96, 160) and mask (4, 96, 160) from (N, 4, 2), (N, 4) and (N, 2) labels."""
    maps = np.zeros((20, *GRID), np.float32)
    nearest = np.full((4, *GRID), np.inf)
    rows, columns = np.indices(GRID)
    for gate, seen, centre in zip(corners, visible, centres):
        sigma = np.clip(np.sqrt(cv2.contourArea(np.float32(gate))) / 40, 0.8, 2.0)
        for k in np.flatnonzero(seen):
            u, v = gate[k] / STRIDE
            x, y = int(u), int(v)
            squared = (columns - x) ** 2 + (rows - y) ** 2
            maps[k] = np.maximum(maps[k], np.exp(-squared / (2 * sigma**2)))
            distance = np.hypot(columns + 0.5 - u, rows + 0.5 - v)
            own = (abs(columns - x) <= 1) & (abs(rows - y) <= 1) & (distance < nearest[k])
            nearest[k][own] = distance[own]
            maps[4 + 2 * k][own] = u - columns[own] - 0.5
            maps[5 + 2 * k][own] = v - rows[own] - 0.5
            maps[12 + 2 * k][own] = (centre[0] - gate[k][0]) / VECTOR
            maps[13 + 2 * k][own] = (centre[1] - gate[k][1]) / VECTOR
    return maps, np.isfinite(nearest).astype(np.float32)


def decode(raw):
    """Detections from the network's 20 channels (heatmaps as logits), best first."""
    heat = 1 / (1 + np.exp(-raw[:4]))
    peaks = []
    for k in range(4):
        top = cv2.dilate(heat[k], np.ones((3, 3), np.uint8))
        for y, x in zip(*np.nonzero((heat[k] == top) & (heat[k] > THRESHOLD))):
            point = (np.array([x, y]) + 0.5 + raw[4 + 2 * k : 6 + 2 * k, y, x]) * STRIDE
            vector = raw[12 + 2 * k : 14 + 2 * k, y, x] * VECTOR
            peaks.append((float(heat[k, y, x]), k, point, point + vector, np.linalg.norm(vector)))

    # Each corner joins the gate whose predicted centre and size fit it best.
    gates = []
    for score, k, point, centre, size in sorted(peaks, key=lambda p: -p[0]):
        best, best_cost = None, np.inf
        for gate in gates:
            if k in gate["corners"]:
                continue
            apart = np.linalg.norm(gate["centre"] - centre)
            larger = max(size, gate["size"])
            alike = min(size, gate["size"]) > 0.4 * larger
            cost = apart + abs(size - gate["size"])
            if apart < max(6, 0.35 * larger) and alike and cost < best_cost:
                best, best_cost = gate, cost
        if best is None:
            gates.append({"corners": {k: (point, score)}, "centre": centre, "size": size})
        else:
            n = len(best["corners"])
            best["centre"] = (best["centre"] * n + centre) / (n + 1)
            best["size"] = (best["size"] * n + size) / (n + 1)
            best["corners"][k] = (point, score)

    found = []
    for gate in gates:
        if len(gate["corners"]) < 4:
            continue
        corners = np.array([gate["corners"][k][0] for k in range(4)])
        edges = np.roll(corners, -1, axis=0) - corners
        turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
        if (turns > 0).all():  # convex and clockwise on the screen
            score = float(np.mean([gate["corners"][k][1] for k in range(4)]))
            found.append(Detection(corners, score))
    return sorted(found, key=lambda d: -d.score)


class Detector:
    """Runs the ONNX network on one 640x360 BGR frame."""

    def __init__(self, path=MODEL):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, image):
        padded = cv2.copyMakeBorder(image, 0, SIZE[0] - camera.HEIGHT, 0, 0, cv2.BORDER_CONSTANT)
        self.net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255))
        return decode(self.net.forward()[0])
