"""Gate detector: training maps, their decoding, and the network run by OpenCV or on CUDA."""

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
PEAKS = 16  # most corners of one kind taken from a frame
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
    peaks, kinds = [], []
    for k in range(4):
        top = cv2.dilate(heat[k], np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero((heat[k] == top) & (heat[k] > THRESHOLD))
        for i in np.argsort(-heat[k, ys, xs], kind="stable")[:PEAKS]:
            y, x = ys[i], xs[i]
            point = (np.array([x, y]) + 0.5 + raw[4 + 2 * k : 6 + 2 * k, y, x]) * STRIDE
            vector = raw[12 + 2 * k : 14 + 2 * k, y, x] * VECTOR
            peaks.append((heat[k, y, x], point, point + vector, np.linalg.norm(vector)))
            kinds.append(k)
    if len(set(kinds)) < 4:
        return []
    scores, points, centres, sizes = (np.array(column) for column in zip(*peaks))

    # Every set of one corner of each kind is a candidate gate.
    kinds = np.array(kinds)
    each = (np.flatnonzero(kinds == k) for k in range(4))
    quads = np.stack(np.meshgrid(*each, indexing="ij"), axis=-1).reshape(-1, 4)
    apart = np.linalg.norm(centres[quads] - centres[quads].mean(axis=1, keepdims=True), axis=2)
    size = sizes[quads].mean(axis=1)
    alike = (np.minimum(sizes[quads], size[:, None]) > 0.4 * np.maximum(sizes[quads], size[:, None])).all(axis=1)
    edges = np.roll(points[quads], -1, axis=1) - points[quads]
    after = np.roll(edges, -1, axis=1)
    turns = edges[..., 0] * after[..., 1] - edges[..., 1] * after[..., 0]
    convex = (turns > 0).all(axis=1)  # and clockwise on the screen
    keep = alike & convex & (apart.max(axis=1) < np.maximum(6, 0.35 * size))
    spread = apart[keep] + np.abs(sizes[quads[keep]] - size[keep, None])
    off = np.linalg.norm(centres[quads[keep]].mean(axis=1) - points[quads[keep]].mean(axis=1), axis=1)
    order = np.argsort((spread.mean(axis=1) + off) / size[keep], kind="stable")

    # The most consistent candidates are taken first; each corner is used once.
    found, used = [], set()
    for quad in quads[keep][order].tolist():
        if used.isdisjoint(quad):
            used.update(quad)
            found.append(Detection(points[quad], float(scores[quad].mean())))
    return sorted(found, key=lambda d: -d.score)


class Detector:
    """Runs the ONNX network on one 640x360 BGR frame."""

    def __init__(self, path=MODEL, gpu=False):
        self.gpu = gpu
        if not gpu:
            self.net = cv2.dnn.readNetFromONNX(str(path))
            return
        missing = "no CUDA for the detector; install the GPU extra with `--extra gpu`"
        try:
            import onnxruntime
        except ImportError as error:
            raise RuntimeError(missing) from error
        onnxruntime.preload_dlls()
        self.session = onnxruntime.InferenceSession(str(path), providers=["CUDAExecutionProvider"])
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(missing)

    def raw(self, image):
        """The network's output (20, 96, 160) for one frame."""
        padded = cv2.copyMakeBorder(image, 0, SIZE[0] - camera.HEIGHT, 0, 0, cv2.BORDER_CONSTANT)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255)
        if self.gpu:
            return self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0]
        self.net.setInput(blob)
        return self.net.forward()[0]

    def __call__(self, image):
        return decode(self.raw(image))
