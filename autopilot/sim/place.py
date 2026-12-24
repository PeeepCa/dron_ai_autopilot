"""A 3D scan of a real place (Gaussian splatting) as our drone's camera sees it."""

import hashlib
import json
import os
import pathlib
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.camera import _CAMERA, F, HEIGHT, WIDTH

PLACES = pathlib.Path(__file__).resolve().parents[2] / "places"


def load_scan(path):
    """The scan in a PLY file, with `points` and `draw(rotation, position)` in scan axes and units."""
    try:
        import torch
        from gsplat import rasterization
    except ImportError as error:
        raise RuntimeError(f"drawing a scan needs `uv run --extra places`: {error}") from error
    if not torch.cuda.is_available():
        raise RuntimeError("drawing a scan needs an NVIDIA chip and `uv run --extra places`: no CUDA")
    with open(path, "rb") as file:
        names, count = [], 0
        while True:
            line = file.readline().decode().split()
            if line[:2] == ["element", "vertex"]:
                count = int(line[2])
            if line[0] == "property":
                names.append(line[2])
            if line[0] == "end_header":
                break
        data = np.fromfile(file, dtype=[(name, "<f4") for name in names], count=count)

    def columns(*keys):
        return torch.tensor(np.stack([data[key] for key in keys], 1), device="cuda")

    means = columns("x", "y", "z")
    quats = torch.nn.functional.normalize(columns("rot_0", "rot_1", "rot_2", "rot_3"))
    scales = columns("scale_0", "scale_1", "scale_2").exp()
    opacities = torch.sigmoid(columns("opacity"))[:, 0]
    rest = columns(*(f"f_rest_{i}" for i in range(45))).reshape(count, 3, 15).transpose(1, 2)
    colours = torch.cat((columns("f_dc_0", "f_dc_1", "f_dc_2")[:, None], rest), 1)
    intrinsics = torch.tensor([[F, 0, WIDTH / 2], [0, F, HEIGHT / 2], [0, 0, 1]], device="cuda")

    def draw(rotation, position):
        view = torch.eye(4, device="cuda")
        view[:3, :3] = torch.tensor(rotation, dtype=torch.float32)
        view[:3, 3] = torch.tensor(-rotation @ position, dtype=torch.float32)
        image, seen, _ = rasterization(means, quats, scales, opacities, colours, view[None],
                                       intrinsics[None], WIDTH, HEIGHT, sh_degree=3,
                                       render_mode="RGB+ED", near_plane=0.02, packed=True)
        bgr = (image[0, ..., [2, 1, 0]].clamp(0, 1) * 255).byte()
        return bgr.cpu().numpy(), image[0, ..., 3].cpu().numpy(), seen[0, ..., 0].cpu().numpy()

    return SimpleNamespace(points=means[opacities > 0.5].cpu().numpy(), draw=draw)


class Place:
    """A scanned place in NED metres, its zero on the ground under the middle of the scan."""

    def __init__(self, name):
        known = sorted(file.stem for file in PLACES.glob("*.json"))
        if name not in known:
            raise ValueError(f"unknown place {name!r}, known: {', '.join(known)}")
        info = json.loads((PLACES / f"{name}.json").read_text())
        folder = os.environ.get("PLACES_DIR")
        path = pathlib.Path(folder or "") / f"{name}.ply"
        problem = None
        if not folder:
            problem = f"PLACES_DIR is not set to the folder with {name}.ply"
        elif not path.is_file():
            problem = f"{path} is missing"
        elif hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            problem = f"{path} has another sha256 than {name}.json"
        if problem:
            raise RuntimeError(f"{problem}; the scan is at {info['url']}")
        up, middle = np.array(info["up"]), np.array(info["middle"])
        north = np.cross(up, (0.0, 0.0, 1.0))
        north /= np.linalg.norm(north)
        self._axes = np.array([north, np.cross(-up, north), -up])  # scan direction -> NED
        self._zero = middle - (middle - info["ground"]) @ up * up
        self._metres = info["metres_per_unit"]
        self._scan = load_scan(path)

    @property
    def points(self):
        return (self._scan.points - self._zero) @ self._axes.T * self._metres

    def draw(self, position, attitude):
        """BGR image and the distance in m along the camera axis, np.inf where the scan is unseen."""
        body = Rotation.from_quat(np.roll(attitude, -1)).as_matrix()
        image, depth, seen = self._scan.draw(_CAMERA @ body.T @ self._axes,
                                             self._zero + position @ self._axes / self._metres)
        return image, np.where(seen < 0.5, np.inf, depth * self._metres)
