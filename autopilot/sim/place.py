"""A 3D scan of a real place (Gaussian splatting) as our drone's camera sees it."""

import hashlib
import json
import os
import pathlib
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from autopilot.camera import _CAMERA, F, HEIGHT, WIDTH
from autopilot.course import Course, Gate

PLACES = pathlib.Path(__file__).resolve().parents[2] / "places"
# A course stays this many m north, south, east and west of zero.
REACH = 30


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
        self._name = name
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

    def course(self, seed):
        """Start and 7 gates through free air by the seed: legs 7 to 11 m, turns up to 45 degrees."""
        points = self.points
        tree = cKDTree(points[(np.abs(points[:, :2]).max(1) < 2 * REACH)
                              & (points[:, 2] < 2) & (points[:, 2] > -15)])

        def away(at):
            # The fifth nearest blob, so that a few floating ones do not count.
            return tree.query(at, k=5)[0][..., -1]

        def good_view(at, yaw):
            """The scan is seen round and below the horizon, and nothing stands close in front."""
            _, distance = self.draw(at, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
            band = distance[200:330]
            return np.isfinite(band).mean() > 0.9 and np.percentile(band[:, 240:400], 10) > 6

        rng = np.random.default_rng([seed, 11])
        for _ in range(400):
            path = [np.array([*rng.uniform(-REACH, REACH, 2), -rng.uniform(1.8, 3.5)])]
            yaw, yaws = rng.uniform(-np.pi, np.pi), []
            if away(path[0]) < 1.8:
                continue
            for i in range(7):
                for _ in range(25):
                    turn = rng.uniform(-np.pi / 4, np.pi / 4) if i else 0.0
                    length = rng.uniform(7, 11)
                    point = np.array([path[-1][0] + length * np.cos(yaw + turn),
                                      path[-1][1] + length * np.sin(yaw + turn),
                                      -rng.uniform(1.8, 3.5)])
                    if (np.abs(point[:2]).max() < REACH and away(point) > 1.9
                            and away(path[-1] + np.linspace(0, 1, 24)[:, None]
                                     * (point - path[-1])).min() > 1.2
                            and all(np.linalg.norm(point - q) > 5 for q in path)
                            and good_view(path[-1], yaw + turn)):
                        break
                else:
                    break
                yaw += turn
                path.append(point)
                yaws.append(float((yaw + np.pi) % (2 * np.pi) - np.pi))
            if len(path) == 8:
                return Course(path[0], yaws[0], tuple(map(Gate, path[1:], yaws)))
        raise RuntimeError(f"no course fits in the place {self._name!r} for seed {seed}")
