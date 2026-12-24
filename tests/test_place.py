import hashlib
import json
import pathlib
import re
import sys
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.camera import F, HEIGHT, TILT, WIDTH, project
from autopilot.sim import place as place_module
from autopilot.sim.place import Place

PLACE_FILES = pathlib.Path(__file__).resolve().parents[1] / "places"
KEYS = {"url", "sha256", "licence", "metres_per_unit", "middle", "ground", "up"}
URL = "https://example.org/yard.ply"

# A made-up scan with a slanted upward direction.
UP = np.array([0.2, -1.0, 0.3]) / np.linalg.norm([0.2, -1.0, 0.3])
GROUND = np.array([0.5, 1.5, -0.7])
MIDDLE = np.array([2.0, -1.0, 3.0])
METRES = 2.5  # per scan unit
NORTH = np.cross(UP, [0.0, 0.0, 1.0]) / np.linalg.norm(np.cross(UP, [0.0, 0.0, 1.0]))
EAST = np.cross(-UP, NORTH)
AXES = np.array([NORTH, EAST, -UP])
ZERO = MIDDLE - ((MIDDLE - GROUND) @ UP) * UP


def scan_point(ned):
    return ZERO + np.asarray(ned) @ AXES / METRES


def attitude(yaw, pitch=0.0, roll=0.0):
    return np.roll(Rotation.from_euler("ZYX", (yaw, pitch, roll)).as_quat(), 1)


class Scan:
    """Stands in for a loaded scan and remembers how it was drawn."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.ned = rng.uniform(-20, 20, (50, 3))
        self.points = scan_point(self.ned)
        self.image = rng.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        self.depth = rng.uniform(1, 30, (HEIGHT, WIDTH))
        self.seen = np.ones((HEIGHT, WIDTH))
        self.rotation = self.position = None

    def draw(self, rotation, position):
        self.rotation, self.position = np.array(rotation, float), np.array(position, float)
        return self.image.copy(), self.depth.copy(), self.seen.copy()


def write_place(folder, name, data):
    (folder / f"{name}.json").write_text(json.dumps({
        "url": URL, "sha256": hashlib.sha256(data).hexdigest(), "licence": "CC0",
        "metres_per_unit": METRES, "middle": MIDDLE.tolist(), "ground": GROUND.tolist(),
        "up": UP.tolist()}))


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Place files for 'yard' and 'hall', and the folder with the scan of 'yard'."""
    places, scans = tmp_path / "places", tmp_path / "scans"
    places.mkdir()
    scans.mkdir()
    data = b"a small scan"
    for name in ("yard", "hall"):
        write_place(places, name, data)
    (scans / "yard.ply").write_bytes(data)
    monkeypatch.setattr(place_module, "PLACES", places)
    monkeypatch.setenv("PLACES_DIR", str(scans))
    return places, scans


@pytest.fixture
def scan(folders, monkeypatch):
    scan = Scan()

    def load(path):
        assert pathlib.Path(path) == folders[1] / "yard.ply"
        return scan

    monkeypatch.setattr(place_module, "load_scan", load)
    return scan


VIEWS = (((0, 0, 0), attitude(0.0)),
         ((12, -7, -2), attitude(0.7)),
         ((-5, 9, -3), attitude(-2.4, -0.3, 0.5)))


@pytest.mark.parametrize("position, att", VIEWS)
def test_the_camera_stands_at_the_position_in_scan_units(scan, position, att):
    Place("yard").draw(np.array(position, float), att)
    assert np.allclose(scan.position, scan_point(position))


@pytest.mark.parametrize("position, att", VIEWS)
def test_points_of_the_scan_appear_where_our_camera_sees_them(scan, position, att):
    position = np.array(position, float)
    Place("yard").draw(position, att)
    body = np.array([[10, 0, 0], [8, 3, 1], [15, -4, -2], [6, 1, 3]], float)
    points = position + Rotation.from_quat(np.roll(att, -1)).apply(body)
    seen = (scan_point(points) - scan.position) @ scan.rotation.T * METRES
    pixels, depths = project(points, position, att)
    assert np.allclose(seen[:, 2], depths)
    assert np.allclose(F * seen[:, :2] / seen[:, 2:] + (WIDTH / 2, HEIGHT / 2), pixels)


def test_a_level_drone_heading_north_looks_tilted_up_along_the_slanted_scan(scan):
    Place("yard").draw(np.zeros(3), attitude(0.0))
    right, down, forward = scan.rotation
    assert np.allclose(right, EAST)
    assert np.allclose(forward, np.cos(TILT) * NORTH + np.sin(TILT) * UP)
    assert np.allclose(down, np.sin(TILT) * NORTH - np.cos(TILT) * UP)


def test_points_are_in_ned_metres(scan):
    assert np.allclose(Place("yard").points, scan.ned)


def test_the_image_is_the_scans_and_the_distance_is_in_metres(scan):
    image, distance = Place("yard").draw(np.zeros(3), attitude(0.0))
    assert np.array_equal(image, scan.image) and image.dtype == np.uint8
    assert distance.shape == (HEIGHT, WIDTH)
    assert np.allclose(distance, scan.depth * METRES)


def test_the_distance_is_infinite_where_the_scan_is_unseen(scan):
    scan.seen[:100] = 0.0
    scan.seen[100:200] = 0.49
    scan.seen[200:] = 0.5
    _, distance = Place("yard").draw(np.zeros(3), attitude(0.0))
    assert np.all(distance[:200] == np.inf)
    assert np.allclose(distance[200:], scan.depth[200:] * METRES)


def test_an_unknown_place_lists_the_known_ones(scan):
    with pytest.raises(ValueError) as error:
        Place("moon")
    assert "yard" in str(error.value) and "hall" in str(error.value)


def test_without_places_dir_the_error_says_so_and_names_the_url(scan, monkeypatch):
    monkeypatch.delenv("PLACES_DIR")
    with pytest.raises(RuntimeError) as error:
        Place("yard")
    assert "PLACES_DIR" in str(error.value) and URL in str(error.value)


def test_a_missing_scan_names_the_file_and_the_url(scan, folders):
    (folders[1] / "yard.ply").unlink()
    with pytest.raises(RuntimeError) as error:
        Place("yard")
    assert "yard.ply" in str(error.value) and URL in str(error.value)


def test_a_scan_with_another_checksum_is_refused(scan, folders):
    (folders[1] / "yard.ply").write_bytes(b"another scan")
    with pytest.raises(RuntimeError) as error:
        Place("yard")
    assert re.search("sha256|checksum", str(error.value), re.IGNORECASE)
    assert URL in str(error.value)


@pytest.fixture
def ply(tmp_path):
    """A scan of one splat."""
    names = ["x", "y", "z", "opacity", *(f"rot_{i}" for i in range(4)),
             *(f"scale_{i}" for i in range(3)), *(f"f_dc_{i}" for i in range(3)),
             *(f"f_rest_{i}" for i in range(45))]
    header = ["ply", "format binary_little_endian 1.0", "element vertex 1",
              *(f"property float {name}" for name in names), "end_header", ""]
    path = tmp_path / "one.ply"
    path.write_bytes("\n".join(header).encode() + np.ones(len(names), "<f4").tobytes())
    return path


@pytest.mark.parametrize("missing", ("torch", "gsplat"))
def test_a_missing_package_names_the_extra(ply, monkeypatch, missing):
    for name in ("torch", "gsplat"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(RuntimeError, match="--extra places"):
        place_module.load_scan(ply)


def test_without_a_cuda_chip_the_error_names_the_extra(ply, monkeypatch):
    torch, gsplat = types.ModuleType("torch"), types.ModuleType("gsplat")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    gsplat.rasterization = None
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "gsplat", gsplat)
    with pytest.raises(RuntimeError, match="--extra places"):
        place_module.load_scan(ply)


@pytest.mark.parametrize("name", ("train", "truck", "playroom"))
def test_the_place_files_are_complete(name):
    assert place_module.PLACES.resolve() == PLACE_FILES
    info = json.loads((PLACE_FILES / f"{name}.json").read_text())
    assert KEYS <= info.keys()
    assert info["url"].startswith("https://") and info["licence"]
    assert re.fullmatch("[0-9a-f]{64}", info["sha256"])
    assert info["metres_per_unit"] > 0
    assert len(info["middle"]) == len(info["ground"]) == len(info["up"]) == 3
    assert np.linalg.norm(info["up"]) == pytest.approx(1, abs=1e-3)
