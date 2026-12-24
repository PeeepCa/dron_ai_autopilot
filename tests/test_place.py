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


# A box in free air over the ground: its low and high corners in NED m.
BOX = np.array([[-6.0, -6.0, -5.0], [6.0, 6.0, -1.0]])


def box_surface(step=0.25):
    lo, hi = BOX
    axes = [np.linspace(a, b, int(round((b - a) / step)) + 1) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return grid[np.any((grid == lo) | (grid == hi), axis=1)]


class Yard:
    """Stands in for a scan of flat ground with a box; the sky and the bottom rows are unseen.

    Looking within 60 degrees of the heading `blocked` it shows `view` in the middle instead:
    "unseen", or "near" for something 5 m ahead.
    """

    def __init__(self, blocked=None, view=None):
        side = np.arange(-40.0, 40.1, 1.0)
        ground = np.stack((*np.meshgrid(side, side), np.zeros((len(side),) * 2)), -1)
        self.points = scan_point(np.vstack((ground.reshape(-1, 3), box_surface())))
        self.blocked, self.view = blocked, view
        self.image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        self.depth = np.full((HEIGHT, WIDTH), 100 / METRES)
        # Things close by at the sides, which are not in the way.
        self.depth[:, :240] = self.depth[:, 400:] = 1 / METRES
        self.seen = np.zeros((HEIGHT, WIDTH))
        self.seen[200:330] = 1.0

    def draw(self, rotation, position):
        depth, seen = self.depth, self.seen
        forward = AXES @ np.asarray(rotation, float)[2]
        if self.blocked is not None:
            ahead = forward[:2] / np.linalg.norm(forward[:2])
            if ahead @ (np.cos(self.blocked), np.sin(self.blocked)) > 0.5:
                if self.view == "unseen":
                    seen = np.zeros_like(seen)
                else:
                    depth = np.full_like(depth, 5 / METRES)
        return self.image, depth, seen


def yard(monkeypatch, *args):
    scan = Yard(*args)
    monkeypatch.setattr(place_module, "load_scan", lambda path: scan)
    return Place("yard")


def legs(course):
    return np.diff([course.start, *(gate.center for gate in course.gates)], axis=0)


def angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def test_courses_keep_their_limits_round_a_box(folders, monkeypatch):
    place = yard(monkeypatch)
    for seed in range(6):
        course = place.course(seed)
        assert len(course.gates) == 7
        points = np.array([course.start, *(gate.center for gate in course.gates)])
        assert np.all((-points[:, 2] >= 1.8 - 1e-6) & (-points[:, 2] <= 3.5 + 1e-6))
        lengths = np.linalg.norm(legs(course), axis=1)
        # 11 m level and the whole difference in height is 11.13 m.
        assert np.all((lengths >= 7 - 1e-6) & (lengths <= 11.2))
        headings = np.arctan2(legs(course)[:, 1], legs(course)[:, 0])
        yaws = np.array([gate.yaw for gate in course.gates])
        assert np.allclose(angle(yaws - headings), 0, atol=1e-6)
        assert angle(course.start_yaw - yaws[0]) == pytest.approx(0, abs=1e-6)
        assert np.all(np.abs(angle(np.diff(headings))) <= np.pi / 4 + 1e-6)
        along = points[:-1, None] + np.linspace(0, 1, 200)[:, None] * legs(course)[:, None]
        outside = np.maximum(np.maximum(BOX[0] - along, along - BOX[1]), 0)
        # 1.2 m, less what points 0.25 m apart and samples along a leg can miss.
        assert np.linalg.norm(outside, axis=-1).min() > 1.1
        assert (-along[..., 2]).min() > 1.2


def test_the_same_seed_gives_the_same_course_and_another_seed_another(folders, monkeypatch):
    first, again = yard(monkeypatch), yard(monkeypatch)
    courses = [first.course(seed) for seed in range(4)]
    for seed, course in enumerate(courses):
        other = again.course(seed)
        assert np.array_equal(course.start, other.start) and course.start_yaw == other.start_yaw
        for a, b in zip(course.gates, other.gates, strict=True):
            assert np.array_equal(a.center, b.center) and a.yaw == b.yaw
    assert len({tuple(course.start) for course in courses}) == 4


@pytest.mark.parametrize("blocked, view", ((np.pi, "unseen"), (-np.pi / 2, "near")))
def test_no_leg_heads_where_the_way_ahead_is_unseen_or_blocked(folders, monkeypatch,
                                                              blocked, view):
    place = yard(monkeypatch, blocked, view)
    for seed in range(4):
        yaws = np.array([gate.yaw for gate in place.course(seed).gates])
        assert np.all(np.cos(yaws - blocked) <= 0.5 + 1e-6)


def test_when_no_course_fits_the_error_names_the_place_and_the_seed(folders, monkeypatch):
    scan = Yard()
    scan.seen = np.zeros((HEIGHT, WIDTH))
    monkeypatch.setattr(place_module, "load_scan", lambda path: scan)
    with pytest.raises(RuntimeError) as error:
        Place("yard").course(4321)
    assert "yard" in str(error.value) and "4321" in str(error.value)
