"""Real racing images (TII layout), made up here: converted, trained on and evaluated."""

import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from autopilot.vision import scenes
from autopilot.vision.detector import Detection

ROOT = Path(__file__).resolve().parents[1]
RAW = (640, 480)
OURS = np.array([[320.0, 0, 320], [0, 320, 180], [0, 0, 1]])
# Calibrations close to the dataset's: (K, distortion).
TRACK = ([[286.7, 0, 317.0], [0, 383.2, 206.6], [0, 0, 1]], [-0.259, 0.076, 0, 0, -0.010])
ELLIPSE = ([[289.9, 0, 316.6], [0, 387.1, 241.9], [0, 0, 1]], [-0.281, 0.109, 0, 0, -0.023])
INNER, OUTER = 0.76, 1.35  # half sizes, m
SQUARE = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)  # TL, TR, BR, BL
ORANGE = (0, 140, 255)
MIRRORED = [1, 0, 3, 2]  # the corner that gets each name after mirroring

TRAIN_FLIGHTS = ("05a-ellipse", "13a-trackRATM")
TEST_FLIGHTS = ("06a-ellipse", "12a-lemniscate", "18a-trackRATM")


def gates_of(flight, number):
    """(centre in the camera frame: right, down, forward; roll) of each gate in a frame."""
    s = 0.09 * (TRAIN_FLIGHTS + TEST_FLIGHTS).index(flight)  # other places in each flight
    rolled = ((0.3 + s, 0.0, 4.0), 0.75)
    if number % 5:
        return [((-1.0 + s, 0.3, 5.0), 0.0)]
    return {
        0: [((-0.8 + s, 0.1, 4.0), 0.0)],
        5: [rolled],
        10: [((0.7 + s, -0.2, 3.5), 0.5)],
        # A full gate, and one cut off by our image's right or the raw image's bottom.
        15: [((-1.6 + s, -0.5, 5.0), -0.2),
             ((2.7 + s, 0.0, 3.0), 0.0) if "trackRATM" in flight else ((0.9 + s, 1.9, 3.0), 0.0)],
        20: [((-2.0 + s, 0.0, 5.0), 0.0), rolled],
    }[number]


KEPT = {flight: (0, 10, 15) for flight in TRAIN_FLIGHTS}
KEPT.update({flight: (0, 10) for flight in TEST_FLIGHTS})  # their frames stop at 10


def points(centre, roll, offsets):
    """Camera-frame points of a flat gate facing the camera, offsets in its own plane."""
    c, s = np.cos(roll), np.sin(roll)
    plane = offsets @ np.array([[c, s], [-s, c]])
    return np.column_stack((plane, np.zeros(len(plane)))) + centre


def distorted(p, calibration):
    K, D = np.array(calibration[0]), np.array(calibration[1])
    return cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0][:, 0]


def ours(p):
    q = p @ OURS.T
    return q[:, :2] / q[:, 2:]


def inside(pixels, size):
    return ((pixels >= 0) & (pixels < size)).all(axis=1)


def expected(flight, number):
    """(corners, visible, centre) of each gate in our 640x360 camera."""
    calibration = TRACK if "trackRATM" in flight else ELLIPSE
    out = []
    for centre, roll in gates_of(flight, number):
        p = points(centre, roll, INNER * SQUARE)
        corners = ours(p)
        visible = inside(distorted(p, calibration), RAW) & inside(corners, (640, 360))
        out.append((corners, visible, ours(np.array([centre]))[0]))
    return out


def write_frame(images, labels, flight, number):
    calibration = TRACK if "trackRATM" in flight else ELLIPSE
    # Coarse grey blocks, different in every frame, so that images can be told apart.
    rng = np.random.default_rng([(TRAIN_FLIGHTS + TEST_FLIGHTS).index(flight), number])
    blocks = rng.integers(50, 180, (10, 13), np.uint8)
    image = cv2.resize(blocks, None, fx=50, fy=50, interpolation=cv2.INTER_NEAREST)
    image = cv2.cvtColor(image[:RAW[1], :RAW[0]], cv2.COLOR_GRAY2BGR)
    rows = []
    along = np.linspace(0, 1, 30)[:, None]
    for centre, roll in gates_of(flight, number):
        for k in range(4):
            a, b = SQUARE[k], SQUARE[(k + 1) % 4]
            edge = a + along * (b - a)
            bar = np.vstack((OUTER * edge, INNER * edge[::-1]))
            polygon = distorted(points(centre, roll, bar), calibration)
            cv2.fillPoly(image, [np.round(polygon).astype(np.int32)], ORANGE)
        inner = distorted(points(centre, roll, INNER * SQUARE), calibration)
        outer = distorted(points(centre, roll, OUTER * SQUARE), calibration).clip(0, RAW)
        low, high = outer.min(axis=0), outer.max(axis=0)
        row = [0, *((low + high) / 2 / RAW), *((high - low) / RAW)]
        for point, seen in zip(inner, inside(inner, RAW)):
            row += [*(point / RAW), 2] if seen else [0.0, 0.0, 0]
        rows.append(" ".join(str(v) for v in row))
    name = f"{number:05d}_{1704701147000000 + number * 8000}"
    cv2.imwrite(str(images / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (labels / f"{name}.txt").write_text("\n".join(rows) + "\n")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """The folder `python -m autopilot.vision.real SRC OUT` makes from a made-up dataset."""
    src, out = tmp_path_factory.mktemp("src"), tmp_path_factory.mktemp("data") / "real"
    calibrations = src / "camera_calibration"
    calibrations.mkdir()
    for name, (K, D) in (("a-trackRATM", TRACK), ("ap-ellipse-lemniscate", ELLIPSE)):
        (calibrations / f"calib_{name}.json").write_text(json.dumps({"mtx": K, "dist": [D]}))
    for flight in TRAIN_FLIGHTS + TEST_FLIGHTS:
        folder = src / "autonomous" / f"flight-{flight}"
        # As the dataset's script unzips them, or one level deeper.
        deeper = "13a" in flight or "06a" in flight
        images = folder / ("camera" if deeper else "") / f"camera_flight-{flight}"
        labels = folder / ("label" if deeper else "") / f"label_flight-{flight}"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for number in range(max(KEPT[flight]) + (6 if flight in TRAIN_FLIGHTS else 1)):
            write_frame(images, labels, flight, number)
    done = subprocess.run([sys.executable, "-m", "autopilot.vision.real", str(src), str(out)],
                          capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    return out


def load(out, test=False):
    from autopilot.vision import real

    return list(real.load(out, test=test))


def same_gate(corners, visible, gate):
    return (np.array_equal(visible, gate[1]) and
            np.linalg.norm(corners[gate[1]] - gate[0][gate[1]], axis=1).max() < 3)


@pytest.mark.parametrize("test, flights", [(False, TRAIN_FLIGHTS), (True, TEST_FLIGHTS)])
def test_converted_frames_and_labels(data, test, flights):
    wanted = [expected(flight, number) for flight in flights for number in KEPT[flight]]
    samples = load(data, test)
    assert len(samples) == len(wanted)  # every 5th frame, without the rolled ones

    for gates in wanted:
        matches = [s for s in samples if len(s[1]) == len(gates) and
                   all(any(same_gate(c, v, g) for c, v in zip(s[1], s[2])) for g in gates)]
        assert len(matches) == 1, gates
        image, corners, visible, centres = matches[0]
        assert image.shape == (360, 640, 3) and image.dtype == np.uint8
        for gate in gates:
            found = next(i for i in range(len(corners)) if same_gate(corners[i], visible[i], gate))
            seen = gate[1]
            assert np.linalg.norm(corners[found][seen] - gate[0][seen], axis=1).max() < 0.5
            if seen.all():
                assert np.linalg.norm(centres[found] - gate[2]) < 1
                # The image is undistorted like the labels: orange in the middle of each bar.
                middles = gate[2] + (gate[0] - gate[2]) * (1 + OUTER / INNER) / 2
                for k in range(4):
                    u, v = np.round((middles[k] + middles[(k + 1) % 4]) / 2).astype(int)
                    if 0 <= u < 640 and 0 <= v < 360:
                        assert np.abs(image[v, u].astype(int) - ORANGE).max() < 60


def test_data_folder_is_ignored_by_git():
    done = subprocess.run(["git", "check-ignore", "--no-index", "-q", "data/real/x.jpg"], cwd=ROOT)
    assert done.returncode == 0


def grey(image):
    g = cv2.cvtColor(np.float32(image), cv2.COLOR_BGR2GRAY).ravel()
    return (g - g.mean()) / g.std()


def check_maps(maps, gates, mirrored):
    """The training maps hold exactly these gates, mirrored or not."""
    wanted = [[] for _ in range(4)]
    for corners, visible, centre in gates:
        if mirrored:
            corners = (corners * (-1, 1) + (639.5, 0))[MIRRORED]
            visible, centre = visible[MIRRORED], centre * (-1, 1) + (639.5, 0)
        for k in np.flatnonzero(visible):
            wanted[k].append((corners[k], centre if visible.all() else None))
    for k in range(4):
        cells = np.argwhere(maps[k] == 1)[:, ::-1]  # (x, y)
        assert len(cells) == len(wanted[k])
        for point, centre in wanted[k]:
            x, y = cells[np.linalg.norm((cells + 0.5) * 4 - point, axis=1).argmin()]
            made = (np.array([x, y]) + 0.5 + maps[4 + 2 * k:6 + 2 * k, y, x]) * 4
            assert np.linalg.norm(made - point) < 1.5
            if centre is not None:
                assert np.linalg.norm(made + maps[12 + 2 * k:14 + 2 * k, y, x] * 64 - centre) < 2


def test_a_third_of_every_batch_is_real_training_data(data):
    torch = pytest.importorskip("torch")
    from autopilot.vision import train

    samples = load(data) + load(data, test=True)
    training = len(load(data))
    references = np.array([grey(s[0]) for s in samples] + [grey(s[0][:, ::-1]) for s in samples])
    batches = iter(train.loader(0, 8, torch.device("cpu"), real=str(data)))

    mirrored_seen, changes = set(), []
    for _ in range(8):
        images, maps, _ = (np.asarray(part) for part in next(batches))
        assert images.shape == (8, 3, 384, 640)
        real = 0
        for image, target in zip(images, maps):
            image = image[:, :360].transpose(1, 2, 0) * 255
            alike = references @ grey(image) / image[..., 0].size
            if alike.max() < 0.8:
                continue  # a generated scene
            mirrored, index = divmod(int(alike.argmax()), len(samples))
            assert index < training, "a frame of a test flight was given to training"
            real += 1
            mirrored_seen.add(mirrored)
            original, corners, visible, centres = samples[index]
            changes.append(image.mean(axis=(0, 1)) - original.mean(axis=(0, 1)))
            check_maps(target, list(zip(corners, visible, centres)), bool(mirrored))
        assert real == 2  # of 8

    assert mirrored_seen == {0, 1}
    changes = np.array(changes)
    assert changes.mean(axis=1).std() > 1  # brightness
    assert (changes[:, 0] - changes[:, 2]).std() > 1  # colour


def test_train_command_passes_the_real_folder_on(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from autopilot.vision import train

    class Reached(Exception):
        pass

    def loader(*args, **kwargs):
        raise Reached([str(a) for a in (*args, *kwargs.values())])

    monkeypatch.setattr(train, "loader", loader)
    with pytest.raises(Reached) as reached:
        train.main(["--minutes", "0.01", "--device", "cpu", "--out", str(tmp_path / "n.onnx"),
                    "--real", "some/folder"])
    assert "some/folder" in reached.value.args[0]


def evaluated(data, capsys, on_scenes=lambda found: found, on_real=lambda found: found):
    """Exit code with and without --real, and the lines about the real images."""
    from autopilot.vision import evaluate

    known = {}
    for number in range(30):
        made = scenes.scene(100000 + number, test=True)
        known[made.image.tobytes()] = on_scenes, [
            Detection(g.corners.copy(), 0.9) for g in made.labels if g.visible.all()]
    for image, corners, visible, _ in load(data, test=True):
        known[image.tobytes()] = on_real, [
            Detection(np.array(c, float), 0.9) for c, v in zip(corners, visible) if v.all()]

    def detector(image):
        change, found = known[image.tobytes()]
        return change(found)

    argv = ["--images", "30", "--start", "100000"]
    plain = evaluate.main(argv, detector=detector)
    assert "real" not in capsys.readouterr().out.lower()
    with_real = evaluate.main(argv + ["--real", str(data)], detector=detector)
    lines = [line.lower() for line in capsys.readouterr().out.splitlines()]
    return plain, with_real, [line for line in lines if "real" in line]


def line_about(lines, word, without=()):
    chosen = [l for l in lines if word in l and not any(w in l for w in without)]
    assert len(chosen) == 1, (word, lines)
    return chosen[0]


def test_real_figures_are_printed_and_do_not_change_a_pass(data, capsys):
    plain, with_real, perfect = evaluated(data, capsys)
    assert plain == with_real == 0
    assert re.search(r"\b100(\.0+)? ?%", line_about(perfect, "found", ("corner", "false")))

    def shifted(found):
        return [Detection(d.corners + (3, 0), d.score) for d in found]

    plain, with_real, lines = evaluated(data, capsys, on_real=shifted)
    assert plain == with_real == 0
    numbers = re.findall(r"\d+\.?\d*", line_about(lines, "corner"))
    assert any(2.9 <= float(n) <= 3.1 for n in numbers)

    def one_more(found):
        square = np.array([(-20, -20), (20, -20), (20, 20), (-20, 20)]) + (320.0, 330.0)
        return found + [Detection(square, 0.5)]

    plain, with_real, lines = evaluated(data, capsys, on_real=one_more)
    assert plain == with_real == 0
    assert line_about(lines, "false") != line_about(perfect, "false")

    plain, with_real, lines = evaluated(data, capsys, on_real=lambda found: [])
    assert plain == with_real == 0
    assert line_about(lines, "found", ("corner", "false")) != line_about(
        perfect, "found", ("corner", "false"))


def test_good_real_figures_do_not_rescue_a_failure(data, capsys):
    plain, with_real, _ = evaluated(data, capsys, on_scenes=lambda found: [])
    assert plain == with_real == 1


def test_a_corner_where_the_lens_model_has_no_inverse_is_not_used(tmp_path):
    """Near the raw image's corners, undistorting gives a place that does not project back."""
    from autopilot.vision import real

    calibrations = tmp_path / "src" / "camera_calibration"
    calibrations.mkdir(parents=True)
    for name, (K, D) in (("a-trackRATM", TRACK), ("ap-ellipse-lemniscate", ELLIPSE)):
        (calibrations / f"calib_{name}.json").write_text(json.dumps({"mtx": K, "dist": [D]}))
    lost = (27, 446)  # raw pixels of the marked bottom left corner
    # TL, TR, BR in our camera. The second gate is rolled 0.72 rad by its two good
    # edges, and only 0.47 rad if the lost corner's wrong place is counted too.
    gates = {"05a-ellipse": [(60, 180), (180, 180), (180, 300)],
             "07a-ellipse": [(110, 100), (230.3, 205.5), (124.8, 325.8)]}
    for flight, good in gates.items():
        folder = tmp_path / "src" / "autonomous" / f"flight-{flight}"
        folder.mkdir(parents=True)
        rays = np.column_stack((good, np.ones(3))) @ np.linalg.inv(OURS).T
        raw = np.vstack((distorted(rays, ELLIPSE), lost))
        low, high = raw.min(axis=0), raw.max(axis=0)
        row = [0, *((low + high) / 2 / RAW), *((high - low) / RAW)]
        for point in raw:
            row += [*(point / RAW), 2]
        cv2.imwrite(str(folder / "00000_1.jpg"), np.zeros((RAW[1], RAW[0], 3), np.uint8))
        (folder / "00000_1.txt").write_text(" ".join(str(v) for v in row) + "\n")

    real.convert(tmp_path / "src", tmp_path / "out")
    samples = real.load(tmp_path / "out")

    assert len(samples) == 1  # the rolled gate's frame is left out
    _, corners, visible, centres = samples[0]
    good = np.array(gates["05a-ellipse"])
    assert visible.tolist() == [[True, True, True, False]]
    assert np.abs(corners[0, :3] - good).max() < 0.5
    assert np.isnan(centres[0]).all() or np.abs(centres[0] - (good[0] + good[2]) / 2).max() < 0.5


def test_two_corners_marked_at_one_place_are_not_used(tmp_path):
    from autopilot.vision import real

    src = tmp_path / "src"
    calibrations = src / "camera_calibration"
    calibrations.mkdir(parents=True)
    for name, (K, D) in (("a-trackRATM", TRACK), ("ap-ellipse-lemniscate", ELLIPSE)):
        (calibrations / f"calib_{name}.json").write_text(json.dumps({"mtx": K, "dist": [D]}))
    folder = src / "autonomous" / "flight-14a-trackRATM"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "03320_1704702020345941.jpg"), np.zeros((RAW[1], RAW[0], 3), np.uint8))
    # The dataset's own line, then the same gate with its corners moved into our image.
    rows = ("0 0.5640625 0.5005104166666666 0.6824999999999999 0.9989791666666666 "
            "0.33187500000000003 0.018125 2 0.799328125 0.8634166666666666 2 "
            "0.799328125 0.8634166666666666 2 0.3096875 0.8293750000000001 2\n"
            "0 0.505 0.44 0.39 0.68 0.331875 0.1 2 0.7 0.6 2 0.7 0.6 2 0.3096875 0.78 2\n")
    (folder / "03320_1704702020345941.txt").write_text(rows)

    real.convert(src, tmp_path / "out")
    _, corners, visible, centres = real.load(tmp_path / "out")[0]

    assert not visible[:, [1, 2]].any()  # TR, BR
    assert visible[1, [0, 3]].all()  # TL, BL; in the dataset's line they are outside our image
    assert np.isnan(centres).all()
