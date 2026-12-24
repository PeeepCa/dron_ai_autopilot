import functools
import re
import subprocess
import sys

import numpy as np
import pytest
from test_detector import STUB

from autopilot.vision import evaluate, scenes
from autopilot.vision.detector import Detection

IMAGES = 60
START = 100000


@functools.cache
def scene(seed):
    return scenes.scene(seed, test=True)


class Fake:
    """Answers from the labels of the test scene that has the given image."""

    def __init__(self, change=lambda number, labels, found: found, start=START):
        self.change = change
        self.scenes = {}
        for number in range(IMAGES):
            made = scene(start + number)
            self.scenes[made.image.tobytes()] = number, made.labels
        self.seen = set()

    def __call__(self, image):
        number, labels = self.scenes[image.tobytes()]
        self.seen.add(number)
        found = [Detection(label.corners.copy(), 0.9) for label in labels if label.visible.all()]
        return self.change(number, labels, found)


def run(detector, start=START):
    return evaluate.main(["--images", str(IMAGES), "--start", str(start)], detector=detector)


def near(label):
    return label.visible.all() and 3 <= np.linalg.norm(label.offset) <= 10


def test_perfect_detector_passes_on_seeds_from_0_by_default(capsys):
    detector = Fake(start=0)
    assert evaluate.main(["--images", str(IMAGES)], detector=detector) == 0
    assert detector.seen == set(range(IMAGES))
    assert re.search(r"\d ?ms\b|\bms\b\D*\d", capsys.readouterr().out)


def test_start_picks_the_first_seed():
    detector = Fake()
    assert run(detector) == 0
    assert detector.seen == set(range(IMAGES))


def test_look_red_takes_the_red_test_scenes(monkeypatch):
    looks = set()

    def spy(seed, test=False, look=None):
        looks.add((test, look))
        return scene(seed)

    detector = Fake()
    monkeypatch.setattr(evaluate.scenes, "scene", spy)
    args = ["--images", str(IMAGES), "--start", str(START), "--look", "red"]
    assert evaluate.main(args, detector=detector) == 0
    assert looks == {(True, "red")}


def test_corners_shifted_by_3_px_fail():
    def shift(number, labels, found):
        return [Detection(d.corners + (3, 0), d.score) for d in found]

    assert run(Fake(shift)) == 1


def test_missing_every_10th_near_gate_fails():
    count = 0

    def miss(number, labels, found):
        nonlocal count
        kept = []
        for label, detection in zip((l for l in labels if l.visible.all()), found):
            if near(label):
                count += 1
                if count % 10 == 1:
                    continue
            kept.append(detection)
        return kept

    assert run(Fake(miss)) == 1


def test_a_false_gate_every_20th_image_fails():
    spots = np.array([(u, v) for u in range(40, 640, 80) for v in range(40, 360, 80)], float)
    square = np.array([(-20, -20), (20, -20), (20, 20), (-20, 20)], float)

    def add(number, labels, found):
        if number % 20:
            return found
        centres = np.array([l.center for l in labels]).reshape(-1, 2)
        clear = np.linalg.norm(spots[:, None] - centres, axis=2).min(axis=1, initial=1000)
        return found + [Detection(spots[clear.argmax()] + square, 0.5)]

    assert run(Fake(add)) == 1


def test_each_gate_twice_fails():
    def twice(number, labels, found):
        return found + [Detection(d.corners.copy(), 0.8) for d in found]

    assert run(Fake(twice)) == 1


def test_finding_nothing_fails():
    assert run(Fake(lambda number, labels, found: [])) == 1


def test_a_detection_on_a_partly_hidden_gate_is_not_false():
    added = 0

    def add(number, labels, found):
        nonlocal added
        # Too large to match, but centred on the gate.
        extra = [Detection(l.center + 1.6 * (l.corners - l.corners.mean(axis=0)), 0.5)
                 for l in labels if 0 < l.visible.sum() < 4]
        added += len(extra)
        return found + extra

    assert run(Fake(add)) == 0
    assert added > 0.02 * IMAGES  # enough to fail if they counted as false


def add_a_tiny_gate(monkeypatch):
    """Puts into every test scene an 8 px gate, far away, with all corners visible."""
    plain = evaluate.scenes.scene
    center = np.array((20.0, 20.0))
    corners = center + [(-4, -4), (4, -4), (4, 4), (-4, 4)]
    tiny = scenes.Label(corners, np.ones(4, bool), center, np.array((60.0, 0, 0)), 0.0)

    def with_tiny(seed, test=False, look=None):
        made = plain(seed, test=test)
        return scenes.Scene(made.image, made.attitude, made.labels + (tiny,), made.style)

    monkeypatch.setattr(evaluate.scenes, "scene", with_tiny)
    scene.cache_clear()


@pytest.mark.parametrize("kind", ("partly visible", "tiny"))
def test_only_one_detection_per_partly_visible_or_tiny_gate_is_excused(kind, monkeypatch, request):
    if kind == "tiny":
        request.addfinalizer(scene.cache_clear)
        add_a_tiny_gate(monkeypatch)

    def extras(copies):
        def add(number, labels, found):
            if kind == "tiny":
                spots = [labels[-1].corners]
            else:
                spots = [l.center + 1.6 * (l.corners - l.corners.mean(axis=0))
                         for l in labels if 0 < l.visible.sum() < 4]
            return found + [Detection(c.copy(), 0.5) for c in spots for _ in range(copies)]

        return add

    assert run(Fake(extras(1))) == 0
    assert run(Fake(extras(3))) == 1


def test_gates_without_a_pose_count_against_the_figures(monkeypatch):
    locate, calls = evaluate.locate, 0

    def mostly_none(corners, attitude):
        nonlocal calls
        calls += 1
        return locate(corners, attitude) if calls % 3 == 0 else None

    monkeypatch.setattr(evaluate, "locate", mostly_none)
    assert run(Fake()) == 1
    assert calls > 0


def test_command_runs_the_given_model_and_exits_1_on_failure(tmp_path):
    model = tmp_path / "stub.onnx"
    model.write_bytes(STUB)
    done = subprocess.run(
        [sys.executable, "-m", "autopilot.vision.evaluate",
         "--images", "2", "--model", str(model)],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr
