import cv2
import numpy as np
import pytest

from autopilot import camera, race, video
from autopilot.course import OPENING, random_course
from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.vision.detector import Detection, Detector
from autopilot.vision.pose import locate

TOP_LEFT = np.s_[:120, :320]
_SQUARE = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
# Two made-up detections in the lower half, away from the overlay text.
FAKE = (Detection((400, 230) + 100 * _SQUARE, 0.73), Detection((80, 230) + 80 * _SQUARE, 0.55))
# Six neighbouring gates, the right ones almost at the image's edge: (left, top, size, score).
CROWD = tuple(Detection((left, top) + size * _SQUARE, score) for left, top, size, score in (
    (360, 180, 60, 0.91), (430, 190, 60, 0.82), (500, 180, 60, 0.73),
    (570, 185, 66, 0.64), (505, 260, 70, 0.55), (580, 270, 58, 0.46)))


def read(path):
    """Size, frame rate and decoded frames of a video file."""
    capture = cv2.VideoCapture(str(path))
    size = tuple(capture.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    while (frame := capture.read()[1]) is not None:
        frames.append(frame)
    capture.release()
    return size, fps, frames


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def changed_pixels(image, plain):
    """How many pixels differ by more than compression would explain."""
    return int((cv2.absdiff(image, plain).max(axis=2) > 60).sum())


def marked(image, plain, point):
    """Whether something is drawn within 8 px of the point."""
    u, v = point.astype(int)
    window = np.s_[v - 8:v + 9, u - 8:u + 9]
    return changed_pixels(image[window], plain[window]) >= 4


def first_view_of_a_near_gate(seed):
    """Image and gate corners (4, 2) of the first frame with a whole, unhidden gate at 3 to 10 m."""
    gates = random_course(seed).gates
    steps = 0

    class Seen(Exception):
        pass

    def look(obs, tracker):
        nonlocal steps
        steps += 1
        if (steps - 1) % video.STEPS_PER_FRAME:
            return
        position, attitude = obs.exact.position, obs.attitude
        nearer = []
        for gate in sorted(gates, key=lambda g: np.linalg.norm(g.center - position)):
            corners, depth = camera.project(gate.corners(OPENING), position, attitude)
            if (3 <= np.linalg.norm(gate.center - position) <= 10
                    and (depth > camera.NEAR).all()
                    and ((corners >= 0) & (corners < (camera.WIDTH, camera.HEIGHT))).all()
                    and all(cv2.pointPolygonTest(p, (float(u), float(v)), False) < 0
                            for p in nearer for u, v in corners)):
                raise Seen(camera.draw(gates, position, attitude), corners)
            nearer += [p.astype(np.float32)
                       for p in camera.bar_outlines(gate, position, attitude)]

    with pytest.raises(Seen) as seen:
        race.fly(seed, on_step=look)
    return seen.value.args


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    """The one full race of this file, recorded."""
    path = tmp_path_factory.mktemp("video") / "flight.mp4"
    result, frame_count = video.record(0, path)
    return result, frame_count, *read(path)


def test_video_has_one_frame_per_30th_of_a_second_of_a_finished_race(flight):
    result, frame_count, size, fps, frames = flight
    assert (result.seed, result.reason, result.gates) == (0, "finished", 10)
    assert size == (640, 360)
    assert fps == pytest.approx(30)
    assert len(frames) == frame_count
    # One at the start, then every 4th step of the 120 Hz physics.
    assert frame_count == 1 + round(result.time * 120) // 4


def test_first_frame_is_the_camera_view_with_text_at_the_top_left(flight):
    frames = flight[-1]
    course = random_course(0)
    start = RotorpyLink(course.start, course.start_yaw).observe()
    plain = camera.draw(course.gates, start.exact.position, start.attitude)

    # Brightness only: the codec smears the colour at gate edges.
    assert (cv2.absdiff(gray(frames[0]), gray(plain))[180:] > 60).sum() < 50
    assert changed_pixels(frames[0][TOP_LEFT], plain[TOP_LEFT]) > 100


def test_unfinished_race_exits_1_with_text_on_every_frame(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(race, "TIME_LIMIT", 0.5)
    # Without --detect no model is loaded.
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX",
                        lambda *args: pytest.fail("loaded a model without --detect"))
    path = tmp_path / "short.mp4"

    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--out", str(path)])

    assert stop.value.code == 1
    frames = read(path)[-1]
    assert len(frames) == 16
    # No gate reaches the top left this close to the start.
    plain = np.full((360, 640, 3), camera.BACKGROUND, np.uint8)
    for frame in frames:
        assert changed_pixels(frame[TOP_LEFT], plain[TOP_LEFT]) > 100
    printed = capsys.readouterr().out
    for part in ("time limit", "16", str(path)):
        assert part in printed
    assert "gate found" not in printed


def test_detect_draws_what_is_found_and_counts_the_frames_with_a_gate(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(race, "TIME_LIMIT", 0.5)
    images, texts = [], []
    put_text = cv2.putText

    def spy(image, text, *args, **kwargs):
        texts.append((len(images), text))
        return put_text(image, text, *args, **kwargs)

    def detector(image):
        images.append(image.copy())
        # Two gates in every third frame, none in the others.
        return list(FAKE) if len(images) % 3 == 1 else []

    monkeypatch.setattr(cv2, "putText", spy)
    path = tmp_path / "detect.mp4"

    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--detect", "--out", str(path)], detector=detector)

    assert stop.value.code == 1
    frames = read(path)[-1]
    assert len(images) == len(frames) == 16

    # The detector gets the camera image alone: no text, no marks.
    course = random_course(0)
    start = RotorpyLink(course.start, course.start_yaw).observe()
    plain = camera.draw(course.gates, start.exact.position, start.attitude)
    assert np.array_equal(images[0], plain)
    colors = np.array((camera.BACKGROUND, camera.GATE))
    for image in images:
        assert (image[:, :, None] == colors).all(axis=3).any(axis=2).all()

    for found in FAKE:
        for corner in found.corners:
            assert marked(frames[0], plain, corner)
            # Nothing was found in the second frame.
            assert not marked(frames[1], images[1], corner)
    first = " ".join(text for count, text in texts if count == 1)
    for found in FAKE:
        distance = np.linalg.norm(locate(found.corners, start.attitude)[0])
        assert f"{distance:.1f} m" in first
        assert f"{found.score:.2f}" in first
    assert "gate found in 6 of 16 frames" in capsys.readouterr().out

def outline_points(found):
    """Pixels (N, 2) along the four sides of a fake detection."""
    ends = np.roll(found.corners, -1, axis=0)
    return np.concatenate([np.linspace(a, b, 100) for a, b in zip(found.corners, ends)]).astype(int)


def test_each_detection_of_a_frame_has_its_own_colour_and_a_label_of_its_own(
        tmp_path, monkeypatch):
    monkeypatch.setattr(race, "TIME_LIMIT", 0.02)
    plains, frames, calls = [], [], []
    put_text = cv2.putText

    class Writer:
        """Keeps the frames as drawn, without a codec's smearing."""

        def __init__(self, *args):
            pass

        def isOpened(self):
            return True

        def write(self, image):
            frames.append(image.copy())

        def release(self):
            pass

    def spy(image, text, origin, font, scale, color, thickness=1, *args):
        calls.append((len(plains), text, origin, font, scale, thickness))
        return put_text(image, text, origin, font, scale, color, thickness, *args)

    def detector(image):
        plains.append(image.copy())
        return list(CROWD)

    monkeypatch.setattr(cv2, "VideoWriter", Writer)
    monkeypatch.setattr(cv2, "putText", spy)
    video.record(0, tmp_path / "crowd.mp4", detector)
    image, plain = frames[0], plains[0]

    colors, boxes = [], []
    outlines = np.zeros(image.shape[:2], np.uint8)
    for found in CROWD:
        u, v = outline_points(found).T
        colors.append(np.median(image[v, u], axis=0))
        outlines[v, u] = 255
        # The top drawing of the label: (left, top, right, baseline).
        text, (x, y), font, scale, thickness = [
            call[1:] for call in calls if call[0] == 1 and f"{found.score:.2f}" in call[1]][-1]
        width, height = cv2.getTextSize(text, font, scale, thickness)[0]
        boxes.append((x, y - height, x + width, y))

    for i, first in enumerate(colors):
        for second in colors[i + 1:]:
            assert np.linalg.norm(first - second) >= 100, "two detections look alike"

    for i, (left, top, right, bottom) in enumerate(boxes):
        assert left >= 0 and top >= 0 and right <= camera.WIDTH and bottom <= camera.HEIGHT
        for other in boxes[i + 1:]:
            assert (right <= other[0] or other[2] <= left
                    or bottom <= other[1] or other[3] <= top), "two labels overlap"

    # Inside each label, apart from any outline that crosses it, its gate's colour dominates.
    drawn = (cv2.dilate(outlines, np.ones((11, 11), np.uint8)) == 0) & (image != plain).any(axis=2)
    for i, (left, top, right, bottom) in enumerate(boxes):
        pixels = image[top:bottom + 1, left:right + 1][drawn[top:bottom + 1, left:right + 1]]
        counts = [(np.linalg.norm(pixels - color, axis=1) < 50).sum() for color in colors]
        assert counts[i] >= 15 and counts[i] == max(counts), "label not in its outline's colour"


def test_committed_model_finds_a_near_gate_in_a_frame_of_seed_0():
    image, corners = first_view_of_a_near_gate(0)

    errors = [np.linalg.norm(d.corners - corners, axis=1).max() for d in Detector()(image)]

    assert min(errors, default=np.inf) <= 4
