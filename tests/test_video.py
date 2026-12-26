from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autopilot import camera, pilot, race, video
from autopilot.course import OPENING, Course, Gate, random_course
from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.types import ExactState, Observation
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


# A made-up flight by vision: 41 physics steps, an image on every 4th, each 8 steps late.
# Image j is flat gray, and its one found gate stands at one of three places.
STEPS = 40
PLAIN_PIXEL = (350, 10)  # (row, column) that no mark or text reaches
PARTIALS = (  # three corners (TL, TR, BR) and two (BL, BR)
    (np.array([0, 1, 2]), np.array([(40.0, 200), (130, 200), (130, 290)]), np.array((85.0, 245))),
    (np.array([3, 2]), np.array([(520.0, 330), (600, 330)]), np.array((560.0, 290))))


def shade(index):
    return 40 + 8 * index


def gate_corners(index):
    return (200 + 100 * (index % 3), 220) + 60 * _SQUARE


def has_mark(frame, index, point):
    return marked(frame, np.full_like(frame, shade(index)), np.asarray(point))


class StandIn:
    """Detector whose raw output is only the number of the image it was given."""

    def raw(self, frame):
        assert (frame == frame[0, 0]).all(), "the pilot got a drawn-on image"
        return (int(frame[0, 0, 0]) - shade(0)) // 8

    def __call__(self, frame):
        return pilot.decode(self.raw(frame))


def film_by_vision(tmp_path, monkeypatch, reason, argv=(), speeds=None, roll=0.0):
    """Run `video.main --vision` over the made-up flight.

    Returns the exit code, the written frames, the texts put on each and the writer's fps.
    """
    frames, texts, fps = [], [], []
    put_text = cv2.putText

    class Writer:
        def __init__(self, path, fourcc, rate, size):
            fps.append(rate)

        def isOpened(self):
            return True

        def write(self, image):
            frames.append(image.copy())

        def release(self):
            pass

    def spy(image, text, *args, **kwargs):
        texts.append((len(frames), text))
        return put_text(image, text, *args, **kwargs)

    def fly_by_vision(seed, detector=None, on_step=None, speed=None, place=None, track=None,
                      look=None, line=False, known=None):
        assert known is None, "gates without the option"
        assert not line, "a line without the option"
        assert place is None, "a place without --place"
        assert track is None and look is None, "a track or a look without the option"
        if speeds is not None:
            speeds.append(speed)
        start = random_course(seed).start
        flyer = pilot.VisionPilot(detector if detector is not None else StandIn())
        level, still = np.array((np.cos(roll / 2), np.sin(roll / 2), 0, 0)), np.zeros(3)
        images = []
        for step in range(STEPS + 1):
            now, image = step / 120, None
            if step % 4 == 0:
                image = np.full((360, 640, 3), shade(len(images)), np.uint8)
                images.append(image)
            late = (step - 8) // 4
            sensed = Observation(
                now, still, np.array((0, 0, -9.81)), level,
                frame=images[late] if late >= 0 else None,
                frame_time=4 * late / 120 if late >= 0 else None)
            flyer.sense(sensed)
            # The true position is this far from where the pilot believes it is.
            true = flyer.estimator.now()[0] + start + (0, 0.42 + 0.01 * step, 0)
            velocity = (5 + 0.1 * step) * np.array((0.6, 0.8, 0))
            obs = Observation(now, still, sensed.accel, level,
                              exact=ExactState(true, velocity))
            on_step(obs, SimpleNamespace(next_gate=1 + step // 8, finished=False), flyer, image)
            if step % 2 == 0:
                flyer.step(sensed)
        return race.VisionResult(seed, reason, 7, STEPS / 120, 0.9, 0.5, 5.0)

    monkeypatch.setattr(pilot, "decode", lambda index: [Detection(gate_corners(index), 0.73)])
    monkeypatch.setattr(pilot, "partial", lambda raw, full: list(PARTIALS))
    monkeypatch.setattr(race, "fly_by_vision", fly_by_vision)
    monkeypatch.setattr(cv2, "VideoWriter", Writer)
    monkeypatch.setattr(cv2, "putText", spy)
    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--seed", "0", "--out", str(tmp_path / "vision.mp4"), *argv],
                   detector=StandIn())
    return stop.value.code, frames, texts, fps


def test_vision_films_each_image_with_what_the_pilot_saw_on_the_one_it_looked_at(
        tmp_path, monkeypatch, capsys):
    code, frames, texts, fps = film_by_vision(tmp_path, monkeypatch, "finished")

    assert not code
    assert fps == [30]
    assert len(frames) == 11  # one for each image drawn
    # When image j is drawn, the newest one the pilot has looked at is j - 3.
    for drawn in range(3, 11):
        frame, seen = frames[drawn], drawn - 3
        assert abs(int(frame[PLAIN_PIXEL][0]) - shade(seen)) <= 2, "not the looked-at image"
        for corner in gate_corners(seen):
            assert has_mark(frame, seen, corner)
        for start, end in zip(gate_corners(seen), np.roll(gate_corners(seen), -1, axis=0)):
            assert has_mark(frame, seen, (start + end) / 2)
        # No outline where the gates of the neighbouring images stand (their lower corners).
        for other in (seen + 1, seen + 2):
            for corner in gate_corners(other)[2:]:
                if not np.isin(corner[0], gate_corners(seen)[:, 0]):
                    assert not has_mark(frame, seen, corner)
        for _, points, _ in PARTIALS:
            for point in points:
                assert has_mark(frame, seen, point)

        # The three corners are not joined the way a found gate's are: compare with a thin
        # closed outline with a ring at each corner.
        area = np.s_[190:301, 30:141]
        outline = np.zeros(frame.shape[:2], np.uint8)
        points = PARTIALS[0][1].astype(np.int32)
        cv2.polylines(outline, [points], True, 255, 1, cv2.LINE_AA)
        for point in points:
            cv2.circle(outline, point.tolist(), 3, 255, 1, cv2.LINE_AA)
        drawn_there = np.abs(frame[area].astype(int) - shade(seen)).max(axis=2) > 60
        assert (drawn_there ^ (outline[area] > 60)).sum() > 30, "a partial looks like a gate"

    for k in range(11):
        step = 4 * k
        written = {text for index, text in texts if index == k}
        assert {f"time {step / 120:.2f} s", f"speed {5 + 0.1 * step:.1f} m/s",
                f"gate {2 + step // 8}/10",
                f"position error {0.42 + 0.01 * step:.2f} m"} <= written
    printed = capsys.readouterr().out
    for part in ("finished", "11 frames", str(tmp_path / "vision.mp4")):
        assert part in printed


def test_vision_films_the_image_as_it_was_taken_in_a_steep_turn(tmp_path, monkeypatch):
    code, frames, _, _ = film_by_vision(tmp_path, monkeypatch, "finished", roll=0.9)

    assert not code
    assert len(frames) == 11
    for drawn in range(3, 11):
        assert abs(int(frames[drawn][PLAIN_PIXEL][0]) - shade(drawn - 3)) <= 2


def test_vision_flight_that_does_not_finish_exits_1(tmp_path, monkeypatch, capsys):
    code = film_by_vision(tmp_path, monkeypatch, "gate hit")[0]

    assert code == 1
    assert "gate hit" in capsys.readouterr().out


def test_vision_with_detect_is_a_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(race, "fly_by_vision", lambda *args, **kwargs: pytest.fail("flew"))
    monkeypatch.setattr(race, "fly", lambda *args, **kwargs: pytest.fail("flew"))

    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--detect", "--seed", "0", "--out", str(tmp_path / "no.mp4")],
                   detector=StandIn())

    assert stop.value.code == 2
    error = capsys.readouterr().err
    assert "unrecognized" not in error
    assert "--vision" in error.splitlines()[-1] and "--detect" in error.splitlines()[-1]


@pytest.mark.parametrize("argv, speed", [
    ([], None), (["--speed", "2"], 2.0), (["--speed", "8"], 8.0),
])
def test_vision_video_flies_at_the_chosen_speed(tmp_path, monkeypatch, argv, speed):
    speeds = []
    film_by_vision(tmp_path, monkeypatch, "finished", argv, speeds)
    assert speeds == [speed]


@pytest.mark.parametrize("argv", [
    ["--speed", "6"], ["--detect", "--speed", "6"],
    ["--vision", "--speed", "1.9"], ["--vision", "--speed", "8.1"], ["--vision", "--speed", "nan"],
])
def test_speed_without_vision_or_outside_2_to_8_is_a_usage_error(
        tmp_path, monkeypatch, capsys, argv):
    for name in ("fly", "fly_by_vision"):
        monkeypatch.setattr(race, name, lambda *a, **k: pytest.fail("flew"))
    path = tmp_path / "no.mp4"
    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--out", str(path), *argv], detector=StandIn())
    error = capsys.readouterr().err
    assert stop.value.code == 2 and not path.exists()
    assert "--speed" in error and "unrecognized" not in error


class StandInPlace:
    """What a video asks of a Place: images with distances, and a course by the seed."""

    color = (200, 80, 40)

    def draw(self, position, attitude):
        image = np.full((360, 640, 3), self.color, np.uint8)
        return image, np.full((360, 640), np.inf)

    def course(self, seed):
        start = np.array([5.0, -3.0, -2.0])
        ahead = np.array([np.cos(1.0), np.sin(1.0), 0.0])
        return Course(start, 1.0, tuple(Gate(start + d * ahead, 1.0) for d in (8.0, 16.0)))


def test_vision_video_in_a_place_shows_its_images_and_its_course(tmp_path, monkeypatch, capsys):
    names, texts = [], []
    put_text = cv2.putText

    def make(name):
        names.append(name)
        return StandInPlace()

    def spy(image, text, *args, **kwargs):
        texts.append(text)
        return put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(video, "Place", make)
    monkeypatch.setattr(race, "VISION_TIME_LIMIT", 0.5)
    monkeypatch.setattr(cv2, "putText", spy)
    path = tmp_path / "place.mp4"

    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--place", "train", "--seed", "0", "--out", str(path)])

    assert stop.value.code == 1
    assert names == ["train"]
    frames = read(path)[-1]
    assert len(frames) == 16
    # The place is blue: its brightness and noise vary, but blue stays well above red.
    for frame in frames:
        blue, _, red = np.median(frame[200:], axis=(0, 1))
        assert blue > red + 40
    assert "gate 1/2" in texts and not any(text.endswith("/10") for text in texts)
    assert "time limit" in capsys.readouterr().out


def test_vision_video_passes_the_place_and_the_speed_on(tmp_path, monkeypatch):
    place, flights = StandInPlace(), []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             line=False, known=None):
        assert not line, "a line without the option"
        assert track is None and look is None, "a track or a look without the option"
        assert known is None, "gates without the option"
        flights.append((seed, speed, place))
        return race.VisionResult(seed, "finished", 2, 5.0, 0.9, 0.5, 5.0)

    monkeypatch.setattr(video, "Place", lambda name: place)
    monkeypatch.setattr(race, "fly_by_vision", fake)
    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--place", "train", "--speed", "6", "--seed", "3",
                    "--out", str(tmp_path / "v.mp4")], detector=StandIn())
    assert not stop.value.code
    assert flights == [(3, 6.0, place)]


def place_usage_error(tmp_path, monkeypatch, capsys, argv, message):
    for name in ("fly", "fly_by_vision"):
        monkeypatch.setattr(race, name, lambda *a, **k: pytest.fail("flew"))
    path = tmp_path / "no.mp4"
    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--out", str(path), *argv], detector=StandIn())
    error = capsys.readouterr().err
    assert stop.value.code == 2 and not path.exists()
    assert message in error and "unrecognized" not in error


@pytest.mark.parametrize("argv", [["--place", "train"], ["--detect", "--place", "train"]])
def test_video_place_needs_vision(tmp_path, monkeypatch, capsys, argv):
    place_usage_error(tmp_path, monkeypatch, capsys, argv, "--place")


def test_video_of_an_unknown_place_is_a_usage_error(tmp_path, monkeypatch, capsys):
    place_usage_error(tmp_path, monkeypatch, capsys,
                      ["--vision", "--place", "nowhere"], "train, truck")


def test_video_with_a_missing_scan_is_a_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PLACES_DIR", raising=False)
    place_usage_error(tmp_path, monkeypatch, capsys,
                      ["--vision", "--place", "train"], "PLACES_DIR")


def test_vision_video_of_a_track_in_the_red_look(tmp_path, monkeypatch, capsys):
    from autopilot.tracks import track

    looks, layouts, texts = [], [], []
    put_text = cv2.putText

    class Scenery(race.Scenery):
        def __init__(self, seed, exposure=0.0, place=None, look=None):
            looks.append(look)
            super().__init__(seed, exposure, place, look)

    class Pilot(race.VisionPilot):
        def __init__(self, *args, layout=None, **kwargs):
            layouts.append(layout)
            super().__init__(*args, layout=layout, **kwargs)

    def spy(image, text, *args, **kwargs):
        texts.append(text)
        return put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(race, "Scenery", Scenery)
    monkeypatch.setattr(race, "VisionPilot", Pilot)
    monkeypatch.setattr(race, "VISION_TIME_LIMIT", 0.5)
    monkeypatch.setattr(cv2, "putText", spy)
    path = tmp_path / "track.mp4"

    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--track", "california", "--look", "red", "--seed", "0",
                    "--out", str(path)])

    assert stop.value.code == 1
    assert looks == ["red"]
    layout, = layouts
    assert np.array_equal([g.center for g in layout],
                          [g.center for g in track("california", 0)[0]])
    assert len(read(path)[-1]) == 16
    assert "gate 1/11" in texts and not any(text.endswith("/10") for text in texts)
    # The position error is counted from the track's start.
    errors = [float(text.split()[2]) for text in texts if text.startswith("position error")]
    assert errors and max(errors) < 1
    assert "time limit" in capsys.readouterr().out


@pytest.mark.parametrize("argv, name, look", [
    (["--track", "qualifier1"], "qualifier1", None),
    (["--look", "red"], None, "red"),
    (["--track", "wide"], "wide", None),
])
def test_vision_video_passes_the_track_and_the_look_on(tmp_path, monkeypatch, argv, name, look):
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             line=False, known=None):
        assert not line, "a line without the option"
        assert known is None, "gates without the option"
        flights.append((seed, speed, place, track, look))
        return race.VisionResult(seed, "finished", 6, 5.0, 0.9, 0.5, 5.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--speed", "6", "--seed", "3", "--out", str(tmp_path / "v.mp4"),
                    *argv], detector=StandIn())
    assert not stop.value.code
    assert flights == [(3, 6.0, None, name, look)]


@pytest.mark.parametrize("argv, words", [
    (["--track", "california"], ["--track", "--vision"]),
    (["--detect", "--look", "red"], ["--look", "--vision"]),
    (["--vision", "--place", "train", "--track", "california"], ["--track", "--place"]),
    (["--vision", "--place", "train", "--look", "red"], ["--look", "--place"]),
    (["--vision", "--track", "nowhere"], ["--track", "qualifier1", "california", "wide"]),
    (["--vision", "--look", "blue"], ["--look", "red"]),
])
def test_video_wrong_use_of_track_or_look_is_a_usage_error(
        tmp_path, monkeypatch, capsys, argv, words):
    monkeypatch.setattr(video, "Place", lambda name: StandInPlace())
    for name in ("fly", "fly_by_vision"):
        monkeypatch.setattr(race, name, lambda *a, **k: pytest.fail("flew"))
    path = tmp_path / "no.mp4"
    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--out", str(path), *argv], detector=StandIn())
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not path.exists()
    assert "unrecognized" not in message
    assert all(word in message for word in words), message


# The racing line (T78).


class PilotMade(Exception):
    """Ends a video as soon as its pilot is made."""


def pilot_options(monkeypatch, film):
    """What `film()` gives the VisionPilot; nothing is flown."""
    made = []

    def make(*args, **kwargs):
        made.append(kwargs)
        raise PilotMade

    monkeypatch.setattr(race, "VisionPilot", make)
    with pytest.raises(PilotMade):
        film()
    options, = made
    return options


@pytest.mark.parametrize("options, line", [({}, False), ({"line": True}, True)])
def test_racing_line_choice_of_record_vision_reaches_the_pilot(
        tmp_path, monkeypatch, options, line):
    made = pilot_options(monkeypatch, lambda: video.record_vision(
        0, tmp_path / "line.mp4", detector=StandIn(), **options))
    assert made.get("line", False) is line


@pytest.mark.parametrize("argv, speed", [
    ([], pilot.CRUISE), (["--speed", "2"], 2.0), (["--speed", "12"], 12.0),
])
def test_racing_line_option_of_the_video_reaches_the_pilot(tmp_path, monkeypatch, argv, speed):
    made = pilot_options(monkeypatch, lambda: video.main(
        ["--vision", "--line", "--seed", "0", "--out", str(tmp_path / "line.mp4"), *argv],
        detector=StandIn()))
    assert (made["line"], made["speed"]) == (True, speed)


@pytest.mark.parametrize("argv, words", [
    (["--line"], ["--line", "--vision"]),
    (["--detect", "--line"], ["--line", "--vision"]),
    (["--vision", "--line", "--speed", "1.9"], ["--speed", "2 to 12"]),
    (["--vision", "--line", "--speed", "12.1"], ["--speed", "2 to 12"]),
    (["--vision", "--line", "--speed", "nan"], ["--speed", "2 to 12"]),
    (["--vision", "--speed", "8.1"], ["--speed", "2 to 8"]),
    (["--vision", "--speed", "12"], ["--speed", "2 to 8"]),
])
def test_racing_line_usage_errors_of_the_video(tmp_path, monkeypatch, capsys, argv, words):
    for name in ("fly", "fly_by_vision"):
        monkeypatch.setattr(race, name, lambda *a, **k: pytest.fail("flew"))
    path = tmp_path / "no.mp4"
    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--out", str(path), *argv], detector=StandIn())
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not path.exists()
    assert "unrecognized" not in message
    assert all(word in message for word in words), message


# Without the track's layout (T83).


@pytest.mark.parametrize("known", [None, (), (Gate(np.array((9.0, 1.0, 0.5)), 0.2),)],
                         ids=["track", "none", "others"])
def test_known_gates_of_record_vision_reach_the_pilot(tmp_path, monkeypatch, known):
    from autopilot.tracks import track

    made = pilot_options(monkeypatch, lambda: video.record_vision(
        0, tmp_path / "known.mp4", detector=StandIn(), track="qualifier1", known=known))

    layout, course = track("qualifier1", 0)
    wanted = layout if known is None else known
    assert [tuple(g.center) for g in made["layout"] or ()] == [tuple(g.center) for g in wanted]
    assert made["start_yaw"] == course.start_yaw


@pytest.mark.parametrize("argv, known", [([], None), (["--no-layout"], ())])
def test_no_layout_option_of_the_video(tmp_path, monkeypatch, argv, known):
    flights = []

    def fake(seed, detector=None, on_step=None, speed=None, place=None, track=None, look=None,
             line=False, known=None):
        flights.append((track, known))
        return race.VisionResult(seed, "finished", 6, 5.0, 0.9, 0.5, 5.0)

    monkeypatch.setattr(race, "fly_by_vision", fake)
    with pytest.raises(SystemExit) as stop:
        video.main(["--vision", "--track", "qualifier1", "--seed", "0",
                    "--out", str(tmp_path / "v.mp4"), *argv], detector=StandIn())
    assert not stop.value.code
    assert flights == [("qualifier1", known)]


@pytest.mark.parametrize("argv", [["--vision"], ["--detect"], []])
def test_video_no_layout_needs_a_track(tmp_path, monkeypatch, capsys, argv):
    for name in ("fly", "fly_by_vision"):
        monkeypatch.setattr(race, name, lambda *a, **k: pytest.fail("flew"))
    path = tmp_path / "no.mp4"
    with pytest.raises(SystemExit) as stop:
        video.main(["--seed", "0", "--out", str(path), "--no-layout", *argv], detector=StandIn())
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert stop.value.code == 2 and not path.exists()
    assert "unrecognized" not in message
    assert "--no-layout" in message and "--track" in message, message
