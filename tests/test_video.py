import cv2
import numpy as np
import pytest

from autopilot import camera, race, video
from autopilot.course import random_course
from autopilot.sim.rotorpy_link import RotorpyLink

TOP_LEFT = np.s_[:120, :320]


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
