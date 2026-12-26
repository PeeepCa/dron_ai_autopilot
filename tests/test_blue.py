import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot import tracks
from autopilot.course import Gate
from autopilot.sim.scenery import Scenery
from autopilot.vision import scenes
from autopilot.vision.blue import SLOPES, blue_beyond

DISTANCES = (2.5, 3.0, 3.5, 4.0, 4.5)  # m before the gate
FLAT = 3  # the index of slope 0


def attitude(yaw, roll=0.0, pitch=-0.15):
    return np.roll(Rotation.from_euler("ZYX", (yaw, pitch, roll)).as_quat(), 1)


def mean_shares(draw, gate, yaw, roll=0.0):
    """The shares over images taken on the way to the gate, flying with heading `yaw`."""
    ahead = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    look = attitude(yaw, roll)
    return np.mean([blue_beyond(draw(gate.center - d * ahead, look), look, d * ahead, gate.yaw)
                    for d in DISTANCES], axis=0)


def california(seed, gate, heading, roll=0.0):
    """Gate `gate` with the track line, approached `heading` rad off its direction of flight."""
    course = tracks.track("california", seed)[1]
    scenery = Scenery(seed, look="red")
    # The line starts where the first image is made.
    scenery.draw(course.gates, course.start, attitude(0.0, pitch=0.0))
    gate = course.gates[gate]
    return mean_shares(lambda position, look: scenery.draw(course.gates, position, look),
                       gate, gate.yaw + heading, roll)


def test_slopes():
    np.testing.assert_allclose(SLOPES, (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3), atol=1e-9)


@pytest.mark.parametrize("seed, roll", [(0, 0.0), (1, 0.0), (2, 0.4)])
def test_the_line_stops_behind_the_sixth_gate_from_the_east(seed, roll):
    shares = california(seed, 5, np.pi, roll)
    assert len(shares) == 7
    assert shares[FLAT] < 0.15


@pytest.mark.parametrize("seed, gate, roll", [(0, 5, 0.0), (1, 5, 0.0), (2, 5, 0.4), (0, 6, 0.0)])
def test_the_line_goes_on_behind_a_gate_flown_the_right_way(seed, gate, roll):
    assert california(seed, gate, 0.0, roll)[FLAT] > 0.35


def test_down_is_a_positive_slope():
    def high_up(next_down):
        gates = (Gate(np.array((6.0, 0.0, -3.0)), 0.0),
                 Gate(np.array((14.0, 0.0, -3.0 + next_down)), 0.0))
        scenery = Scenery(0, look="red")
        scenery.draw(gates, np.array((0.0, 0.0, -3.0)), attitude(0.0, pitch=0.0))
        return mean_shares(lambda position, look: scenery.draw(gates, position, look),
                           gates[0], 0.0)[1]  # slope -0.2

    assert high_up(-1.5) > high_up(1.5) + 0.2


def test_no_blue_without_a_line():
    gate = Gate(np.zeros(3), 0.0)
    rng = np.random.default_rng(0)

    def draw(position, look):
        image = scenes.dark_world(rng)
        scenes.red_gate(image, gate, position, look, np.random.default_rng(1))
        return scenes.camera_effects(rng, image)

    assert np.nanmax(mean_shares(draw, gate, 0.0)) < 0.15


def test_nan_when_the_points_are_out_of_view():
    frame = np.zeros((360, 640, 3), np.uint8)
    shares = blue_beyond(frame, attitude(np.pi), np.array((3.0, 0.0, 0.0)), 0.0)
    assert len(shares) == 7
    assert np.isnan(shares).all()
