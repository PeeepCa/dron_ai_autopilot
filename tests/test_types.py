from dataclasses import FrozenInstanceError
from typing import get_args, get_type_hints

import numpy as np
import pytest

from autopilot.types import Autopilot, Command, ExactState, Observation

GYRO = np.array([0.1, 0.2, 0.3])
ACCEL = np.array([0.0, 0.0, -9.81])
ATTITUDE = np.array([1.0, 0.0, 0.0, 0.0])


def test_observation_without_camera_or_exact_state():
    obs = Observation(1.5, GYRO, ACCEL, ATTITUDE)
    assert obs.time == 1.5
    assert obs.gyro is GYRO
    assert obs.accel is ACCEL
    assert obs.attitude is ATTITUDE
    assert obs.frame is None
    assert obs.frame_time is None
    assert obs.exact is None


def test_observation_with_camera_and_exact_state():
    frame = np.zeros((360, 640, 3), np.uint8)
    exact = ExactState(position=np.array([1.0, 2.0, -3.0]), velocity=np.zeros(3))
    obs = Observation(
        time=2.0, gyro=GYRO, accel=ACCEL, attitude=ATTITUDE,
        frame=frame, frame_time=1.97, exact=exact,
    )
    assert obs.frame is frame
    assert obs.frame_time == 1.97
    assert obs.exact is exact
    np.testing.assert_array_equal(exact.position, [1.0, 2.0, -3.0])
    np.testing.assert_array_equal(exact.velocity, [0.0, 0.0, 0.0])


def test_an_observation_may_have_no_attitude():
    assert Observation(1.5, GYRO, ACCEL, None).attitude is None
    assert set(get_args(get_type_hints(Observation)["attitude"])) == {np.ndarray, type(None)}


@pytest.mark.parametrize("thrust", [0.0, 0.25, 1.0])
def test_command_accepts_valid_values(thrust):
    command = Command(thrust, (1.0, -2.0, 0.5))
    assert command.thrust == thrust
    np.testing.assert_array_equal(command.body_rates, [1.0, -2.0, 0.5])


@pytest.mark.parametrize("thrust", [-0.01, 1.01, np.nan, np.inf, -np.inf])
def test_command_rejects_bad_thrust(thrust):
    with pytest.raises(ValueError):
        Command(thrust, (0.0, 0.0, 0.0))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_command_rejects_non_finite_body_rate(axis, bad):
    rates = [0.0, 0.0, 0.0]
    rates[axis] = bad
    with pytest.raises(ValueError):
        Command(0.5, tuple(rates))


@pytest.mark.parametrize(
    "make, field",
    [
        (lambda: ExactState(np.zeros(3), np.zeros(3)), "position"),
        (lambda: Observation(0.0, GYRO, ACCEL, ATTITUDE), "time"),
        (lambda: Command(0.5, (0.0, 0.0, 0.0)), "thrust"),
    ],
    ids=["ExactState", "Observation", "Command"],
)
def test_contract_is_frozen(make, field):
    with pytest.raises(FrozenInstanceError):
        setattr(make(), field, 0.0)


def test_autopilot_is_a_protocol_with_step():
    assert callable(Autopilot.step)
    with pytest.raises(TypeError):
        Autopilot()
