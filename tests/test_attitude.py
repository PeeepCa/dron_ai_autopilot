import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.fc.attitude import GyroAttitude

GYRO_ERROR = np.array([0.01, -0.01, 0.01])  # rad/s
GYRO_NOISE = 0.02  # rad/s
ACCEL_NOISE = 0.3  # m/s^2
UP = np.array([0.0, 0.0, -9.81])
DT = 1 / 400


def rotation(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1))


def degrees_between(quaternion, truth):
    return np.degrees((rotation(quaternion).inv() * truth).magnitude())


def tilted(roll, pitch):
    """Heading 0, angles in degrees."""
    return Rotation.from_euler("ZYX", [0, pitch, roll], degrees=True)


def turn_rates(time):
    """Made-up race turns: quick rolls and pitches, turns both ways."""
    return np.array(
        [
            1.5 * np.sin(2.1 * time),
            1.2 * np.sin(1.7 * time),
            0.8 * np.sin(0.4 * time) + 0.3,
        ]
    )


def stand_still(attitude, truth, rng, noise=1.0, seconds=20):
    accel = truth.inv().apply(UP)
    for _ in range(round(seconds / DT)):
        attitude.rest(
            GYRO_ERROR + noise * rng.normal(0, GYRO_NOISE, 3),
            accel + noise * rng.normal(0, ACCEL_NOISE, 3),
        )


def fly(attitude, truth, times, rng, noise=1.0):
    """Turn from `truth` at times[0]; yields each estimate with the truth."""
    time = times[0]
    for sample_time in times:
        while sample_time - time > 1e-9:
            step = min(DT / 2, sample_time - time)
            truth = truth * Rotation.from_rotvec(turn_rates(time + step / 2) * step)
            time += step
        gyro = turn_rates(time) + GYRO_ERROR + noise * rng.normal(0, GYRO_NOISE, 3)
        yield attitude.turn(sample_time, gyro), truth


def test_finds_tilted_start_with_heading_zero():
    truth = tilted(roll=5, pitch=-5)
    attitude = GyroAttitude()
    stand_still(attitude, truth, np.random.default_rng(0), seconds=2)

    start = attitude.turn(12.0, GYRO_ERROR)

    assert np.shape(start) == (4,)
    assert np.isclose(np.linalg.norm(start), 1)
    assert degrees_between(start, truth) < 0.5


def test_first_turn_returns_the_start_attitude_whatever_the_gyro_reads():
    attitude = GyroAttitude()
    stand_still(attitude, tilted(0, 0), np.random.default_rng(0), noise=0, seconds=1)

    start = attitude.turn(30.0, np.array([2.0, -2.0, 2.0]))

    assert degrees_between(start, Rotation.identity()) < 1e-3


def test_gyro_error_is_the_mean_gyro_at_rest():
    attitude = GyroAttitude()
    gyros = np.random.default_rng(1).normal(GYRO_ERROR, GYRO_NOISE, (100, 3))
    for gyro in gyros:
        attitude.rest(gyro, UP)

    assert np.shape(attitude.gyro_error) == (3,)
    np.testing.assert_allclose(attitude.gyro_error, gyros.mean(axis=0), atol=1e-12)


def test_small_error_after_40_s_of_race_turns():
    rng = np.random.default_rng(0)
    start = tilted(roll=2, pitch=-3)
    attitude = GyroAttitude()
    stand_still(attitude, start, rng)
    times = 25.0 + DT * np.arange(round(40 / DT) + 1)

    errors = [degrees_between(*pair) for pair in fly(attitude, start, times, rng)]

    assert max(errors) < 1.5


def test_uneven_sample_times():
    rng = np.random.default_rng(0)
    start = tilted(roll=0, pitch=0)
    attitude = GyroAttitude()
    stand_still(attitude, start, rng, noise=0, seconds=1)
    times = 3.0 + np.cumsum(rng.uniform(0.002, 0.03, 700))

    errors = [
        degrees_between(*pair) for pair in fly(attitude, start, times, rng, noise=0)
    ]

    assert max(errors) < 2.5  # a fixed time step is off by over 10
