import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot.sim.motor_link import DT, MotorLink
from autopilot.sim.rotorpy_link import RotorpyLink
from autopilot.sim.sensors import ACCEL_BIAS, ACCEL_NOISE, GYRO_BIAS, GYRO_NOISE

G = 9.81
START = np.array([3.0, -4.0, -2.0])
# share of the largest rotor speed: thrust/weight is 4, so 0.5 holds the drone
BELOW, ABOVE = 0.49, 0.52
CLIMB = 0.55
AT_REST = [0.0, 0.0, -G]


def link(yaw=0.0, **kwargs):
    return MotorLink(START, yaw, **kwargs)


def run(sim, steps, motors):
    for _ in range(steps):
        obs = sim.step(np.array(motors, dtype=float))
    return obs


def to_ned(obs):
    w, x, y, z = obs.attitude
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def assert_on_stand(sim, obs, yaw):
    assert not sim.flying
    np.testing.assert_allclose(obs.exact.position, START, atol=1e-9)
    np.testing.assert_allclose(obs.exact.velocity, 0, atol=1e-9)
    np.testing.assert_allclose(obs.gyro, 0, atol=1e-9)
    np.testing.assert_allclose(obs.accel, AT_REST, atol=1e-6)
    expected = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    assert abs(np.dot(obs.attitude, expected)) == pytest.approx(1)


def test_is_a_rotorpy_link_at_400_hz():
    assert DT == pytest.approx(1 / 400)
    assert issubclass(MotorLink, RotorpyLink)


@pytest.mark.parametrize("yaw", [0.0, -2.5])
def test_starts_at_rest_on_the_stand(yaw):
    sim = link(yaw)
    obs = sim.observe()
    assert obs.time == 0.0
    assert_on_stand(sim, obs, yaw)


def test_step_advances_one_dt_and_observe_repeats_it():
    sim = link()
    for k in range(1, 4):
        obs = sim.step(np.full(4, CLIMB))
        assert obs.time == pytest.approx(k * DT)
        assert sim.observe().time == obs.time
        np.testing.assert_array_equal(sim.observe().exact.position, obs.exact.position)


def test_rotors_start_at_rest_so_thrust_takes_time_to_build():
    sim = link()
    obs = sim.step(np.ones(4))
    assert_on_stand(sim, obs, 0.0)
    run(sim, 20, [1.0] * 4)
    assert sim.flying


@pytest.mark.parametrize("motors", [[0.0] * 4, [BELOW] * 4, [0.9, 0.0, 0.0, 0.0]])
def test_does_not_move_below_hover_thrust(motors):
    sim = link(1.0)
    assert_on_stand(sim, run(sim, 200, motors), 1.0)


def test_lifts_off_above_hover_thrust():
    sim = link(1.0)
    obs = run(sim, 200, [ABOVE] * 4)
    assert sim.flying
    assert obs.exact.position[2] < START[2] - 0.05
    assert obs.exact.velocity[2] < -0.3
    np.testing.assert_allclose(obs.exact.position[:2], START[:2], atol=0.01)


def test_thrust_goes_with_the_square_of_the_motor_fraction():
    obs = run(link(), 16, [0.7] * 4)
    assert obs.accel[2] == pytest.approx(-4 * 0.7**2 * G, rel=0.04)


def test_motor_fractions_are_limited_to_0_and_1():
    wild = run(link(), 40, [1.5, 1.5, 1.5, 1.5])
    full = run(link(), 40, [1.0] * 4)
    np.testing.assert_allclose(wild.accel, full.accel)


@pytest.mark.parametrize(
    "factors, motors, flies",
    [
        ((1.1, 1.0, 1.0), 0.51, False),
        ((1.1, 1.0, 1.0), 0.54, True),
        ((1.0, 1.1, 1.0), 0.49, True),
        ((1.0, 0.9, 1.0), 0.51, False),
    ],
)
def test_mass_and_thrust_factors_move_the_lift_off_point(factors, motors, flies):
    sim = link(factors=factors)
    run(sim, 100, [motors] * 4)
    assert sim.flying == flies


def test_seed_draws_the_same_drone_as_the_other_races():
    ours, theirs = link(seed=7), RotorpyLink(START, 0.0, seed=7)
    for name in ("mass_factor", "thrust_factor", "drag_factor"):
        assert getattr(ours, name) == getattr(theirs, name)


def differential(front_left, front_right, rear_right, rear_left):
    """Climb, then 0.1 s with each motor raised (+1) or lowered (-1)."""
    sim = link(0.7)
    run(sim, 100, [CLIMB] * 4)
    signs = np.array([front_left, front_right, rear_right, rear_left])
    return run(sim, 40, CLIMB + 0.04 * signs)


def test_more_thrust_on_the_left_motors_rolls_right():
    obs = differential(1, -1, -1, 1)
    assert obs.gyro[0] > 0.5
    assert to_ned(obs)[2, 1] > 0.02  # right side down
    np.testing.assert_allclose(obs.gyro[1:], 0, atol=0.05)


def test_more_thrust_on_the_rear_motors_pitches_the_nose_down():
    obs = differential(-1, -1, 1, 1)
    assert obs.gyro[1] < -0.5
    assert to_ned(obs)[2, 0] > 0.02  # nose down
    np.testing.assert_allclose(obs.gyro[[0, 2]], 0, atol=0.05)


@pytest.mark.parametrize("sign", [1, -1])
def test_front_right_and_rear_left_motors_turn_the_drone_right(sign):
    obs = differential(-sign, sign, -sign, sign)
    assert sign * obs.gyro[2] > 0.1
    np.testing.assert_allclose(obs.gyro[:2], 0, atol=0.05)


def test_sensors_without_errors_read_the_truth():
    sim = link()
    for motors, steps in (([0.0] * 4, 1), ([0.6, 0.55, 0.55, 0.55], 60)):
        obs = run(sim, steps, motors)
        gyro, accel = sim.sensors()
        np.testing.assert_allclose(gyro, obs.gyro, atol=1e-9)
        np.testing.assert_allclose(accel, obs.accel, atol=1e-9)


def stand_errors(steps=1000, **kwargs):
    """(steps, 6): gyro then accel errors while standing still."""
    sim = link(**kwargs)
    errors = []
    for _ in range(steps):
        sim.step(np.zeros(4))
        gyro, accel = sim.sensors()
        errors.append(np.concatenate([gyro, accel - AT_REST]))
    return np.array(errors)


def test_sensors_add_a_constant_error_and_noise_without_corrupt_samples():
    errors = stand_errors(sensor_seed=3)
    bias, noise = errors.mean(axis=0), errors.std(axis=0)
    assert (np.abs(bias[:3]) < GYRO_BIAS + 4 * GYRO_NOISE / 1000**0.5).all()
    assert (np.abs(bias[3:]) < ACCEL_BIAS + 4 * ACCEL_NOISE / 1000**0.5).all()
    np.testing.assert_allclose(noise[:3], GYRO_NOISE, rtol=0.15)
    np.testing.assert_allclose(noise[3:], ACCEL_NOISE, rtol=0.15)
    assert (np.abs(errors - bias) < 6 * noise).all()


def test_sensor_errors_follow_from_the_sensor_seed_alone():
    first = stand_errors(300, sensor_seed=3, seed=1)
    np.testing.assert_array_equal(first, stand_errors(300, sensor_seed=3, seed=2))
    other = stand_errors(300, sensor_seed=4, seed=1)
    assert np.abs(first.mean(axis=0) - other.mean(axis=0)).max() > 0.02


def test_observations_stay_exact_with_sensor_errors():
    sim = link(sensor_seed=3)
    obs = run(sim, 1, [0.0] * 4)
    sim.sensors()
    assert_on_stand(sim, obs, 0.0)


def test_flies_faster_than_real_time():
    sim = link(sensor_seed=0)
    run(sim, 40, [CLIMB] * 4)
    start = time.perf_counter()
    for _ in range(400):
        sim.step(np.full(4, 0.5))
        sim.sensors()
    assert time.perf_counter() - start < 400 * DT
