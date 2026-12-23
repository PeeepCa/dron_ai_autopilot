import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.sim.rotorpy_link import DT
from autopilot.sim.sensors import Sensors
from autopilot.types import ExactState, Observation

GYRO = np.array([0.3, -0.2, 0.1])
ACCEL = np.array([1.0, -2.0, -9.0])


def observation(step, attitude=(1.0, 0.0, 0.0, 0.0)):
    return Observation(
        time=step * DT,
        gyro=GYRO.copy(),
        accel=ACCEL.copy(),
        attitude=np.array(attitude),
        exact=ExactState(np.array([1.0, 2.0, -3.0]), np.zeros(3)),
    )


def fly(seed, steps, frame_every=4):
    """Outputs for one call per physics step; a frame's pixels hold its step."""
    sensors = Sensors(seed)
    out = []
    for step in range(steps):
        frame = None
        if step % frame_every == 0:
            frame = np.full((360, 640, 3), step % 251, np.uint8)
        out.append(sensors.observe(observation(step), frame))
    return out


def imu_errors(out):
    accel = np.array([o.accel for o in out]) - ACCEL
    gyro = np.array([o.gyro for o in out]) - GYRO
    return accel, gyro


def clean(accel_errors):
    """Samples that are not corrupt: 2 m/s^2 is beyond 0.2 plus 6 noise sigma."""
    return accel_errors[(np.abs(accel_errors) < 2).all(axis=1)]


def attitude_error(out, true):
    wxyz_to_xyzw = [1, 2, 3, 0]
    got = Rotation.from_quat(out.attitude[wxyz_to_xyzw])
    return (got * Rotation.from_quat(np.array(true)[wxyz_to_xyzw]).inv()).as_rotvec()


def test_exact_is_never_passed_on_and_time_is_kept():
    for step, out in enumerate(fly(0, 2000)):
        assert out.exact is None
        assert out.time == step * DT


def test_the_seed_decides_everything():
    first, again, other = fly(3, 1000), fly(3, 1000), fly(4, 1000)
    for name in ("accel", "gyro", "attitude"):
        values = [np.array([getattr(o, name) for o in run]) for run in (first, again)]
        np.testing.assert_array_equal(*values)
        assert not np.array_equal(values[0], [getattr(o, name) for o in other])
    times = np.arange(0, 25, DT)
    hidden = [[Sensors(s).gates_hidden(t) for t in times] for s in (3, 3)]
    assert hidden[0] == hidden[1]


def test_imu_noise_and_corrupt_samples():
    accel, gyro = imu_errors(fly(1, 20_000))
    nan = np.isnan(accel).any(axis=1)
    wild = (np.abs(accel) >= 2).any(axis=1)
    assert 0.005 <= (nan | wild).mean() <= 0.015
    assert nan.any() and wild.any()
    assert np.abs(accel[wild & ~nan] + ACCEL).max() <= 150
    np.testing.assert_allclose(clean(accel).std(axis=0), 0.3, rtol=0.05)
    np.testing.assert_allclose(gyro.std(axis=0), 0.02, rtol=0.05)


def test_constant_imu_errors_are_within_their_size():
    accel_bias, gyro_bias = [], []
    for seed in range(20):
        accel, gyro = imu_errors(fly(seed, 2000))
        accel_bias.append(clean(accel).mean(axis=0))
        gyro_bias.append(gyro.mean(axis=0))
    # the margins are over 4 sigma of a mean of 2000 noise samples
    assert 0.1 < np.abs(accel_bias).max() <= 0.2 + 0.03
    assert 0.005 < np.abs(gyro_bias).max() <= 0.01 + 0.002


def test_attitude_error_is_constant_and_at_most_half_a_degree_per_axis():
    tilted = Rotation.from_euler("ZYX", [2.0, 0.4, -0.3]).as_quat()[[3, 0, 1, 2]]
    level = (1.0, 0.0, 0.0, 0.0)
    errors = []
    for seed in range(20):
        sensors = Sensors(seed)
        first, later, turned = (
            attitude_error(sensors.observe(observation(step, q), None), q)
            for step, q in ((0, level), (500, level), (501, tilted))
        )
        np.testing.assert_allclose(later, first, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(turned), np.linalg.norm(first))
        errors.append(np.degrees(first))
    assert 0.25 < np.abs(errors).max() <= 0.51


def test_images_arrive_8_physics_steps_late_with_their_own_time():
    for every in (4, 3):
        for step, out in enumerate(fly(0, 200, every)):
            if step < 8:
                assert out.frame is None and out.frame_time is None
                continue
            drawn = (step - 8) // every * every
            assert out.frame_time == drawn * DT
            assert out.frame.shape == (360, 640, 3)
            assert (out.frame == drawn % 251).all()


def test_gates_are_hidden_for_one_second_between_3_and_20_s_in():
    times = np.arange(30 * 120) * DT
    starts = []
    for seed in range(30):
        sensors = Sensors(seed)
        hidden = np.flatnonzero([sensors.gates_hidden(t) for t in times])
        assert 119 <= len(hidden) <= 121
        assert hidden[-1] - hidden[0] == len(hidden) - 1
        starts.append(times[hidden[0]])
    assert 3 <= min(starts) < 8
    assert 15 < max(starts) <= 20 + DT
