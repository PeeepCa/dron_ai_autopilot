import numpy as np
import pytest
from rotorpy.vehicles.hummingbird_params import quad_params
from scipy.spatial.transform import Rotation

from autopilot.sim.rotorpy_link import DT, MAX_THRUST_TO_WEIGHT, RotorpyLink
from autopilot.types import Command

G = 9.81
HOVER = 0.25
START = np.array([3.0, -4.0, -20.0])


def link(yaw=0.0, **kwargs):
    return RotorpyLink(START, yaw, **kwargs)


def fly(sim, steps, thrust=HOVER, rates=(0.0, 0.0, 0.0)):
    for _ in range(steps):
        obs = sim.step(Command(thrust, rates))
    return obs


def to_ned(obs):
    """Body to NED rotation matrix from the [w, x, y, z] attitude."""
    w, x, y, z = obs.attitude
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def test_constants():
    assert DT == pytest.approx(1 / 120)
    assert MAX_THRUST_TO_WEIGHT == 4.0


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2, -2.5])
def test_starts_at_rest_level_at_the_ned_position_and_yaw(yaw):
    obs = link(yaw).observe()
    assert obs.time == 0.0
    np.testing.assert_allclose(obs.exact.position, START, atol=1e-9)
    np.testing.assert_allclose(obs.exact.velocity, 0, atol=1e-9)
    expected = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    assert abs(np.dot(obs.attitude, expected)) == pytest.approx(1)
    np.testing.assert_allclose(obs.gyro, 0, atol=1e-9)
    np.testing.assert_allclose(obs.accel, [0, 0, -G], atol=0.05)


def test_step_advances_one_dt_and_observe_repeats_it():
    sim = link()
    for k in range(1, 4):
        obs = sim.step(Command(HOVER, (0.0, 0.0, 0.0)))
        assert obs.time == pytest.approx(k * DT)
        assert sim.observe().time == obs.time
        np.testing.assert_array_equal(sim.observe().exact.position, obs.exact.position)


def test_level_hover_stays_put():
    obs = fly(link(1.0), 120)
    np.testing.assert_allclose(obs.accel, [0, 0, -G], atol=0.05)
    np.testing.assert_allclose(obs.exact.position, START, atol=0.02)
    np.testing.assert_allclose(obs.exact.velocity, 0, atol=0.02)


@pytest.mark.parametrize("start_rate", [0.0, 1e-15])
def test_zero_thrust_falls_and_reads_no_specific_force(start_rate):
    sim = link()
    sim.state["w"] = np.array([start_rate, 0.0, 0.0])
    obs = fly(sim, 60, thrust=0.0)
    assert obs.exact.position[2] > START[2] + 0.8
    assert obs.exact.velocity[2] > 3.5
    # What is left is air drag. At zero thrust RotorPy's rate loop turns a
    # rounding-size rate error into rotor speed through a square root, so some
    # starts and machines keep two rotors slowly turning (0.07 m/s^2 more).
    drag = quad_params["c_Dz"] * obs.exact.velocity[2] ** 2 / quad_params["mass"]
    np.testing.assert_allclose(obs.accel, [0, 0, -drag], atol=0.1)


def test_thrust_is_linear_in_the_command():
    obs = fly(link(), 4, thrust=0.5)
    assert obs.accel[2] == pytest.approx(-0.5 * MAX_THRUST_TO_WEIGHT * G, rel=0.04)


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
def test_positive_pitch_rate_raises_the_nose(yaw):
    obs = fly(link(yaw), 24, rates=(0.0, 1.0, 0.0))
    assert to_ned(obs)[2, 0] < -0.1
    assert obs.gyro[1] == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
def test_positive_roll_rate_lowers_the_right_side(yaw):
    obs = fly(link(yaw), 24, rates=(1.0, 0.0, 0.0))
    assert to_ned(obs)[2, 1] > 0.1
    assert obs.gyro[0] == pytest.approx(1.0, abs=0.1)


def test_positive_yaw_rate_turns_right():
    obs = fly(link(), 24, rates=(0.0, 0.0, 1.0))
    assert to_ned(obs)[1, 0] > 0.1  # the nose swings from north towards east
    assert obs.gyro[2] == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("yaw, ahead", [(0.0, [1, 0]), (np.pi / 2, [0, 1])])
def test_nose_down_accelerates_the_way_the_drone_faces(yaw, ahead):
    sim = link(yaw)
    fly(sim, 24, rates=(0.0, -1.0, 0.0))
    obs = fly(sim, 60)
    north_east = obs.exact.velocity[:2]
    assert north_east @ ahead > 0.5
    assert abs(north_east @ ahead[::-1]) < 0.1


def test_accelerometer_is_specific_force_matching_the_motion():
    sim = link(0.7)
    observations = [
        sim.step(Command(0.35, (0.8, -0.6, 0.3))) for _ in range(90)
    ]
    for before, after in zip(observations[3:], observations[4:]):
        measured = (after.exact.velocity - before.exact.velocity) / DT
        from_imu = [to_ned(o) @ o.accel + [0, 0, G] for o in (before, after)]
        np.testing.assert_allclose(measured, np.mean(from_imu, axis=0), atol=0.15)
        np.testing.assert_allclose(
            (after.exact.position - before.exact.position) / DT,
            (after.exact.velocity + before.exact.velocity) / 2,
            atol=0.02,
        )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_body_rate_of_3_rad_s_is_90_percent_reached_in_100_ms(axis):
    rates = [0.0, 0.0, 0.0]
    rates[axis] = 3.0
    obs = fly(link(), round(0.1 / DT), rates=tuple(rates))
    assert 2.7 <= obs.gyro[axis] <= 3.3


def test_thrust_factor_scales_the_thrust():
    obs = fly(link(factors=(1.0, 1.1, 1.0)), 6)
    assert obs.accel[2] == pytest.approx(-1.1 * G, rel=0.01)


def test_thrust_factor_also_raises_the_maximum_thrust():
    obs = fly(link(factors=(1.0, 1.1, 1.0)), 3, thrust=1.0)
    full = MAX_THRUST_TO_WEIGHT * G
    assert 1.04 * full < -obs.accel[2] < 1.11 * full


def test_mass_factor_scales_the_mass():
    obs = fly(link(factors=(1.1, 1.0, 1.0)), 6)
    assert obs.accel[2] == pytest.approx(-G / 1.1, rel=0.01)


def test_drag_factor_slows_the_drone():
    low, high = (
        -fly(link(factors=(1.0, 1.0, drag)), 120, thrust=0.5).exact.velocity[2]
        for drag in (0.9, 1.1)
    )
    assert high < low - 0.02


def factors_of(sim):
    return (sim.mass_factor, sim.thrust_factor, sim.drag_factor)


def test_without_a_seed_the_drone_is_nominal():
    assert factors_of(link()) == (1.0, 1.0, 1.0)


def test_seeded_factors_are_repeatable_varied_and_within_10_percent():
    drawn = np.array([factors_of(link(seed=seed)) for seed in range(50)])
    assert factors_of(link(seed=7)) == tuple(drawn[7])
    assert (np.abs(drawn - 1) <= 0.1).all()
    assert (drawn.min(axis=0) < 0.95).all()
    assert (drawn.max(axis=0) > 1.05).all()


def test_seeded_factors_are_the_ones_flown():
    seeded = link(seed=3)
    explicit = link(factors=factors_of(seeded))
    np.testing.assert_allclose(
        fly(seeded, 30, thrust=0.5).exact.velocity,
        fly(explicit, 30, thrust=0.5).exact.velocity,
    )


def test_exact_state_can_be_left_out():
    sim = link(exact=False)
    assert sim.observe().exact is None
    assert fly(sim, 2).exact is None
