import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autopilot import camera
from autopilot.course import OPENING, Gate
from autopilot.estimator import Estimator

DT = 1 / 120
EVERY = 4  # samples per image, 30 Hz
LATE = 8  # samples from image to sightings, 67 ms
GRAVITY = np.array([0.0, 0.0, 9.81])
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
SPEED, RAMP = 2.0, 3.0


def path(time, ramp=RAMP):
    """Position, velocity and acceleration of a smooth weaving flight from rest."""
    if time < ramp:
        w = np.pi / ramp
        n = SPEED / 2 * (time - np.sin(w * time) / w)
        dn = SPEED / 2 * (1 - np.cos(w * time))
        ddn = SPEED / 2 * w * np.sin(w * time)
    else:
        n, dn, ddn = SPEED * (time - ramp / 2), SPEED, 0.0
    position, slope, bend = [n], [1.0], [0.0]
    for amplitude, length in ((2.0, 30.0), (0.5, 25.0)):
        k = 2 * np.pi / length
        position.append(amplitude * np.sin(k * n))
        slope.append(amplitude * k * np.cos(k * n))
        bend.append(-amplitude * k * k * np.sin(k * n))
    position, slope, bend = map(np.array, (position, slope, bend))
    return position, slope * dn, bend * dn**2 + slope * ddn


def attitude_of(velocity_direction, force):
    """Body to NED rotation of a multirotor with this specific force and heading."""
    down = -force / np.linalg.norm(force)
    right = np.cross(down, (*velocity_direction[:2], 0.0))
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((np.cross(right, down), right, down)))


def course():
    gates = []
    for along in np.arange(8.0, 75.0, 7.0):
        position, direction, _ = path(along / SPEED + RAMP / 2)
        gates.append(Gate(position - (0.0, 0.0, 0.7), np.arctan2(direction[1], direction[0])))
    return gates


def view(gate, position, attitude):
    """True if all of the gate's inner corners are in the image, False if 2 or 3, else None."""
    pixels, depth = camera.project(gate.corners(OPENING), position, attitude)
    inside = (depth > 0) & (pixels > 0).all(axis=1) & (pixels < (camera.WIDTH, camera.HEIGHT)).all(axis=1)
    distance = np.linalg.norm(gate.center - position)
    if inside.sum() == 4 and distance < 25:
        return True
    if inside.sum() >= 2 and distance < 14:
        return False
    return None


def fly(estimator, seed, seconds=20.0, tilted=True, corrupt=0.0, blind=(0.0, 0.0), extra=None):
    """Fly the path with the spec's sensor errors; returns the accelerometer error.

    extra(image time, sightings) may change the sightings of an image.
    """
    rng = np.random.default_rng(seed)
    bad = np.random.default_rng([seed, 1])
    bias = rng.uniform(-0.2, 0.2, 3)
    error = Rotation.from_rotvec(np.radians(rng.uniform(-0.5, 0.5, 3)) * tilted)
    gates = course()
    images = []
    for step in range(int(round(seconds / DT)) + 1):
        time = step * DT
        position, velocity, acceleration = path(time)
        direction = velocity if time > 0 else path(0.01)[1]
        force = acceleration - GRAVITY
        rotation = attitude_of(direction, force)
        accel = rotation.inv().apply(force) + bias + rng.normal(0, 0.3, 3)
        if bad.random() < corrupt:
            accel = bad.uniform(-150, 150, 3) if bad.random() < 0.5 else accel * np.nan
        estimator.sense(time, accel, np.roll((error * rotation).as_quat(), 1))
        if step % EVERY == 0:
            true_attitude = np.roll(rotation.as_quat(), 1)
            sightings = []
            for gate in gates:
                full = view(gate, position, true_attitude)
                if full is None:
                    continue
                offset = error.apply(gate.center - position)
                distance = np.linalg.norm(offset)
                sight = offset / distance
                noise = rng.normal(0, 0.5 * (0.02 + 0.012 * distance), 3)
                noise += sight * rng.normal(0, 0.5 * (0.03 + 0.004 * distance**2))
                sightings.append((offset + noise, gate.yaw + rng.normal(0, 0.05), full))
            if blind[0] <= time < blind[1]:
                sightings = []
            images.append((time, sightings))
        if step >= LATE and (step - LATE) % EVERY == 0:
            frame_time, sightings = images.pop(0)
            if extra:
                sightings = extra(frame_time, sightings)
            estimator.see(frame_time, sightings)
    return bias


def errors(estimator, time=20.0):
    position, velocity = estimator.now()
    truth = path(time)
    return np.linalg.norm(position - truth[0]), np.linalg.norm(velocity - truth[1])


class Hover:
    """A level drone at rest at zero, facing north, with a perfect accelerometer."""

    def __init__(self, *layout, **options):
        if layout:
            options["layout"] = layout
        self.estimator = Estimator(**options)
        self.step = 0

    def images(self, count, *gates, full=True):
        """Show gates, each a NED centre facing north, in `count` images."""
        for _ in range(count):
            for _ in range(EVERY):
                self.estimator.sense(self.step * DT, -GRAVITY, LEVEL)
                self.step += 1
            sightings = [(np.array(gate, float), 0.0, full) for gate in gates]
            self.estimator.see((self.step - 1) * DT, sightings)

    def near(self, center, within=0.3):
        return [g for g in self.estimator.gates if np.linalg.norm(g.center - center) < within]

    def off(self, index, center):
        """How far gate `index`, as seen from the drone, is from `center`."""
        return np.linalg.norm(self.estimator.gates[index].center - self.estimator.now()[0] - center)


REAL = (10.0, -3.0, -1.5)
OTHER = (8.0, 2.0, -1.5)


def test_starts_at_zero_and_replaces_corrupt_samples():
    estimator = Estimator()
    for step in range(120):
        accel = -GRAVITY
        if step == 30:
            accel = np.full(3, np.nan)
        if step == 60:
            accel = np.array([150.0, -150.0, 150.0])
        estimator.sense(step * DT, accel, LEVEL)
    position, velocity = estimator.now()
    assert np.allclose(position, 0, atol=1e-6) and np.allclose(velocity, 0, atol=1e-6)
    assert np.allclose(estimator.accel_error, 0)
    assert list(estimator.gates) == []


def test_attitude_at_gives_the_newest_sample_not_after_the_frame():
    estimator = Estimator()
    turns = [np.roll(Rotation.from_euler("z", 0.01 * k).as_quat(), 1) for k in range(20)]
    for step, attitude in enumerate(turns):
        estimator.sense(step * DT, -GRAVITY, attitude)
    assert np.allclose(estimator.attitude_at(8 * DT), turns[8])
    assert np.allclose(estimator.attitude_at(8.5 * DT), turns[8])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_position_and_velocity_with_late_sightings(seed):
    estimator = Estimator()
    fly(estimator, seed)
    position, velocity = errors(estimator)
    assert position < 0.5 and velocity < 0.2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_corrupt_samples_and_a_second_without_sightings(seed):
    estimator = Estimator()
    fly(estimator, seed, corrupt=0.01, blind=(10.0, 11.0))
    position, velocity = errors(estimator)
    assert position < 0.5 and velocity < 0.2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_finds_the_accelerometer_error(seed):
    estimator = Estimator()
    bias = fly(estimator, seed, tilted=False)
    assert np.abs(estimator.accel_error - bias).max() < 0.1


def test_one_sighting_10_m_off_changes_nothing():
    def spoil(frame_time, sightings):
        if abs(frame_time - 10.0) < DT / 2:
            offset, yaw, full = sightings[0]
            return sightings + [(offset + (0.0, 10.0, 0.0), yaw, full)]
        return sightings

    clean, spoiled = Estimator(), Estimator()
    fly(clean, 0, seconds=12.0)
    fly(spoiled, 0, seconds=12.0, extra=spoil)
    assert np.allclose(spoiled.now()[0], clean.now()[0], atol=0.01)
    assert np.allclose(spoiled.now()[1], clean.now()[1], atol=0.01)
    assert len(spoiled.gates) == len(clean.gates)
    for a, b in zip(spoiled.gates, clean.gates):
        assert np.allclose(a.center, b.center, atol=0.01) and a.seen == b.seen


@pytest.mark.parametrize("second", [(10.0, 3.0, -1.5), (16.0, -3.0, -1.5)])
def test_two_gates_6_m_apart_are_kept_apart(second):
    hover = Hover()
    hover.images(30, REAL, second)
    assert len(hover.estimator.gates) == 2
    for center in (REAL, second):
        (gate,) = hover.near(center)
        assert gate.seen == 30 and gate.passed is False
        assert gate.last_seen == pytest.approx((hover.step - 1) * DT)
        assert gate.yaw == pytest.approx(0.0, abs=0.05)


def test_a_gate_missing_from_view_is_forgotten():
    hover = Hover()
    hover.images(12, REAL, OTHER)
    (real,), (false,) = hover.near(REAL), hover.near(OTHER)
    hover.images(8, REAL)
    assert list(hover.estimator.gates) == [real]


@pytest.mark.parametrize("full", [True, False])
def test_a_false_gate_elsewhere_does_not_make_a_well_known_one_forgotten(full):
    # Playroom 1 and 1001: with all gates hidden, only false ones were sighted.
    hover = Hover()
    hover.images(20, REAL)
    (real,) = hover.estimator.gates
    hover.images(10, OTHER, full=full)
    assert real in hover.estimator.gates


def test_a_gate_seen_a_few_times_is_forgotten_after_a_second():
    far = (20.0, 4.0, -3.0)
    hover = Hover()
    hover.images(3, REAL, far)
    hover.images(20, REAL)
    assert len(hover.near(far)) == 1
    hover.images(20, REAL)
    assert len(hover.estimator.gates) == 1 and len(hover.near(REAL)) == 1


def test_a_passed_gate_is_not_forgotten():
    hover = Hover()
    hover.images(8, REAL, OTHER)
    (passed,) = hover.near(OTHER)
    passed.passed = True
    center = passed.center.copy()
    hover.images(60, REAL)
    assert passed in hover.estimator.gates
    assert np.allclose(passed.center, center, atol=0.1)


@pytest.mark.parametrize("far, distance", [(False, 30.0), (True, 41.0)])
def test_far_and_partly_seen_sightings_make_no_gate(far, distance):
    hover = Hover(far=far)
    hover.images(3, (distance, 0.0, -4.0))
    hover.images(3, (16.0, 0.0, -2.0), full=False)
    assert list(hover.estimator.gates) == []
    hover.images(3, (10.0, 0.0, -1.5), full=False)
    assert len(hover.estimator.gates) == 1


@pytest.mark.parametrize("count, full", [(5, True), (30, False)])
def test_an_unproven_gate_does_not_move_the_drone(count, full):
    hover = Hover()
    hover.images(count, OTHER, full=full)
    hover.images(4, (8.0, 2.15, -1.5), full=full)
    assert np.allclose(hover.estimator.now()[0], 0, atol=1e-6)


def test_three_disagreeing_sightings_in_a_row_move_a_gate():
    moved = (8.0, 3.5, -1.5)
    hover = Hover()
    hover.images(20, OTHER)
    (gate,) = hover.estimator.gates
    hover.images(2, moved)
    assert list(hover.near(OTHER)) == [gate]
    hover.images(1, moved)
    assert list(hover.estimator.gates) == [gate]
    assert np.allclose(gate.center, moved, atol=0.3)


def test_a_moved_gate_counts_its_nearest_distance_anew():
    moved = (8.0, 3.5, -1.5)
    hover = Hover()
    hover.images(20, OTHER)
    hover.images(3, moved)
    (gate,) = hover.estimator.gates
    assert gate.nearest == pytest.approx(np.linalg.norm(moved))


def test_disagreeing_sightings_do_not_move_a_passed_gate():
    hover = Hover()
    hover.images(20, OTHER)
    (gate,) = hover.estimator.gates
    gate.passed = True
    hover.images(4, (8.0, 3.5, -1.5))
    assert np.allclose(gate.center, OTHER, atol=0.3)


def test_a_wrong_first_direction_is_corrected():
    # Race 1012: a far gate's direction was seen mirrored at first, then right.
    hover = Hover()
    center = np.array([12.0, 0.0, -1.5])
    for yaw in [0.9] * 60 + [0.0] * 60:
        for _ in range(EVERY):
            hover.estimator.sense(hover.step * DT, -GRAVITY, LEVEL)
            hover.step += 1
        hover.estimator.see((hover.step - 1) * DT, [(center, yaw, True)])
    (gate,) = hover.estimator.gates
    assert gate.yaw == pytest.approx(0.0, abs=0.1)


def test_a_gate_hidden_behind_a_nearer_one_is_kept():
    # Race 1016: the next gate disappeared behind the frame of the nearer one.
    hover = Hover()
    nearer, behind = (4.0, 0.0, -1.0), (11.0, 3.0, -1.5)
    hover.images(20, nearer, behind)
    hover.images(20, nearer)
    assert len(hover.near(behind)) == 1


def test_an_old_copy_of_a_gate_is_forgotten():
    # Race 1093: two known gates came to within 1 m, and the drone flew to the one not seen any more.
    hover = Hover()
    old = np.array([8.0, 0.0, -1.5])
    hover.images(20, old)
    # Under 10 sightings, so that the new gate moves and not the drone's own position.
    for side in np.linspace(3.5, 1.0, 9):
        hover.images(1, old + (0.0, side, 0.0))
    hover.images(20, old + (0.0, 1.8, 0.0))
    (gate,) = hover.estimator.gates
    assert np.allclose(gate.center, old + (0.0, 1.8, 0.0), atol=0.5)


def test_a_barely_seen_false_gate_does_not_replace_a_proven_one():
    hover = Hover()
    target = np.array([2.0, 0.0, -0.5])
    hover.images(60, target)
    hover.images(10)
    for beyond in (3.3, 2.7, 2.4):
        hover.images(1, target + (beyond, 0.0, 0.0))
    assert len(hover.near(target)) == 1


# With a layout (T62): one entry of `gates` per entry of the layout, in its order.
MOVED = np.array([0.0, 0.5, 0.2])  # how far the real gates stand from the layout


def planned(center, yaw=0.0):
    return Gate(np.array(center, float), yaw)


def test_the_gates_of_a_layout_are_known_from_the_start():
    hover = Hover(planned(REAL), planned(OTHER, 1.0))
    assert len(hover.estimator.gates) == 2
    for gate, center, yaw in zip(hover.estimator.gates, (REAL, OTHER), (0.0, 1.0)):
        assert np.allclose(gate.center, center) and gate.yaw == pytest.approx(yaw)


def test_a_gate_of_a_layout_is_0_4_m_uncertain():
    # One sighting from 10 m, 0.4 m farther along the line of sight: its own error there is
    # 0.46 m, so a gate 0.4 m uncertain moves 0.43 of the way.
    hover = Hover(planned((10.0, 0.0, 0.0)))
    hover.images(1, (10.4, 0.0, 0.0))
    assert hover.off(0, (10.0, 0.0, 0.0)) == pytest.approx(0.17, abs=0.03)


@pytest.mark.parametrize("center", [(3.0, 0.5, -0.5), (6.0, -2.0, -1.0), (10.0, -3.0, -1.5)])
def test_a_gate_off_the_layout_is_found(center):
    hover = Hover(planned(center))
    hover.images(30, np.add(center, MOVED))
    assert len(hover.estimator.gates) == 1
    assert hover.off(0, np.add(center, MOVED)) < 0.2


@pytest.mark.parametrize("passed", [False, True])
def test_both_entries_of_a_gate_flown_twice_are_one_gate(passed):
    hover = Hover(planned(REAL), planned(OTHER), planned(REAL, np.pi))
    first, _, second = hover.estimator.gates
    first.passed = passed
    hover.images(30, np.add(REAL, MOVED))  # facing north, the second entry's back
    assert len(hover.estimator.gates) == 3
    assert np.allclose(first.center, second.center, atol=0.01)
    assert hover.off(2, np.add(REAL, MOVED)) < 0.2
    assert first.yaw == pytest.approx(0.0, abs=0.05)
    assert abs(second.yaw) == pytest.approx(np.pi, abs=0.05)


def test_two_gates_on_top_of_each_other_are_kept_apart():
    low, high = np.array([8.0, 1.0, -1.5]), np.array([8.0, 1.0, -4.2])
    hover = Hover(planned(low), planned(high, np.pi), planned(low, np.pi))
    hover.images(60, low + MOVED)  # the upper one is never in these images
    assert len(hover.estimator.gates) == 3
    assert hover.off(0, low + MOVED) < 0.2 and hover.off(2, low + MOVED) < 0.2
    hover.images(30, high + MOVED)
    for index, center in enumerate((low, high, low)):
        assert hover.off(index, center + MOVED) < 0.2


def test_a_layout_gets_no_other_gates():
    hover = Hover(planned(REAL), planned(OTHER))
    hover.images(20, (10.0, 8.0, -1.5), (5.0, -6.0, -1.0))
    assert len(hover.estimator.gates) == 2
    assert hover.off(0, REAL) < 0.05 and hover.off(1, OTHER) < 0.05


def test_disagreeing_sightings_do_not_move_a_gate_of_a_layout():
    hover = Hover(planned(OTHER))
    hover.images(20, OTHER)
    hover.images(20, np.add(OTHER, (0.0, 2.5, 0.0)))
    assert len(hover.estimator.gates) == 1 and hover.off(0, OTHER) < 0.2


def test_a_layout_is_not_forgotten():
    hidden = (9.0, 3.0, -1.5)  # in view, but missing from the images
    hover = Hover(planned(REAL), planned(hidden))
    gates = list(hover.estimator.gates)
    hover.images(300)
    hover.images(60, REAL)
    assert list(hover.estimator.gates) == gates
    assert hover.off(1, hidden) < 0.2


@pytest.mark.parametrize("turned", [np.pi, 1.0, -0.8])
def test_the_yaw_seen_from_behind_is_ignored(turned):
    hover = Hover(planned((3.0, 0.0, 0.0), turned))  # the sightings say 0
    hover.images(100, (3.0, 0.3, 0.0))
    (gate,) = hover.estimator.gates
    assert np.angle(np.exp(1j * (gate.yaw - turned))) == pytest.approx(0.0, abs=0.01)
    assert hover.off(0, (3.0, 0.3, 0.0)) < 0.2  # the place seen still counts


# Without an attitude (T68): the drone stands still, then flies the same path, setting off sharply.
STILL = 1.0  # s
START_YAW = float(np.arctan2(*path(0.01)[1][1::-1]))
GYRO_BIAS = np.array([0.008, -0.007, 0.006])  # rad/s


def quaternion(rotation):
    return np.roll(rotation.as_quat(), 1)


def turned(attitude):
    return Rotation.from_quat(np.roll(attitude, -1))


def tilt_off(attitude, rotation):
    """Degrees between the down directions, in body axes, of an attitude and the truth."""
    a, b = (r.inv().apply((0.0, 0.0, 1.0)) for r in (turned(attitude), rotation))
    return np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0)))


def truth(time):
    """Position, attitude and specific force in NED, `time` s after the start."""
    position, _, acceleration = path(max(0.0, time - STILL), ramp=1.0)
    velocity = path(max(0.01, time - STILL), ramp=1.0)[1]
    force = acceleration - GRAVITY
    return position, attitude_of(velocity, force), force


def fly_without_attitude(estimator, seed, seconds=21.0, standing_error=(0.0, 0.0, 0.0)):
    """Motion samples with sensor errors; gates are sighted with the attitude the estimator has."""
    rng = np.random.default_rng(seed)
    gates = course()
    images = []
    for step in range(int(round(seconds / DT)) + 1):
        time = step * DT
        position, rotation, force = truth(time)
        rates = (truth(time - DT / 2)[1].inv() * truth(time + DT / 2)[1]).as_rotvec() / DT
        accel = rotation.inv().apply(force) + rng.normal(0, 0.1, 3)
        if time < STILL:
            accel += standing_error
        estimator.sense(time, accel, None, rates + GYRO_BIAS + rng.normal(0, 0.02, 3))
        if step % EVERY == 0:
            sightings = []
            for gate in gates:
                full = view(gate, position, quaternion(rotation))
                if full is None:
                    continue
                offset = gate.center - position
                distance = np.linalg.norm(offset)
                noise = rng.normal(0, 0.5 * (0.02 + 0.012 * distance), 3)
                noise += offset / distance * rng.normal(0, 0.5 * (0.03 + 0.004 * distance**2))
                sightings.append((offset + noise, gate.yaw + rng.normal(0, 0.05), full))
            images.append((time, rotation, sightings))
        if step >= LATE and (step - LATE) % EVERY == 0:
            frame_time, then, sightings = images.pop(0)
            # What the camera saw, turned into NED by the estimated attitude instead of the true one.
            error = turned(estimator.attitude_at(frame_time)) * then.inv()
            estimator.see(frame_time, [
                (error.apply(offset), yaw + error.as_euler("ZYX")[0], full)
                for offset, yaw, full in sightings
            ])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_finds_a_constant_gyroscope_error(seed):
    estimator = Estimator(start_yaw=START_YAW)
    fly_without_attitude(estimator, seed)
    assert np.abs(estimator.gyro_error - GYRO_BIAS).max() < 0.005, estimator.gyro_error
    assert tilt_off(estimator.attitude(), truth(21.0)[1]) < 1.0
    assert np.linalg.norm(estimator.now()[0] - truth(21.0)[0]) < 1.0


@pytest.mark.parametrize("sideways", [0.34, -0.34])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gate_sightings_correct_a_tilt_error_of_2_degrees(seed, sideways):
    # An acceleration to the side that is there only while standing: the tilt starts 2 degrees
    # wrong. The gates are roughly known, as on a competition track.
    error = (0.0, sideways, 0.0)
    estimator = Estimator(course(), START_YAW)
    fly_without_attitude(estimator, seed, seconds=STILL - DT, standing_error=error)
    assert tilt_off(estimator.attitude(), truth(0.0)[1]) == pytest.approx(2.0, abs=0.2)
    estimator = Estimator(course(), START_YAW)
    fly_without_attitude(estimator, seed, standing_error=error)
    assert tilt_off(estimator.attitude(), truth(21.0)[1]) < 1.0


TILTED = Rotation.from_euler("ZYX", (70.0, -6.0, 9.0), degrees=True)


def stand(estimator, first, count, rotation=TILTED):
    """`count` samples of a drone at rest, from step `first` on."""
    for step in range(first, first + count):
        estimator.sense(step * DT, rotation.inv().apply(-GRAVITY), None, np.zeros(3))


def apart(attitude, rotation):
    """Degrees between an attitude quaternion and a rotation."""
    return np.degrees((turned(attitude) * rotation.inv()).magnitude())


def test_the_attitude_at_rest_comes_from_gravity_and_the_start_yaw():
    estimator = Estimator(start_yaw=np.radians(70.0))
    stand(estimator, 0, 60)
    estimator.sense(60 * DT, np.full(3, np.nan), None, np.full(3, np.nan))
    stand(estimator, 61, 60)
    assert apart(estimator.attitude(), TILTED) < 0.1
    assert np.allclose(estimator.gyro_error, 0, atol=1e-3)
    assert np.allclose(estimator.now()[0], 0, atol=0.01)
    assert np.allclose(estimator.now()[1], 0, atol=0.02)


def test_in_motion_the_attitude_follows_the_gyroscope():
    estimator = Estimator(start_yaw=np.radians(70.0))
    stand(estimator, 0, 120)
    rates = np.array([1.0, -0.6, 0.8])
    rotation = TILTED
    for step in range(120, 180):
        rotation = TILTED * Rotation.from_rotvec(rates * (step - 119) * DT)
        estimator.sense(step * DT, rotation.inv().apply(-GRAVITY), None, rates)
    assert apart(estimator.attitude(), rotation) < 1.0
    assert apart(estimator.attitude_at(119 * DT), TILTED) < 1.0
    # Standing still is over: gravity that now disagrees does not set the tilt again.
    level = Rotation.from_euler("z", rotation.as_euler("ZYX")[0])
    for step in range(180, 300):
        estimator.sense(step * DT, level.inv().apply(-GRAVITY), None, np.zeros(3))
    assert apart(estimator.attitude(), rotation) < 1.5


def test_a_given_attitude_is_the_present_one():
    estimator = Estimator()
    attitude = quaternion(TILTED)
    estimator.sense(0.0, -GRAVITY, LEVEL)
    estimator.sense(DT, -GRAVITY, attitude)
    assert np.allclose(estimator.attitude(), attitude)


# Position, velocity, accelerometer error and last gate of fly(Estimator(), 0, seconds=8.0).
BEFORE = [
    [12.963959854868026, 0.8952616297476944, -0.16015136878846709],
    [2.1226921391410336, -0.7801434121759919, -0.28697927728244776],
    [-0.032795319261718435, -0.1408441363018407, -0.16382656850048166],
    [33.72115939297161, 2.1133635449255603, -0.7016073724241708],
]


def test_with_an_attitude_the_results_are_as_before():
    # Figures from before T68. A gyroscope reading beside the attitude changes nothing.
    class Gyro(Estimator):
        def sense(self, time, accel, attitude):
            super().sense(time, accel, attitude, np.array([0.5, -0.4, 0.3]))

    estimator = Gyro()
    fly(estimator, 0, seconds=8.0)
    position, velocity = estimator.now()
    got = [position, velocity, estimator.accel_error, estimator.gates[-1].center]
    np.testing.assert_allclose(got, BEFORE, rtol=0, atol=1e-9)
    assert np.allclose(estimator.gyro_error, 0)


@pytest.mark.parametrize("seed", [2, 5, 8])
def test_a_second_of_standing_still_gives_the_gyroscope_error(seed):
    rng = np.random.default_rng(seed)
    error = np.array([0.01, -0.01, 0.01])
    accel_error = rng.uniform(-0.2, 0.2, 3)
    estimator = Estimator(start_yaw=np.radians(70.0))
    at_rest = TILTED.inv().apply(-GRAVITY) + accel_error
    for step in range(int(round(STILL / DT))):
        estimator.sense(step * DT, at_rest + rng.normal(0, 0.3, 3), None,
                        error + rng.normal(0, 0.02, 3))
        position, velocity = estimator.now()
        # At most what 0.2 m/s^2 per axis of accelerometer error does in 1 s.
        assert np.linalg.norm(position) < 0.2 and np.linalg.norm(velocity) < 0.35
    assert np.abs(estimator.gyro_error - error).max() < 0.004, estimator.gyro_error


def test_a_gate_placed_after_a_nearer_one_uses_the_tilt_just_found():
    estimator = Estimator()
    near = [np.array([5.0, 0.0, 0.0]), np.array([11.0, 5.0, 0.0])]
    far = np.array([22.0, -5.0, 0.0])
    stand(estimator, 0, 120, rotation=Rotation.identity())
    estimator.sense(120 * DT, -GRAVITY, None, np.array([0.3, 0.0, 0.0]))  # no longer standing
    for step in range(121, 481):
        estimator.sense(step * DT, -GRAVITY, None, np.zeros(3))
        if step % 4 == 0 and step <= 180:
            estimator.see(step * DT, [(offset, 0.0, True) for offset in near])
    estimator.see(479 * DT, [])
    estimator.sense(481 * DT, -GRAVITY, None, np.zeros(3))
    before = turned(estimator.attitude())
    # The near gates show as with a tilt 2 degrees off; the far one is new.
    off = Rotation.from_euler("y", 2.0, degrees=True)
    estimator.see(481 * DT, [(off.apply(o), 0.0, True) for o in near] + [(far, 0.0, True)])
    turn = turned(estimator.attitude()) * before.inv()
    assert len(estimator.gates) == 3 and turn.magnitude() > np.radians(0.5)
    placed = estimator.gates[-1].center - estimator.now()[0]
    np.testing.assert_allclose(placed, turn.apply(far), atol=0.05)


# Far gates (T84), with `far`: without a layout and without the line. SIGHT points from the drone to them.
SIGHT = np.array([1.0, 0.15, -0.1]) / np.linalg.norm([1.0, 0.15, -0.1])


def test_without_far_no_gate_is_far():
    hover = Hover()
    hover.images(3, 22.0 * SIGHT)
    (gate,) = hover.estimator.gates
    assert not gate.far


def test_a_gate_39_m_away_is_remembered_as_far():
    hover = Hover(far=True)
    hover.images(1, 39.0 * SIGHT)
    (gate,) = hover.estimator.gates
    assert gate.far and np.allclose(gate.center, 39.0 * SIGHT, atol=0.3)


@pytest.mark.parametrize("first, then", [(30.0, 39.0), (39.0, 31.0)])
def test_a_far_gate_first_seen_at_a_wrong_distance_stays_one_gate(first, then):
    hover = Hover(far=True)
    hover.images(3, first * SIGHT)
    (gate,) = hover.estimator.gates
    hover.images(1, then * SIGHT)
    assert list(hover.estimator.gates) == [gate]
    assert gate.far and gate.seen == 4
    assert np.allclose(gate.center, (first + 0.3 * (then - first)) * SIGHT, atol=0.1), gate.center


def test_a_far_gate_moves_0_3_of_the_way_to_each_new_sighting():
    # Wide seed 1005: a far gate, once measured 8 m too far, jumped to the gate behind it.
    hover = Hover(far=True)
    hover.images(20, 30.0 * SIGHT)
    (gate,) = hover.estimator.gates
    for distance in (30.9, 31.53):
        hover.images(1, 33.0 * SIGHT)
        assert np.allclose(gate.center, distance * SIGHT, atol=0.1), gate.center


def test_a_far_gate_seen_from_within_15_m_is_far_no_more():
    hover = Hover(far=True)
    hover.images(3, 18.0 * SIGHT)
    (gate,) = hover.estimator.gates
    hover.images(1, 16.0 * SIGHT)
    assert gate.far
    hover.images(1, 14.0 * SIGHT)
    assert list(hover.estimator.gates) == [gate] and not gate.far
    hover.images(1, 16.0 * SIGHT)  # farther again: it stays near
    assert not gate.far


def test_a_far_gate_does_not_match_a_sighting_over_0_3_of_the_distance_away():
    across = np.cross(SIGHT, (0.0, 0.0, 1.0))
    across /= np.linalg.norm(across)
    hover = Hover(far=True)
    hover.images(3, 35.0 * SIGHT)
    hover.images(3, 35.0 * SIGHT + 12.0 * across)  # 37 m away: 11 m would still match
    assert len(hover.estimator.gates) == 2
    assert all(gate.far for gate in hover.estimator.gates)


def test_a_gate_seen_from_within_15_m_matches_within_3_m_only():
    hover = Hover(far=True)
    hover.images(20, 14.0 * SIGHT)
    hover.images(3, 18.0 * SIGHT)
    assert len(hover.estimator.gates) == 2
    assert not hover.estimator.gates[0].far


def test_a_gate_measured_a_quarter_too_short_down_to_18_m_stays_one_gate():
    # Wide seed 1002. The drone flies at a gate 36 m ahead, at 4 m/s after 2 s.
    estimator = Estimator(far=True)
    gate = np.array([36.0, 3.0, -1.5])
    x = speed = 0.0
    for step in range(int(8.0 / DT)):
        accel = 2.0 if step * DT < 2.0 else 0.0
        estimator.sense(step * DT, np.array([accel, 0.0, 0.0]) - GRAVITY, LEVEL)
        if step % EVERY == 0:
            offset = gate - (x, 0.0, 0.0)
            if 0.75 * np.linalg.norm(offset) > 18:
                offset = 0.75 * offset
            estimator.see(step * DT, [(offset, 0.0, True)])
        x += speed * DT + accel * DT**2 / 2
        speed += accel * DT
    assert np.linalg.norm(gate - (x, 0.0, 0.0)) < 14
    (known,) = estimator.gates
    assert np.linalg.norm(known.center - gate) < 0.5, known.center


def test_the_gates_of_a_layout_are_never_far():
    hover = Hover(planned(30.0 * SIGHT))
    hover.images(3, 36.0 * SIGHT)
    (gate,) = hover.estimator.gates
    assert not gate.far
    assert np.linalg.norm(gate.center - 30.0 * SIGHT) < 3, gate.center


def test_a_known_gate_keeps_the_shortest_distance_it_was_seen_from():
    hover = Hover(far=True)
    for distance in (12.0, 9.5, 11.5):
        hover.images(1, distance * SIGHT)
    (gate,) = hover.estimator.gates
    assert gate.nearest == pytest.approx(9.5)


# Stacked gates (T92): one above the other, both seen in the same image, with `far`.
def stacked(forward, gap):
    """The lower and the upper gate, `gap` m apart in height."""
    return np.array([forward, 0.0, -1.2]), np.array([forward, 0.0, -1.2 - gap])


@pytest.mark.parametrize("gap", [2.2, 2.7])
def test_two_stacked_gates_in_one_image_stay_two(gap):
    low, high = stacked(8.0, gap)
    hover = Hover(far=True)
    hover.images(20, low)
    hover.images(20, low, high)
    assert len(hover.estimator.gates) == 2
    assert len(hover.near(low)) == 1 and len(hover.near(high)) == 1


def test_the_lower_stacked_gate_is_no_stale_copy_of_the_upper_one():
    # From over 14 m, so that not being sighted does not count against the lower one.
    low, high = stacked(14.2, 2.7)
    hover = Hover(far=True)
    hover.images(20, low, high)
    hover.images(30, high)
    assert len(hover.near(low)) == 1 and len(hover.near(high)) == 1


@pytest.mark.parametrize("distance", [8.0, 13.0])
def test_one_gate_seen_2_5_m_off_stays_one(distance):
    center = np.array([distance, 0.0, -1.5])
    hover = Hover(far=True)
    hover.images(20, center)
    hover.images(10, center - (0.0, 0.0, 2.5))
    assert len(hover.estimator.gates) == 1


@pytest.mark.parametrize("forward, whole", [(8.0, False), (16.0, True)])
def test_a_second_gate_partly_seen_or_over_15_m_away_is_not_added(forward, whole):
    low, high = stacked(forward, 2.7)
    hover = Hover(far=True)
    hover.images(20, low)
    for _ in range(10):
        for _ in range(EVERY):
            hover.estimator.sense(hover.step * DT, -GRAVITY, LEVEL)
            hover.step += 1
        hover.estimator.see((hover.step - 1) * DT, [(low, 0.0, True), (high, 0.0, whole)])
    assert len(hover.estimator.gates) == 1


@pytest.mark.parametrize("layout", [False, True])
def test_with_the_line_or_a_layout_stacked_gates_change_nothing(layout):
    low, high = stacked(8.0, 2.7)
    hover = Hover(planned(low), far=True) if layout else Hover()
    hover.images(20, low)
    hover.images(20, low, high)
    assert len(hover.estimator.gates) == 1
