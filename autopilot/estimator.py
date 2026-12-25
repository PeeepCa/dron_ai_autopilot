"""Own position, velocity and the gates from motion samples and late sightings."""

from collections import deque
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from autopilot.camera import HEIGHT, WIDTH, F, ned_offsets

GRAVITY = np.array([0.0, 0.0, 9.81])
# The state is position, velocity, accelerometer error, then 3 numbers per gate centre.
POSITION, VELOCITY, ERROR = slice(0, 3), slice(3, 6), slice(6, 9)
DRONE = 9


def _gate(index):
    """Where gate `index` is in the state."""
    return slice(DRONE + 3 * index, DRONE + 3 * index + 3)


def _rotation(attitude):
    """Body to NED matrix of a quaternion [w, x, y, z]."""
    w, x, y, z = attitude / np.linalg.norm(attitude)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _noise(offset, full):
    """Covariance of a sighted offset: larger along the line of sight, 2.5x if partly seen."""
    distance = np.linalg.norm(offset)
    sight = offset / distance
    along, across = 0.03 + 0.004 * distance**2, 0.02 + 0.012 * distance
    covariance = across**2 * np.eye(3) + (along**2 - across**2) * np.outer(sight, sight)
    return covariance if full else 2.5**2 * covariance


def _yaw_weight(offset, full):
    return (
        1 / ((1 if full else 2.5) * (0.02 + 0.002 * np.linalg.norm(offset) ** 2)) ** 2
    )


@dataclass(eq=False)
class KnownGate:
    """A remembered gate; center (NED, m) is a copy of its part of the filter state."""

    center: np.ndarray
    yaw: float
    last_seen: float
    yaw_weight: float
    full: bool  # seen with all four corners at least once
    seen: int = 1
    passed: bool = False
    rejected: int = 0  # disagreeing sightings in a row
    missed: int = 0  # images that should have shown it and did not


class Estimator:
    """Kalman filter in the drone's own frame, which starts at zero."""

    def __init__(self, layout=()):
        """`layout`: roughly known gates (centre from the start, yaw), in flying order."""
        self.layout = tuple(layout)
        self.gates, places = [], {}
        self._slots = {}  # gate index to its number in the state, if that differs
        for index, gate in enumerate(self.layout):
            # Entries with the same centre are one gate, with one place in the state.
            self._slots[index] = places.setdefault(tuple(gate.center), len(places))
            self.gates.append(
                KnownGate(np.array(gate.center, float), gate.yaw, 0.0, 100.0, True, seen=99)
            )
        self._x = np.concatenate((np.zeros(DRONE), *places))
        self._P = np.diag([1e-6] * 3 + [1e-4] * 3 + [0.09] * 3 + [0.4**2] * 3 * len(places))
        # (time, attitude, accel); the state is at the time of the first one.
        self._samples = deque()
        self._accel = None
        self._attitude = np.array([1.0, 0.0, 0.0, 0.0])
        self._replaced = 0

    def _where(self, index):
        """Where the centre of `gates[index]` is in the state."""
        return _gate(self._slots.get(index, index))

    @property
    def accel_error(self):
        return self._x[ERROR].copy()

    def sense(self, time, accel, attitude):
        """Buffer a motion sample, replacing corrupt values by the last good ones."""
        last = self._accel
        # A real jump is believed after 5 samples in a row.
        if (
            not np.isfinite(accel).all()
            or np.abs(accel).max() > 60
            or (
                last is not None
                and np.linalg.norm(accel - last) > 25
                and self._replaced < 5
            )
        ):
            accel = -GRAVITY if last is None else last
            self._replaced += 1
        else:
            self._accel = np.array(accel, float)
            self._replaced = 0
        if 0.5 < np.linalg.norm(attitude) < 2:
            self._attitude = np.array(attitude, float)
        self._samples.append((time, self._attitude, np.array(accel, float)))

    def attitude_at(self, frame_time):
        """Attitude of the newest sample not after frame_time."""
        return next(
            q for time, q, _ in reversed(self._samples) if time <= frame_time + 1e-6
        )

    def now(self):
        """Position and velocity at the newest sample."""
        position, velocity = self._x[POSITION].copy(), self._x[VELOCITY].copy()
        samples = list(self._samples)
        for (time, attitude, accel), (after, _, _) in pairwise(samples):
            dt = after - time
            a = _rotation(attitude) @ (accel - self._x[ERROR]) + GRAVITY
            position += velocity * dt + a * dt * dt / 2
            velocity += a * dt
        return position, velocity

    def see(self, frame_time, sightings):
        """Correct the state with the gates of one image: (offset NED, yaw, full)."""
        while len(self._samples) > 1 and self._samples[1][0] <= frame_time + 1e-6:
            time, attitude, accel = self._samples.popleft()
            self._predict(_rotation(attitude), accel, self._samples[0][0] - time)
        usable = []
        for offset, yaw, full in sightings:
            distance = np.linalg.norm(offset)
            if 0.5 < distance < (40 if full else 14) and np.isfinite(yaw):
                usable.append((np.array(offset, float), yaw, full))
        self._forget(frame_time, usable)
        used = set()
        for offset, yaw, full in sorted(usable, key=lambda s: np.linalg.norm(s[0])):
            self._take(frame_time, offset, yaw, full, used)
        for index, gate in enumerate(self.gates):
            gate.center = self._x[self._where(index)].copy()

    def _predict(self, rotation, accel, dt):
        x = self._x
        a = rotation @ (accel - x[ERROR]) + GRAVITY
        x[POSITION] += x[VELOCITY] * dt + a * dt * dt / 2
        x[VELOCITY] += a * dt
        step = np.eye(len(x))
        step[POSITION, VELOCITY] = dt * np.eye(3)
        step[VELOCITY, ERROR] = -rotation * dt
        step[POSITION, ERROR] = -rotation * dt * dt / 2
        self._P = step @ self._P @ step.T
        self._P[range(3, 6), range(3, 6)] += 0.3**2 * dt
        self._P[range(6, 9), range(6, 9)] += 1e-4 * dt

    def _forget(self, frame_time, sightings):
        """Drop gates seen only a few times, and gates missing from where they should show."""
        if self.layout:
            return
        axes = None
        known = any(
            gate.seen >= 12 and np.linalg.norm(s[0] - (self._x[_gate(i)] - self._x[POSITION])) < 2
            for i, gate in enumerate(self.gates)
            for s in sightings
        )
        for index in reversed(range(len(self.gates))):
            gate = self.gates[index]
            if gate.passed:
                continue
            # Our courses have no gates within 3 m of each other: the older one is a stale copy.
            forget = (gate.seen < 6 and frame_time - gate.last_seen > 1) or any(
                other.seen >= 12
                and other.last_seen > gate.last_seen + 0.3
                and np.linalg.norm(self._x[_gate(i)] - self._x[_gate(index)]) < 3
                for i, other in enumerate(self.gates)
            )
            # Only an image that shows a well-known gate can tell that another one is not there.
            if not forget and known:
                if axes is None:
                    axes = ned_offsets(np.eye(3), self.attitude_at(frame_time))
                offset = self._x[_gate(index)] - self._x[POSITION]
                right, down, forward = axes @ offset
                if (
                    forward > 2.5
                    and np.linalg.norm(offset) < 14
                    and abs(right / forward) * F < WIDTH / 2 - 300 / forward
                    and abs(down / forward) * F < HEIGHT / 2 - 300 / forward
                    and not self._hidden(offset)
                ):
                    there = any(np.linalg.norm(s[0] - offset) < 2 for s in sightings)
                    gate.missed = 0 if there else gate.missed + 1
                    forget = gate.missed >= 6
            if forget:
                keep = np.delete(np.arange(len(self._x)), _gate(index))
                self._x = self._x[keep]
                self._P = self._P[np.ix_(keep, keep)]
                del self.gates[index]

    def _hidden(self, offset):
        """Whether a nearer gate's frame may cover a gate at this offset from the drone."""
        distance = np.linalg.norm(offset)
        sight = offset / distance
        for index in range(len(self.gates)):
            nearer = self._x[_gate(index)] - self._x[POSITION]
            depth = nearer @ sight
            if 0 < depth < distance - 1 and np.linalg.norm(nearer - depth * sight) < 2.2:
                return True
        return False

    def _take(self, frame_time, offset, yaw, full, used):
        """Match one sighting to a gate, move a disagreeing gate, or remember a new one."""
        distance = np.linalg.norm(offset)
        R = _noise(offset, full)
        best = None
        for index in range(len(self.gates)):
            if index in used:
                continue
            residual = offset - (self._x[self._where(index)] - self._x[POSITION])
            H = np.zeros((3, len(self._x)))
            H[:, POSITION] = -np.eye(3)
            H[:, self._where(index)] = np.eye(3)
            S = H @ self._P @ H.T + R
            score = residual @ np.linalg.solve(S, residual)
            gap = np.linalg.norm(residual)
            if (score < 16 and gap < 3 or gap < 0.7) and (
                best is None or score < best[0]
            ):
                best = (score, index, H, S, residual)
        if best:
            _, index, H, S, residual = best
            self._correct(index, H, S, R, residual, full)
            for other in range(len(self.gates)):
                if self._where(other) == self._where(index):
                    self._match(self.gates[other], frame_time, offset, yaw, full)
                    used.add(other)
            return
        if self.layout:
            return
        seen_at = self._x[POSITION] + offset
        gaps = [
            np.linalg.norm(seen_at - self._x[_gate(i)]) for i in range(len(self.gates))
        ]
        nearest = int(np.argmin(gaps)) if gaps else None
        if (
            full
            and distance < 12
            and gaps
            and nearest not in used
            and gaps[nearest] <= 3
        ):
            gate = self.gates[nearest]
            gate.rejected += 1
            used.add(nearest)
            if gate.rejected >= 3 and not gate.passed:
                self._place(_gate(nearest), offset, R)
                gate.yaw, gate.yaw_weight = yaw, _yaw_weight(offset, full)
                gate.last_seen, gate.rejected, gate.seen = (
                    frame_time,
                    0,
                    max(6, gate.seen),
                )
        elif distance < 25 and all(gap > 3 for gap in gaps):
            size = len(self._x)
            self._x = np.concatenate((self._x, np.zeros(3)))
            self._P = np.pad(self._P, (0, 3))
            self._place(slice(size, size + 3), offset, R)
            used.add(len(self.gates))
            self.gates.append(
                KnownGate(
                    seen_at, yaw, frame_time, _yaw_weight(offset, full), bool(full)
                )
            )

    def _place(self, where, offset, R):
        """Put a gate centre at the drone's position plus offset."""
        J = np.eye(len(self._x))
        J[where] = 0
        J[where, POSITION] = np.eye(3)
        self._x[where] = self._x[POSITION] + offset
        self._P = J @ self._P @ J.T
        self._P[where, where] += R

    def _correct(self, index, H, S, R, residual, full):
        """Joseph-form update; an unproven gate corrects only its own centre."""
        gate = self.gates[index]
        K = np.linalg.solve(S, H @ self._P).T
        if gate.seen < 10 or not (full or gate.full):
            own = np.zeros_like(K)
            own[self._where(index)] = K[self._where(index)]
            K = own
        self._x = self._x + K @ residual
        M = np.eye(len(self._x)) - K @ H
        P = M @ self._P @ M.T + K @ R @ K.T
        self._P = (P + P.T) / 2

    def _match(self, gate, frame_time, offset, yaw, full):
        weight = _yaw_weight(offset, full)
        turn = (yaw - gate.yaw + np.pi) % (2 * np.pi) - np.pi
        # A yaw far from the average counts only if it is better than all before.
        if self.layout and abs(turn) >= 0.6:
            pass  # seen from behind
        elif abs(turn) < 0.6 or gate.yaw_weight < weight:
            gate.yaw += turn * weight / (weight + gate.yaw_weight)
            gate.yaw_weight = min(gate.yaw_weight + weight, 2e4)
        else:
            gate.yaw_weight *= 0.9  # so that a wrong average gives way in the end
        gate.full = gate.full or bool(full)
        gate.seen += 1
        gate.last_seen = frame_time
        gate.rejected = 0
