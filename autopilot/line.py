"""Racing line: a chain of cubic curves through the next gates."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.controller import HOVER_THRUST, MAX_RATE, Controller, G
from autopilot.course import OPENING
from autopilot.types import Command

DROP, DOWN, UP = 0.4, 4.0, 12.0
INNER, OUTER, NEAR = 0.4, 1.95, 0.45
MIN_SPEED, BLIND_SPEED = 2.0, 7.0
ANGLES = np.radians([-40, -20, 0, 20, 40])
SPEEDS = 7
TIMES = np.geomspace(0.12, 6.0, 48, dtype=np.float32)
# The steps between two of TIMES, tried for each pair of velocities after TIMES.
FINE = ((TIMES[1] / TIMES[0]) ** np.array([-0.75, -0.5, -0.25, 0.0], np.float32))
# Longer durations tried when the quickest one does not pass the full check.
LONGER = np.array([1.0, 1.1, 1.2, 1.4, 1.8])
S = np.linspace(0, 1, 401)
# LineController.
KP, KV, KI, MAX_BIAS = 8.0, 5.0, 3.0, 3.0  # 1/s^2, 1/s, 1/s^3, m/s^2
LINE_TILT = np.radians(62)
LINE_RATE = np.array([*MAX_RATE[:2], 4.0])  # rad/s
K_LINE_YAW = 6.0  # 1/s
LAG, SMOOTH = 0.1, 6  # the delay of a change of tilt, in s and in commands
# The simulated drone in fast flight, along forward, right and down: drag of the rotors in 1/s at
# hover thrust and of the body in 1/m, and the lift that air from the side adds, in 1/m.
ROTOR_DRAG, BODY_DRAG = np.array([0.45, 0.45, 0.87]), np.array([0.01, 0.01, 0.02])
LIFT = 0.027
HORIZON = 3  # gates
CATCH = 5.0  # 1/s, how fast the point on the line waits for the drone or runs to it
OFF, MISSED = 1.5, 3.0  # m from the line, and from a gate the line has left
END, LATE = 0.15, 0.3  # s before a gate: only follow, no search for a quicker line
STRETCH, BETTER = 1.3, 0.9
LOOP = 1.0  # s later at the gate
HARDER = 1.7  # times the acceleration, for a new line that would else be a loop or none
SLACK = 0.1  # m a corrected curve may come nearer to a frame than a new one
AGAIN, RETRY = 0.2, 0.1  # s
RETIME = np.linspace(-0.04, 0.04, 17)  # s, tried per command
# Position at S from the offset and t times the two velocities.
BASIS = np.stack([3 * S**2 - 2 * S**3, S**3 - 2 * S**2 + S, S**3 - S**2], 1)
SLOPE = np.stack([6 * S - 6 * S**2, 3 * S**2 - 4 * S + 1, 3 * S**2 - 2 * S], 1)


@dataclass(frozen=True)
class Plan:
    """NED velocity at each gate (n x 3) and the duration in s of the leg to it."""

    velocities: np.ndarray
    times: tuple


def leg(offset, start, end, time):
    """Accelerations at both ends of the cubic over offset from velocity start to end."""
    u = 1 / time
    return (6 * u * u * offset - u * (4 * start + 2 * end),
            -6 * u * u * offset + u * (2 * start + 4 * end))


def _within(offset, v0, v1, time, acceleration, speed):
    """Acceleration at the ends and speed half way are in the limits; arrays broadcast."""
    a0, a1 = leg(offset, v0, v1, time)
    ok = True
    for a in (a0, a1):
        ok &= a[..., 0]**2 + a[..., 1]**2 <= acceleration**2
        ok &= (a[..., 2] <= DOWN) & (a[..., 2] >= -UP)
    middle = 1.5 / time * offset - (v0 + v1) / 4
    return ok & ((middle * middle).sum(-1) <= speed**2)


def _quickest(offset, v0, v1, acceleration, speed):
    """Least of TIMES within the limits for every pair of v0 (n x 3) and v1 (m x 3)."""
    # The mean speed cannot be above the top speed.
    times = TIMES[TIMES >= np.linalg.norm(offset) / speed]
    if not len(times):
        return np.full((len(v0), len(v1)), np.inf)
    ok = _within(offset, v0[:, None, None], v1[None, :, None], times[:, None],
                 acceleration, speed)
    best = np.where(ok.any(-1), times[ok.argmax(-1)], np.inf)
    fine = best[..., None] * FINE
    fine[~np.isfinite(fine)] = 1.0
    ok = _within(offset, v0[:, None, None], v1[None, :, None], fine[..., None],
                 acceleration, speed)
    # FINE ends with 1, which is in the limits wherever there is a duration at all.
    quickest = np.take_along_axis(fine, ok.argmax(-1)[..., None], -1)[..., 0]
    return np.where(np.isfinite(best), quickest, np.inf)


def _clear(offset, v0, v1, time, frames, speed):
    """Which of the durations keep the whole curve in the speed, height and frame limits."""
    points = np.empty((len(time), 3, 3))
    points[:, 0] = offset
    points[:, 1] = time[:, None] * v0
    points[:, 2] = time[:, None] * v1
    q = BASIS @ points
    w = SLOPE @ points
    fastest = np.sqrt((w * w).sum(-1).max(-1)) / time
    # No point of the curve is farther than this from a sample.
    gap = (fastest * time / (2 * (len(S) - 1)))[:, None]
    ok = (fastest <= speed + 1e-4) & (q[..., 2].max(-1) <= max(0.0, offset[2]) + DROP)
    return ok & ~_near_frame(q, frames, gap)


def _near_frame(q, frames, gap=0.0):
    """Which curves (... x points x 3) come too near to one of the frames."""
    hit = np.zeros(q.shape[:-2], bool)
    for centre, cos, sin in frames:
        x, y, z = (q[..., i] - centre[i] for i in range(3))
        far = np.maximum(np.abs(y * cos - x * sin), np.abs(z))
        hit |= ((np.abs(x * cos + y * sin) < NEAR + gap)
                & (far > INNER - gap) & (far < OUTER + gap)).any(-1)
    return hit


def _frames(start, gates):
    """The gates' frames as seen from start."""
    return [(g.center - start, np.cos(g.yaw), np.sin(g.yaw)) for g in gates if g is not None]


def _velocities(gate, before, after, speed, last):
    """Velocities to choose from at a gate, sloped from the point before to the one after."""
    way = after - before
    slope = np.clip(way[2] / max(np.hypot(way[0], way[1]), 1.0), -0.5, 0.5)
    angles, top = ANGLES, speed
    if last:
        angles, top, slope = np.zeros(1), min(speed, BLIND_SPEED), 0.0
    speeds = np.linspace(MIN_SPEED, top, SPEEDS)
    yaw, s = (x.ravel() for x in np.meshgrid(gate.yaw + angles, speeds))
    flat = s / np.sqrt(1 + slope**2)
    return np.stack([flat * np.cos(yaw), flat * np.sin(yaw), flat * slope], 1).astype(np.float32)


def _best(costs):
    """Index of the velocity at each gate with the least total time, and that time."""
    total, back = costs[0][0], []
    for cost in costs[1:]:
        through = total[:, None] + cost
        back.append(through.argmin(0))
        total = through.min(0)
    chain = [int(total.argmin())]
    for b in reversed(back):
        chain.append(int(b[chain[-1]]))
    return chain[::-1], total.min()


def plan(position, velocity, gates, speed, acceleration, passed=None, complete=True):
    """The quickest line through the next 1 to 3 gates, or None if none fits."""
    position, velocity = np.asarray(position, float), np.asarray(velocity, float)
    points = [position] + [g.center for g in gates]
    choices = [velocity[None].astype(np.float32)]
    legs, costs = [], []
    before = passed.center if passed else position
    for i, gate in enumerate(gates):
        last = i + 1 == len(gates)
        choices.append(_velocities(gate, before, gate.center if last else points[i + 2],
                                   speed, last and not complete))
        before = gate.center
        start = points[i]
        offset = gate.center - start
        frames = _frames(start, (gates[i - 1] if i else passed, gate))
        top = max(speed, np.linalg.norm(velocity)) if i == 0 else speed
        legs.append((offset, frames, top))
        costs.append(_quickest(offset.astype(np.float32), choices[i], choices[i + 1],
                               acceleration, top))
    checked = [np.zeros(c.shape, bool) for c in costs]
    while True:
        chain, total = _best(costs)
        if total == np.inf:
            return None
        nodes = [0] + chain
        new = False
        for i, (offset, frames, top) in enumerate(legs):
            edge = nodes[i], nodes[i + 1]
            if checked[i][edge]:
                continue
            checked[i][edge] = new = True
            v0, v1 = choices[i][edge[0]], choices[i + 1][edge[1]]
            time = costs[i][edge] * LONGER
            ok = (_within(offset, v0, v1, time[:, None], acceleration, top)
                  & _clear(offset, v0, v1, time, frames, top))
            costs[i][edge] = time[ok.argmax()] if ok.any() else np.inf
        if not new:
            break
    velocities = np.array([choices[i + 1][n] for i, n in enumerate(chain)], float)
    times = tuple(float(costs[i][nodes[i], nodes[i + 1]]) for i in range(len(legs)))
    return Plan(velocities, times)


class LineController(Controller):
    """Tracks a point that runs along the planned line; without one, flies as Controller."""

    def __init__(self, course, speed=10.0):
        super().__init__(course, speed=speed)
        self.complete = True
        self.max_tilt = LINE_TILT
        self.k_att[2] = K_LINE_YAW
        self.bias = np.zeros(3)
        self.thrust = HOVER_THRUST  # of the last command on the line
        self.position = None  # of the last step
        self.short = False  # of the next gate's plane at the last step
        self.ref = None  # position and velocity on the line
        self.curve = None  # accelerations at both ends and time left, to gates[target]
        self.next_leg = None  # accelerations and time of the leg after that
        self.past = deque(maxlen=SMOOTH)  # states on the line at the last commands
        self.limit = 0.0  # acceleration the curve was planned with
        self.target = 0
        self.wait = 0.0  # before plan may be asked again

    def step(self, obs):
        if obs.exact is None:
            return super().step(obs)
        position, velocity = obs.exact.position, obs.exact.velocity
        dt = 0.0 if self.time is None else obs.time - self.time
        self.wait -= dt
        self._count(position)
        if self.next_gate >= len(self.gates):
            self.ref = None
            return super().step(obs)
        if self.ref is not None:
            p, v = self.ref
            early = (position - p) @ v / max(v @ v, 1.0)  # s the drone is ahead of the point
            self._advance(dt * (1 + np.clip(CATCH * early, -0.5, 0.5)))
            if self._lost(position):
                self.ref = None
        if self.ref is None:
            self.target, self.curve = self.next_gate, None
            self.past.clear()
        if self.target < len(self.gates):
            self._steer(position, velocity)
        if self.ref is None:
            return super().step(obs)
        self.time = obs.time
        return self._track(obs, dt)

    def _count(self, position):
        before, self.position = self.position, position.copy()
        if before is None or self.next_gate >= len(self.gates):
            return
        gate = self.gates[self.next_gate]
        axis = np.array([np.cos(gate.yaw), np.sin(gate.yaw), 0.0])
        a, b = (before - gate.center) @ axis, (position - gate.center) @ axis
        crossed = self.short and b >= 0
        self.short = b < 0
        if not crossed or b - a >= OFF:
            return
        # The gate may have moved past the last position since then.
        part = a / (a - b) if a < 0 else 1.0
        offset = before + part * (position - before) - gate.center
        if max(abs(offset[1] * axis[0] - offset[0] * axis[1]), abs(offset[2])) < OPENING / 2:
            self.next_gate += 1
            self.been_before = False

    def _advance(self, dt):
        """Move the reference dt along the line, straight on past the last gate."""
        self.age += dt
        self.total -= dt
        p, v = self.ref
        if self.curve is None:
            self.ref = p + v * dt, v
            return
        a0, a1, left = self.curve
        h = min(dt, left)
        jerk = (a1 - a0) / left
        self.ref = (p + v * h + a0 * h**2 / 2 + jerk * h**3 / 6,
                    v + a0 * h + jerk * h**2 / 2)
        self.curve = a0 + jerk * h, a1, left - h
        if left - h < 1e-3:
            self.curve = None
            self.target += 1

    def _lost(self, position):
        i = self.next_gate
        return (np.linalg.norm(self.ref[0] - position) > OFF
                or not i - 1 <= self.target <= i + 1
                or (self.target < i and self.curve is not None and self.curve[2] > END)
                or (self.target > i
                    and np.linalg.norm(position - self.gates[i].center) > MISSED))

    def _steer(self, position, velocity):
        """Keep the curve on its gate and ask for a new line when there is reason to."""
        gates = self.gates[self.target:self.target + HORIZON]
        acceleration = 2.0 + self.speed / 2
        left = 0.0 if self.curve is None else self.curve[2]
        bad = near = False
        passed = self.gates[self.target - 1] if self.target else None
        if left > END:
            p, v = self.ref
            # A gate that moved along the line is reached earlier or later, not faster or slower.
            times = left + RETIME[:, None]
            a0, a1 = leg(gates[0].center - p, v, self.end_velocity, times)
            change = ((a0 - self.curve[0])**2 + (a1 - self.curve[1])**2).sum(1)
            k = change.argmin()
            a0, a1, new = a0[k], a1[k], times[k, 0]
            bad = max(np.hypot(*a0[:2]), np.hypot(*a1[:2])) > STRETCH * self.limit
            if not bad:
                self.curve = a0, a1, new
                points = np.stack([gates[0].center - p, new * v, new * self.end_velocity])
                near = _near_frame(BASIS @ points, _frames(p, (passed, gates[0])), -SLACK)
        due = self.curve is None or left > END and (
            bad or near or len(gates) != self.known or (left > LATE and self.age >= AGAIN))
        if self.wait > 0 or not due:
            if self.curve is None:
                self.ref = None
            return
        p, v = (position, velocity) if self.ref is None else self.ref
        result = plan(p, v, gates, self.speed, acceleration,
                      passed=passed,
                      complete=self.complete or len(self.gates) > self.target + HORIZON)
        limit = acceleration
        if self.curve is None:
            # Rather turn harder than brake or fly a loop, as past a gate at speed.
            direct = np.linalg.norm(gates[0].center - p) / self.speed
            if result is None or result.times[0] > direct + LOOP:
                harder = plan(p, v, gates, self.speed, HARDER * acceleration, passed=passed,
                              complete=self.complete or len(self.gates) > self.target + HORIZON)
                if result is None or harder and harder.times[0] < result.times[0] - LOOP:
                    result, limit = harder, HARDER * acceleration
        self.age = 0.0
        # So near a gate a line that also fits the gate after may first fly a loop.
        loop = self.curve is not None and not (bad or near) and result and result.times[0] > left + LOOP
        if result is None or loop:
            self.wait = RETRY
            if self.curve is None:
                self.ref = None
            return
        total = sum(result.times)
        if self.curve is None or bad or near or len(gates) != self.known or total < BETTER * self.total:
            self.end_velocity, time = result.velocities[0], result.times[0]
            self.ref = p.copy(), v.copy()
            self.curve = (*leg(gates[0].center - p, v, self.end_velocity, time), time)
            self.total, self.known, self.limit = total, len(gates), limit
            self.next_leg = None
            if len(gates) > 1:
                v1, time = result.velocities[1], result.times[1]
                self.next_leg = (*leg(gates[1].center - gates[0].center, self.end_velocity, v1, time), time)

    def _ahead(self, tau):
        """Position, velocity and acceleration on the line tau s ahead, also past the next gate."""
        (p, v), a = self.ref, np.zeros(3)
        for part in (self.curve, self.next_leg):
            if part is None:
                break
            a0, a1, left = part
            h = min(tau, left)
            jerk = (a1 - a0) / left
            a = a0 + jerk * h
            p, v = p + v * h + a0 * h**2 / 2 + jerk * h**3 / 6, v + a0 * h + jerk * h**2 / 2
            tau -= h
            if tau <= 0:
                break
        return p + v * tau, v, a

    def _track(self, obs, dt):
        position, velocity = obs.exact.position, obs.exact.velocity
        w, x, y, z = obs.attitude
        attitude = Rotation.from_quat([x, y, z, w]).as_matrix()
        ahead = [self._ahead(k * LAG / SMOOTH) for k in range(2 * SMOOTH + 1)]
        # Smoothed over a jump of the acceleration, which the drone cannot follow.
        near = [*self.past, *ahead[:len(self.past) + 1]]
        at, wanted = (np.mean([state[i] for state in near], axis=0) for i in (0, 1))
        self.past.append(ahead[0])
        accel = np.mean([a for _, _, a in ahead], axis=0)
        error = at - position
        self.bias = np.clip(self.bias + KI * error * dt, -MAX_BIAS, MAX_BIAS)
        accel = accel + KP * error + KV * (wanted - velocity) + self.bias

        air = attitude.T @ velocity
        rotors = np.sqrt(self.thrust / HOVER_THRUST)
        drag = air * (ROTOR_DRAG * rotors + BODY_DRAG * np.linalg.norm(air))
        force = accel - [0.0, 0.0, G] + attitude[:, :2] @ drag[:2]
        force[2] = min(force[2], -0.3 * G)
        side = np.linalg.norm(force[:2])
        limit = -force[2] * np.tan(self.max_tilt)
        if side > limit:
            force[:2] *= limit / side
        lift = LIFT * (air[0]**2 + air[1]**2)
        thrust = (-force @ attitude[:, 2] - lift - drag[2]) / G * HOVER_THRUST
        self.thrust = float(np.clip(thrust, 0.03, 0.9))

        look = self.gates[self.next_gate].center - position
        if np.linalg.norm(look) < 1.0 + 0.25 * np.linalg.norm(velocity):
            after = self.next_gate + 1
            look = self.gates[after].center - position if after < len(self.gates) else velocity
        heading = np.arctan2(attitude[1, 0], attitude[0, 0])
        if np.linalg.norm(look[:2]) > 1.5:
            heading = np.arctan2(look[1], look[0])
        down = -force / np.linalg.norm(force)
        return Command(self.thrust, self._rates(attitude, down, heading))

    def _rates(self, attitude, down, heading):
        """As Controller's, but a turn about down does not disturb the tilt."""
        right = np.cross(down, [np.cos(heading), np.sin(heading), 0.0])
        right /= np.linalg.norm(right)
        target = np.column_stack([np.cross(right, down), right, down])
        error = Rotation.from_matrix(attitude.T @ target)
        # First the turn that only tilts, then what is left about down.
        x, y, z = error.as_matrix()[:, 2]
        side = max(np.hypot(x, y), 1e-9)
        tilt = np.arctan2(side, z) / side * np.array([-y, x, 0.0])
        yaw = (Rotation.from_rotvec(tilt).inv() * error).as_rotvec()[2]
        return tuple(np.clip(self.k_att * [*tilt[:2], yaw], -LINE_RATE, LINE_RATE).tolist())
