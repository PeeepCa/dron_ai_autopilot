"""Racing line: a chain of cubic curves through the next gates."""

from dataclasses import dataclass

import numpy as np

SIDEWAYS, DOWN, UP = 0.4, 5.0, 12.0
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
    ok = (fastest <= speed + 1e-4) & (q[..., 2].max(-1) <= max(0.0, offset[2]) + SIDEWAYS)
    for centre, cos, sin in frames:
        x, y, z = (q[..., i] - centre[i] for i in range(3))
        far = np.maximum(np.abs(y * cos - x * sin), np.abs(z))
        hit = ((np.abs(x * cos + y * sin) < NEAR + gap)
               & (far > INNER - gap) & (far < OUTER + gap))
        ok &= ~hit.any(-1)
    return ok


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
        frames = [(f.center - start, np.cos(f.yaw), np.sin(f.yaw))
                  for f in (gates[i - 1] if i else passed, gate) if f is not None]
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
