"""The autopilot contract. World axes are NED, body axes forward-right-down."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ExactState:
    """True state, available only from our own simulator."""

    position: np.ndarray  # [north, east, down] in m, world NED
    velocity: np.ndarray  # [north, east, down] in m/s, world NED


@dataclass(frozen=True)
class Observation:
    """What the autopilot gets each step."""

    time: float  # simulation time in s
    gyro: np.ndarray  # rates about [forward, right, down] body axes in rad/s
    accel: np.ndarray  # specific force along [forward, right, down] body axes in m/s^2
    attitude: np.ndarray | None  # unit quaternion [w, x, y, z], unitless, rotating body to NED; None if not sent
    frame: np.ndarray | None = None  # uint8 image (rows, columns, BGR); x right, y down
    frame_time: float | None = None  # simulation time of the frame in s
    exact: ExactState | None = None  # world NED, m and m/s


@dataclass(frozen=True)
class Command:
    """What the autopilot returns; raises ValueError if out of range or non-finite."""

    thrust: float  # 0 to 1, unitless, along the body up axis (negative down)
    body_rates: tuple[float, float, float]  # about [forward, right, down] in rad/s

    def __post_init__(self):
        if not 0 <= self.thrust <= 1:
            raise ValueError(f"thrust must be from 0 to 1, got {self.thrust}")
        if not np.isfinite(self.body_rates).all():
            raise ValueError(f"body rates must be finite, got {self.body_rates}")


class Autopilot(Protocol):
    """Anything that turns an Observation into a Command."""

    def step(self, obs: Observation) -> Command: ...
