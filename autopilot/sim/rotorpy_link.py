"""RotorPy behind the autopilot interface. The only place that converts axes."""

import numpy as np
from rotorpy.vehicles.hummingbird_params import quad_params
from rotorpy.vehicles.multirotor import Multirotor
from scipy.spatial.transform import Rotation

from autopilot.types import Command, ExactState, Observation

DT = 1 / 120
MAX_THRUST_TO_WEIGHT = 4.0
K_W = 40.0

# NED from RotorPy and back, for world and body vectors alike
FLIP = np.array([1.0, -1.0, -1.0])


class RotorpyLink:
    """One drone, starting at rest at a NED position and yaw."""

    def __init__(self, position, yaw, seed=None, factors=None, exact=True):
        """`factors` scales (mass, thrust, drag); a seed draws them, else all 1."""
        if factors is None:
            factors = (1.0, 1.0, 1.0)
            if seed is not None:
                factors = np.random.default_rng(seed).uniform(0.9, 1.1, 3).tolist()
        self.mass_factor, self.thrust_factor, self.drag_factor = factors
        self.exact = exact

        drag = ("c_Dx", "c_Dy", "c_Dz", "k_d", "k_z")
        params = {**quad_params, **{k: quad_params[k] * self.drag_factor for k in drag}}
        params["mass"] = quad_params["mass"] * self.mass_factor
        params["k_w"] = K_W
        weight = quad_params["mass"] * 9.81
        self.max_thrust = MAX_THRUST_TO_WEIGHT * weight * self.thrust_factor
        params["rotor_speed_max"] = np.sqrt(self.max_thrust / 4 / params["k_eta"])
        self.drone = Multirotor(params, control_abstraction="cmd_ctbr")

        hover = np.sqrt(params["mass"] * 9.81 / 4 / params["k_eta"])
        self.state = {
            "x": FLIP * position,
            "v": np.zeros(3),
            "q": Rotation.from_euler("z", -yaw).as_quat(),
            "w": np.zeros(3),
            "wind": np.zeros(3),
            "rotor_speeds": np.full(4, hover),
        }
        self.control = {"cmd_thrust": params["mass"] * 9.81, "cmd_w": np.zeros(3)}
        self.steps = 0

    def step(self, command: Command) -> Observation:
        """Hold the command for DT."""
        self.control = {
            "cmd_thrust": command.thrust * self.max_thrust,
            "cmd_w": FLIP * command.body_rates,
        }
        self.state = self.drone.step(self.state, self.control, DT)
        self.steps += 1
        return self.observe()

    def observe(self) -> Observation:
        """The current state, with noise-free IMU."""
        state = self.state
        vdot = self.drone.statedot(state, self.control, DT)["vdot"]
        to_body = Rotation.from_quat(state["q"]).inv()
        x, y, z, w = state["q"]
        exact = None
        if self.exact:
            exact = ExactState(FLIP * state["x"], FLIP * state["v"])
        return Observation(
            time=self.steps * DT,
            gyro=FLIP * state["w"],
            accel=FLIP * to_body.apply(vdot + [0, 0, self.drone.g]),
            attitude=np.array([w, x, -y, -z]),
            exact=exact,
        )
