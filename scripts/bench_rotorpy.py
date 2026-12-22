"""Time RotorPy's BatchedMultirotor with drones holding hover."""
import argparse
import time

import torch
from rotorpy.vehicles.hummingbird_params import quad_params
from rotorpy.vehicles.multirotor import BatchedMultirotor, BatchedMultirotorParams

DT = 1 / 120
WARMUP_STEPS = 10

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--drones", type=int, default=1024)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()

n = args.drones
device = torch.zeros(1, device=args.device).device  # RotorPy needs the indexed name (cuda:0)
params = BatchedMultirotorParams([quad_params | {"k_w": 40}] * n, n, device)
weight = quad_params["mass"] * params.g
hover_speed = (weight / (4 * quad_params["k_eta"])) ** 0.5


def zeros(width):
    return torch.zeros(n, width, dtype=torch.double, device=device)


state = {"x": zeros(3), "v": zeros(3), "q": zeros(4), "w": zeros(3), "wind": zeros(3),
         "rotor_speeds": zeros(4) + hover_speed}
state["q"][:, 3] = 1
control = {"cmd_thrust": zeros(1) + weight, "cmd_w": zeros(3)}

drones = BatchedMultirotor(params, n, state, device, control_abstraction="cmd_ctbr", integrator="rk4")
idxs = torch.arange(n, device=device)


def run(state, steps):
    for _ in range(steps):
        state = drones.step(state, control, DT, idxs=idxs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return state


state = run(state, WARMUP_STEPS)
start = time.perf_counter()
run(state, args.steps)
elapsed = time.perf_counter() - start
print(f"device {device}: {n * args.steps / elapsed:.0f} drone steps per second")
