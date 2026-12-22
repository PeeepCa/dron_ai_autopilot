"""Our stand-in for the official simulator: RotorPy in real time behind its UDP interface.

`python -m autopilot.dcl.standin --seconds S --seed N` flies nominal physics and
never sends position.
"""

import argparse
import json
import math
import socket
import time

import cv2
from pymavlink.dialects.v20 import common as mavlink
from scipy.spatial.transform import Rotation

from autopilot import camera
from autopilot.course import random_course
from autopilot.dcl.vision import split_frame
from autopilot.sim.rotorpy_link import DT, MAX_THRUST_TO_WEIGHT, RotorpyLink
from autopilot.types import Command

FRAME_STEPS = 4
HEARTBEAT_STEPS = 30


class _Udp:
    """Non-blocking MAVLink 2 to one address."""

    def __init__(self, address):
        self.address = address
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("", 0))  # Windows cannot receive on an unbound socket
        self.socket.setblocking(False)
        self.mav = mavlink.MAVLink(self, srcSystem=1, srcComponent=1)
        self.mav.robust_parsing = True

    def write(self, data):
        self.socket.sendto(data, self.address)

    def messages(self):
        """Everything that has arrived."""
        while True:
            try:
                data = self.socket.recv(2048)
            except BlockingIOError:
                return
            except ConnectionError:  # nobody listened to an earlier packet
                continue
            yield from self.mav.parse_buffer(data) or ()


def _rate(times):
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0


def _send_telemetry(mav, obs):
    usec = round(obs.time * 1e6)
    w, x, y, z = obs.attitude
    yaw, pitch, roll = Rotation.from_quat([x, y, z, w]).as_euler("ZYX")
    mav.attitude_send(usec // 1000, roll, pitch, yaw, *obs.gyro)
    # fields_updated: accelerometer and gyro only
    mav.highres_imu_send(usec, *obs.accel, *obs.gyro, 0, 0, 0, 0, 0, 0, 0, 0b111111)


def run(seconds, seed, host, mavlink_port, vision_port):
    """Serve one flight and return the summary."""
    course = random_course(seed)
    link = RotorpyLink(course.start, course.start_yaw)
    telemetry = _Udp((host, mavlink_port))
    vision = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    command = Command(1 / MAX_THRUST_TO_WEIGHT, (0.0, 0.0, 0.0))
    commands, heartbeats = [], []
    frames = 0
    start = time.perf_counter()
    while link.steps < round(seconds / DT):
        # A step that is already due runs at once, which catches up after a delay.
        time.sleep(max(0.0, start + (link.steps + 1) * DT - time.perf_counter()))
        for msg in telemetry.messages():
            if msg.get_type() == "HEARTBEAT":
                heartbeats.append(time.perf_counter())
            elif msg.get_type() == "SET_ATTITUDE_TARGET" and msg.type_mask == 128:
                rates = (msg.body_roll_rate, msg.body_pitch_rate, msg.body_yaw_rate)
                if all(map(math.isfinite, (msg.thrust, *rates))):
                    command = Command(min(max(msg.thrust, 0.0), 1.0), rates)
                    commands.append(time.perf_counter())
        obs = link.step(command)
        if link.steps % HEARTBEAT_STEPS == 1:
            telemetry.mav.heartbeat_send(
                mavlink.MAV_TYPE_QUADROTOR, mavlink.MAV_AUTOPILOT_GENERIC, 0, 0, 0
            )
        _send_telemetry(telemetry.mav, obs)
        if link.steps % FRAME_STEPS == 0:
            image = camera.draw(course.gates, obs.exact.position, obs.attitude)
            jpeg = cv2.imencode(".jpg", image)[1].tobytes()
            for packet in split_frame(jpeg, frames, round(obs.time * 1e9)):
                vision.sendto(packet, (host, vision_port))
            frames += 1
    telemetry.socket.close()
    vision.close()
    return {
        "frames_sent": frames,
        "commands_received": len(commands),
        "command_rate_hz": _rate(commands),
        "heartbeat_rate_hz": _rate(heartbeats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--mavlink-port", type=int, default=14550)
    parser.add_argument("--vision-port", type=int, default=5600)
    print(json.dumps(run(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
