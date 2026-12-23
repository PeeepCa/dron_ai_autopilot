"""ArduPilot as a program, flying a MotorLink in lockstep."""

import json
import os
import socket
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pymavlink.dialects.v20 import common as mavlink
from scipy.spatial.transform import Rotation

from autopilot.sim.motor_link import DT
from autopilot.types import Command, Observation

_ROOT = Path(__file__).resolve().parents[2]
FC_DIR = Path(os.environ.get("FC_DIR") or _ROOT.parent / "fc").absolute()
PROGRAM = FC_DIR / "ardupilot/build/sitl/bin/arducopter"
SETTINGS = Path(__file__).with_name("ardupilot.parm")
GUIDED_NOGPS = 20
# motor outputs in MotorLink's order: front left, front right, rear right, rear left
MOTORS = [2, 0, 3, 1]


def _bind(kind=socket.SOCK_DGRAM):
    sock = socket.socket(socket.AF_INET, kind)
    sock.bind(("127.0.0.1", 0))
    return sock


def _free_port(kind=socket.SOCK_DGRAM):
    with _bind(kind) as sock:
        return sock.getsockname()[1]


class ArduPilot:
    """Starts the program on entry; arms by itself while step() is called."""

    def __init__(self, link):
        self.link = link
        self.armed = False

    def __enter__(self):
        self._start = self.link.observe().exact.position
        self._sim, self._telemetry = _bind(), _bind()
        self._sim.settimeout(5)
        self._telemetry.setblocking(False)
        self._address = None
        self._mav = mavlink.MAVLink(self, srcSystem=255, srcComponent=190)
        self._mav.robust_parsing = True
        self._attitude = self._mode = None
        self._offset = np.inf  # link time minus board time
        self._was_armed = False
        self._next_setup = self._next_heartbeat = 0.0
        self._folder = tempfile.TemporaryDirectory()
        args = {
            "--model": "JSON:127.0.0.1",
            "--defaults": SETTINGS,
            "--sim-port-in": _free_port(),
            "--sim-port-out": self._sim.getsockname()[1],
            "--serial0": f"udpclient:127.0.0.1:{self._telemetry.getsockname()[1]}",
            "--base-port": _free_port(socket.SOCK_STREAM),
            "--rc-in-port": _free_port(),
        }
        self._process = subprocess.Popen(
            [str(PROGRAM), *(str(x) for pair in args.items() for x in pair)],
            cwd=self._folder.name,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return self

    def __exit__(self, *error):
        self._process.kill()
        self._process.wait()
        self._sim.close()
        self._telemetry.close()
        self._folder.cleanup()

    def write(self, data):
        """Where MAVLink writes to."""
        if self._address:
            self._telemetry.sendto(data, self._address)

    def step(self) -> list[Observation]:
        """One physics step; returns the telemetry that arrived."""
        try:
            packet, address = self._sim.recvfrom(256)
        except TimeoutError:
            raise RuntimeError("ArduPilot is silent") from None
        pwm = np.array(struct.unpack_from("<16H", packet, 8))
        obs = self.link.step((pwm[MOTORS] - 1000) / 1000)
        gyro, accel = self.link.sensors()
        state = {
            "timestamp": obs.time,
            "imu": {"gyro": gyro.tolist(), "accel_body": accel.tolist()},
            "position": (obs.exact.position - self._start).tolist(),
            "quaternion": obs.attitude.tolist(),
            "velocity": obs.exact.velocity.tolist(),
        }
        self._sim.sendto(f"\n{json.dumps(state)}\n".encode(), address)
        arrived = self._receive(obs.time)
        if not self._was_armed and obs.time >= self._next_setup:
            self._next_setup = obs.time + 0.5
            self._set_up()
        return arrived

    def send(self, command: Command):
        """Body rates and thrust, with our heartbeat so that it stops with them."""
        now = self.link.steps * DT
        if now >= self._next_heartbeat:
            self._next_heartbeat = now + 0.5
            self._mav.heartbeat_send(
                mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
            )
        self._mav.set_attitude_target_send(
            round(now * 1000),
            1,
            1,
            mavlink.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE,
            [1, 0, 0, 0],
            *command.body_rates,
            command.thrust,
        )

    def _receive(self, now):
        arrived = []
        while True:
            try:
                data, self._address = self._telemetry.recvfrom(2048)
            except BlockingIOError:
                return arrived
            for msg in self._mav.parse_buffer(data) or ():
                kind = msg.get_type()
                if kind == "HEARTBEAT":
                    self._mode = msg.custom_mode
                    self.armed = bool(
                        msg.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    )
                    self._was_armed |= self.armed
                elif kind == "ATTITUDE":
                    angles = [msg.yaw, msg.pitch, msg.roll]
                    x, y, z, w = Rotation.from_euler("ZYX", angles).as_quat()
                    self._attitude = np.array([w, x, y, z])
                elif kind == "HIGHRES_IMU" and self._attitude is not None:
                    time = msg.time_usec / 1e6
                    # nothing arrives before it is stamped: the least delay is closest
                    self._offset = min(self._offset, now - time)
                    arrived.append(
                        Observation(
                            time=time + self._offset,
                            gyro=np.array([msg.xgyro, msg.ygyro, msg.zgyro]),
                            accel=np.array([msg.xacc, msg.yacc, msg.zacc]),
                            attitude=self._attitude,
                        )
                    )

    def _command(self, command, first, second=0):
        self._mav.command_long_send(1, 1, command, 0, first, second, 0, 0, 0, 0, 0)

    def _set_up(self):
        """Ask for what is still missing: telemetry, the mode, then arming."""
        if self._offset == np.inf:
            for message in (
                mavlink.MAVLINK_MSG_ID_ATTITUDE,
                mavlink.MAVLINK_MSG_ID_HIGHRES_IMU,
            ):
                self._command(mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, message, 1e4)
        elif self._mode != GUIDED_NOGPS:
            self._command(
                mavlink.MAV_CMD_DO_SET_MODE,
                mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                GUIDED_NOGPS,
            )
        else:
            self._command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
