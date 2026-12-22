"""Fly an autopilot through the simulator's UDP interface."""

import select
import socket
import time

import cv2
import numpy as np
from pymavlink.dialects.v20 import common as mavlink
from scipy.spatial.transform import Rotation

from autopilot.dcl.vision import Reassembler
from autopilot.types import Observation

PERIOD = 1 / 60  # s between commands
HEARTBEAT_PERIOD = 0.25  # s
POLL = 0.002  # s; short, because long waits can oversleep
VISION_BUFFER = 4 * 1024 * 1024  # bytes


class Client:
    """One connection: telemetry and camera in, attitude targets and heartbeats out."""

    def __init__(self, autopilot, mavlink_port=14550, vision_port=5600):
        self.autopilot = autopilot
        self._telemetry = self._bind(mavlink_port)
        self._vision = self._bind(vision_port)
        self._vision.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, VISION_BUFFER)
        self._mav = mavlink.MAVLink(self, srcSystem=255, srcComponent=190)
        self._mav.robust_parsing = True
        self._frames = Reassembler()
        self._simulator = None  # address the telemetry comes from
        self._imu = self._attitude = self._newest = None
        self._frame = self._frame_time = None

    @property
    def frames_received(self):
        return self._frames.received

    @staticmethod
    def _bind(port):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("", port))
        sock.setblocking(False)
        return sock

    def write(self, data):
        self._telemetry.sendto(data, self._simulator)

    def receive(self, timeout):
        """Wait up to `timeout` s, take all that has arrived; False if nothing had."""
        ready = select.select([self._telemetry, self._vision], [], [], timeout)[0]
        for sock in ready:
            while True:
                try:
                    data, address = sock.recvfrom(2048)
                except BlockingIOError:
                    break
                except ConnectionError:  # nobody listened to an earlier packet
                    continue
                if sock is self._vision:
                    self._newest = self._frames.add(data) or self._newest
                    continue
                self._simulator = address
                for msg in self._mav.parse_buffer(data) or ():
                    if msg.get_type() == "HIGHRES_IMU":
                        self._imu = msg
                    elif msg.get_type() == "ATTITUDE":
                        self._attitude = msg
        return bool(ready)

    def run(self, seconds, running=lambda: True):
        """Command at 60 Hz for `seconds` from the first telemetry, while `running()`."""
        deadline = end = None
        heartbeat = 0.0
        while running():
            now = time.perf_counter()
            if end is not None and now >= end:
                return
            if self._imu and self._attitude and (deadline is None or now >= deadline):
                if deadline is None:
                    deadline, end = now, now + seconds
                if now >= heartbeat:
                    self._mav.heartbeat_send(
                        mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
                    )
                    heartbeat = now + HEARTBEAT_PERIOD
                self._command()
                # After a stall, carry on from now instead of sending a burst.
                deadline = max(deadline + PERIOD, now)
            wait = POLL if deadline is None else deadline - time.perf_counter()
            self.receive(min(max(wait, 0.0), POLL))

    def _observe(self):
        imu, att = self._imu, self._attitude
        if self._newest and self._newest.sim_time_ns / 1e9 != self._frame_time:
            jpeg = np.frombuffer(self._newest.jpeg, np.uint8)
            self._frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            self._frame_time = self._newest.sim_time_ns / 1e9
        x, y, z, w = Rotation.from_euler("ZYX", [att.yaw, att.pitch, att.roll]).as_quat()
        return Observation(
            time=imu.time_usec / 1e6,
            gyro=np.array([imu.xgyro, imu.ygyro, imu.zgyro]),
            accel=np.array([imu.xacc, imu.yacc, imu.zacc]),
            attitude=np.array([w, x, y, z]),
            frame=self._frame,
            frame_time=self._frame_time,
        )

    def _command(self):
        obs = self._observe()
        command = self.autopilot.step(obs)
        # type_mask 128: ignore the attitude quaternion, use the body rates.
        self._mav.set_attitude_target_send(
            round(obs.time * 1000), 1, 1, 128, [1, 0, 0, 0], *command.body_rates, command.thrust
        )
