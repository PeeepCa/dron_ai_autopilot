"""Fly an autopilot through the simulator's UDP interface."""

import select
import socket
import time
from collections import deque
from dataclasses import replace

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
        self._sense = getattr(autopilot, "sense", None)
        self._samples, self._attitudes = deque(), deque()  # not yet given to `sense`
        self._sensed = self._first_time = None  # newest observation given to `sense`, first time
        self._blind = False  # no ATTITUDE messages came

    @property
    def frames_received(self):
        return self._frames.received

    def close(self):
        self._telemetry.close()
        self._vision.close()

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
                        if self._sense:
                            self._samples.append(msg)
                    elif msg.get_type() == "ATTITUDE":
                        self._attitude = msg
                        if self._sense:
                            self._attitudes.append(msg)
        if self._sense:
            self._pass_on()
        return bool(ready)

    def run(self, seconds, running=lambda: True):
        """Command at 60 Hz for `seconds` from the first telemetry, while `running()`."""
        deadline = end = None
        heartbeat = 0.0
        while running():
            now = time.perf_counter()
            if end is not None and now >= end:
                return
            known = self._sensed if self._sense else self._imu and self._attitude
            if known and (deadline is None or now >= deadline):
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

    def _pass_on(self):
        """Give `sense` every sample in turn, each with the attitude of its time."""
        while self._samples:
            imu, att = self._samples[0], None
            if not self._blind:
                ms = imu.time_usec // 1000
                while self._attitudes and self._attitudes[0].time_boot_ms < ms:
                    self._attitudes.popleft()
                if self._attitudes:
                    att = self._attitudes[0]
                elif self._attitude or self._samples[-1].time_usec - imu.time_usec < 1e6:
                    return  # it may still come
                else:
                    self._blind = True
            self._samples.popleft()
            self._sensed = self._observation(imu, att)
            if self._first_time is None:
                self._first_time = self._sensed.time
            self._sense(self._sensed)

    @staticmethod
    def _observation(imu, att):
        """One motion sample, without an image."""
        attitude = None
        if att:
            x, y, z, w = Rotation.from_euler("ZYX", [att.yaw, att.pitch, att.roll]).as_quat()
            attitude = np.array([w, x, y, z])
        return Observation(
            time=imu.time_usec / 1e6,
            gyro=np.array([imu.xgyro, imu.ygyro, imu.zgyro]),
            accel=np.array([imu.xacc, imu.yacc, imu.zacc]),
            attitude=attitude,
        )

    def _observe(self):
        obs = self._sensed if self._sense else self._observation(self._imu, self._attitude)
        taken = self._newest.sim_time_ns / 1e9 if self._newest else self._frame_time
        # An image older than the first sample has no attitude in the estimator.
        if taken != self._frame_time and taken + 1e-6 >= (self._first_time or 0.0):
            jpeg = np.frombuffer(self._newest.jpeg, np.uint8)
            self._frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            self._frame_time = taken
        return replace(obs, frame=self._frame, frame_time=self._frame_time)

    def _command(self):
        obs = self._observe()
        command = self.autopilot.step(obs)
        # type_mask 128: ignore the attitude quaternion, use the body rates.
        self._mav.set_attitude_target_send(
            round(obs.time * 1000), 1, 1, 128, [1, 0, 0, 0], *command.body_rates, command.thrust
        )
