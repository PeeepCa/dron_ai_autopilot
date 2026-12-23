"""Betaflight's simulator program, fed by MotorLink and commanded over MSP."""

import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from autopilot.fc.msp import Parser, pack
from autopilot.sim.motor_link import DT
from autopilot.types import Observation

FC_DIR = Path(os.environ.get("FC_DIR") or Path(__file__).parents[3] / "fc").absolute()
PROGRAM = FC_DIR / "betaflight/obj/main/betaflight_SITL.elf"
SETTINGS = Path(__file__).with_name("betaflight.txt")

# the program's fixed ports
MOTOR_PORT, STATE_PORT, MSP_PORT = 9002, 9003, 5761

MSP_STATUS, MSP_RAW_IMU, MSP_ATTITUDE, MSP_SET_RAW_RC = 101, 102, 108, 200

SILENCE = 5.0  # s
FULL_RATE = np.radians(360)  # rad/s at a full stick, as in the settings
IDLE = 0.07  # motor fraction at zero throttle
# MSP_RAW_IMU axes are forward-left-up
ACCEL_SCALE = np.array([1, -1, -1]) * 9.80665 / 256
GYRO_SCALE = np.array([1, -1, -1]) * np.radians(1 / 16.4)


class Betaflight:
    """One run of the program; `pace` is link time per real time."""

    def __init__(self, link, pace=0.4):
        self.link, self.pace = link, pace
        self.armed = False

    def __enter__(self):
        self._folder = Path(tempfile.mkdtemp(prefix="betaflight-"))
        self._process = None
        self._sockets = []
        try:
            self._start()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *error):
        if self._process:
            self._process.kill()
            self._process.wait()
        for sock in self._sockets:
            sock.close()
        shutil.rmtree(self._folder)

    def _start(self):
        quiet = {"cwd": self._folder, "stdout": subprocess.DEVNULL}
        quiet["stderr"] = subprocess.DEVNULL
        subprocess.run(
            [PROGRAM, "--config", SETTINGS], check=True, timeout=30, **quiet
        )
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sockets.append(self._udp)
        self._udp.bind(("127.0.0.1", MOTOR_PORT))
        self._udp.setblocking(False)
        self._process = subprocess.Popen([PROGRAM], **quiet)
        end = time.monotonic() + SILENCE
        while True:
            try:
                self._tcp = socket.create_connection(("127.0.0.1", MSP_PORT))
                break
            except ConnectionRefusedError:
                if time.monotonic() > end:
                    raise RuntimeError("Betaflight does not answer") from None
                time.sleep(0.05)
        self._sockets.append(self._tcp)
        self._tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._tcp.setblocking(False)
        self._parser = Parser()
        self._motors = np.zeros(4)
        self._attitude = None
        self._commanded = False
        self._clock = None
        self._heard = time.monotonic()

    def step(self):
        """One physics step; returns the telemetry that arrived."""
        if self._process.poll() is not None:
            raise RuntimeError("Betaflight stopped")
        try:
            self._send_state()
            if not self._commanded and self.link.steps % 7 == 0:
                # the switch must go from off to on once the board is ready
                switch = self.armed or self.link.steps * DT % 1 >= 0.5
                self._send_sticks(1500, 1500, 1000, 1500, switch)
            if self.link.steps % 4 == 0:
                for request in (MSP_STATUS, MSP_ATTITUDE, MSP_RAW_IMU):
                    self._tcp.sendall(pack(request))
            self._receive_motors()
            self.link.step(self._motors)
            self._wait()
            telemetry = self._receive_messages()
        except OSError as error:
            raise RuntimeError("Betaflight connection lost") from error
        if time.monotonic() - self._heard > SILENCE:
            raise RuntimeError(f"Betaflight silent for {SILENCE} s")
        return telemetry

    def send(self, command):
        """Body rates and thrust as stick positions; ignored until armed."""
        if not self.armed:
            return
        self._commanded = True
        roll, pitch, yaw = 1500 + 500 * np.array(command.body_rates) / FULL_RATE
        # thrust goes with the square of the motor fraction
        throttle = 1010 + 990 * (np.sqrt(command.thrust) - IDLE) / (1 - IDLE)
        self._send_sticks(roll, 3000 - pitch, throttle, yaw, True)

    def _send_sticks(self, roll, pitch, throttle, yaw, switch):
        sticks = np.clip([roll, pitch, throttle, yaw], 1000, 2000).round()
        channels = [*sticks.astype(int), 2000 if switch else 1000, 1000, 1000, 1000]
        self._tcp.sendall(pack(MSP_SET_RAW_RC, struct.pack("<8H", *channels)))

    def _send_state(self):
        gyro, accel = self.link.sensors()
        obs = self.link.observe()
        # the program takes the attitude turned by -90 degrees about down
        w, x, y, z = obs.attitude
        turned = Rotation.from_euler("z", -90, degrees=True)
        x, y, z, w = (turned * Rotation.from_quat([x, y, z, w])).as_quat()
        north, east, down = obs.exact.position
        v_north, v_east, v_down = obs.exact.velocity
        packet = struct.pack(
            "<18d",
            obs.time,
            *gyro,
            *accel,
            *(w, x, y, z),
            *(v_east, v_north, -v_down),
            *(east / 111320, north / 111320, -down),  # degrees of longitude, latitude
            101325.0,  # air pressure
        )
        self._udp.sendto(packet, ("127.0.0.1", STATE_PORT))

    def _receive_motors(self):
        while True:
            try:
                data = self._udp.recv(256)
            except BlockingIOError:
                return
            rear_right, front_right, rear_left, front_left = struct.unpack("<4f", data)
            self._motors = np.array([front_left, front_right, rear_right, rear_left])
            self._heard = time.monotonic()

    def _wait(self):
        """Hold the link to the pace; after falling behind, do not catch up."""
        now = time.monotonic()
        due = self.link.steps * DT / self.pace
        if self._clock is None or now - self._clock - due > 0.02:
            self._clock = now - due
        time.sleep(max(0.0, self._clock + due - now))

    def _receive_messages(self):
        try:
            data = self._tcp.recv(4096)
        except BlockingIOError:
            return []
        telemetry = []
        for command, payload in self._parser.feed(data):
            self._heard = time.monotonic()
            if command == MSP_STATUS:
                # the first flight mode flag is "armed"
                self.armed = bool(payload[6] & 1)
            elif command == MSP_ATTITUDE:
                roll, pitch, yaw = struct.unpack("<3h", payload)
                angles = [yaw, -pitch / 10, roll / 10]
                turn = Rotation.from_euler("ZYX", angles, degrees=True)
                self._attitude = np.roll(turn.as_quat(), 1)
            elif command == MSP_RAW_IMU and self._attitude is not None:
                raw = np.array(struct.unpack("<9h", payload), float)
                telemetry.append(
                    Observation(
                        time=self.link.steps * DT,
                        gyro=raw[3:6] * GYRO_SCALE,
                        accel=raw[:3] * ACCEL_SCALE,
                        attitude=self._attitude,
                    )
                )
        return telemetry
