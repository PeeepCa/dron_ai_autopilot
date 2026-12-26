"""Our stand-in for the official simulator: RotorPy in real time behind its UDP interface.

`python -m autopilot.dcl.standin --seconds S --seed N` flies nominal physics and
never sends position.
`python -m autopilot.dcl.standin --race --seed N [--track NAME] [--look red] [--no-attitude] [--sensor-seed N]`
flies one race of our simulator.
"""

import argparse
import json
import math
import multiprocessing
import os
import socket
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np
from pymavlink.dialects.v20 import common as mavlink
from scipy.spatial.transform import Rotation

from autopilot import camera, tracks
from autopilot.course import Tracker, random_course
from autopilot.dcl.vision import split_frame
from autopilot.race import EXPOSURE, VISION_TIME_LIMIT, _end, _link
from autopilot.sim.rotorpy_link import DT, MAX_THRUST_TO_WEIGHT, RotorpyLink
from autopilot.sim.scenery import Scenery
from autopilot.sim.sensors import IMAGE_DELAY, Sensors
from autopilot.types import Command

FRAME_STEPS = 4
HEARTBEAT_STEPS = 30
DRAWERS = 2  # drawing processes: an image takes 43 ms on the Jetson at 50 W, longer than a frame
MAX_DRAWING = 3  # images at once; while so many are unfinished, no new one is started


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
    if obs.attitude is not None:
        w, x, y, z = obs.attitude
        yaw, pitch, roll = Rotation.from_quat([x, y, z, w]).as_euler("ZYX")
        mav.attitude_send(usec // 1000, roll, pitch, yaw, *obs.gyro)
    # fields_updated: accelerometer and gyro only
    mav.highres_imu_send(usec, *obs.accel, *obs.gyro, 0, 0, 0, 0, 0, 0, 0, 0b111111)


def _receive(telemetry, heartbeats, commands):
    """Note the times of what has arrived; return the newest valid command, or None."""
    command = None
    for msg in telemetry.messages():
        if msg.get_type() == "HEARTBEAT":
            heartbeats.append(time.perf_counter())
        elif msg.get_type() == "SET_ATTITUDE_TARGET" and msg.type_mask == 128:
            rates = (msg.body_roll_rate, msg.body_pitch_rate, msg.body_yaw_rate)
            if all(map(math.isfinite, (msg.thrust, *rates))):
                command = Command(min(max(msg.thrust, 0.0), 1.0), rates)
                commands.append(time.perf_counter())
    return command


def _start_drawing(ready, seed, look, course):
    """Make a drawing process ready, with the seed's Scenery."""
    global _scenery
    parent = multiprocessing.parent_process()
    # A killed stand-in cannot end this process, which would then wait for ever.
    threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()
    cv2.setNumThreads(1)
    _scenery = Scenery(seed, EXPOSURE, look=look)
    # The first image is slow, and every process must begin the track line at the start.
    _scenery.draw(course.gates, course.start, (1.0, 0.0, 0.0, 0.0))
    ready.wait()  # for the other processes, so that none starts during the race


def _draw(last, *view):
    _scenery._last = last  # the attitude one image before, which another process may have drawn
    return cv2.imencode(".jpg", _scenery.draw(*view))[1].tobytes()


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
        command = _receive(telemetry, heartbeats, commands) or command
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


def race(seed, host, mavlink_port, vision_port, track=None, look=None, attitude=True,
         sensor_seed=None):
    """Serve one race, which the drone starts with the first command; return the summary."""
    cv2.setNumThreads(1)
    course = tracks.track(track, seed)[1] if track else random_course(seed)
    link = _link(seed, course)
    noise_seed = seed if sensor_seed is None else sensor_seed
    sensors = Sensors(noise_seed)
    tracker = Tracker(course)
    telemetry = _Udp((host, mavlink_port))
    vision = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    command = reason = None
    commands, heartbeats = [], []
    pending = deque()  # (step, drawing) of the images not yet sent
    frames = skipped = steps = 0
    late = 0.0
    obs = link.observe()
    last = obs.attitude  # at the image before
    # Processes, not threads: drawing must not hold up the physics.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(DRAWERS, context, _start_drawing,
                             (context.Barrier(DRAWERS), noise_seed, look, course)) as pool:
        for ready in [pool.submit(os.getpid) for _ in range(DRAWERS)]:
            ready.result()  # before the clock starts
        start = time.perf_counter()
        while not reason:
            wait = start + (steps + 1) * DT - time.perf_counter()
            late = max(late, -wait)
            time.sleep(max(0.0, wait))
            steps += 1
            received = _receive(telemetry, heartbeats, commands)
            if received:
                command = received
            if command:
                before = obs.exact.position
                obs = link.step(command)
                event = tracker.update(before, obs.exact.position)
                reason = _end(event, tracker, obs.time, VISION_TIME_LIMIT)
                true = obs
            else:  # on the ground the specific force is gravity's
                true = replace(obs, accel=np.array([0.0, 0.0, -9.81]))
            if steps % FRAME_STEPS == 0:
                if sum(not drawing.done() for _, drawing in pending) < MAX_DRAWING:
                    gates = () if sensors.gates_hidden(obs.time) else course.gates
                    view = gates, obs.exact.position, obs.attitude
                    pending.append((steps, pool.submit(_draw, last, *view)))
                else:
                    skipped += 1
                last = obs.attitude
            sensed = sensors.observe(replace(true, time=steps * DT), None)
            if not attitude:
                sensed = replace(sensed, attitude=None)
            if steps % HEARTBEAT_STEPS == 1:
                telemetry.mav.heartbeat_send(
                    mavlink.MAV_TYPE_QUADROTOR, mavlink.MAV_AUTOPILOT_GENERIC, 0, 0, 0
                )
            _send_telemetry(telemetry.mav, sensed)
            while pending and steps - pending[0][0] >= IMAGE_DELAY and pending[0][1].done():
                shown, drawing = pending.popleft()
                for packet in split_frame(drawing.result(), frames, round(shown * DT * 1e9)):
                    vision.sendto(packet, (host, vision_port))
                frames += 1
    telemetry.socket.close()
    vision.close()
    return {
        "frames_sent": frames,
        "commands_received": len(commands),
        "command_rate_hz": _rate(commands),
        "heartbeat_rate_hz": _rate(heartbeats),
        "reason": reason,
        "gates": tracker.next_gate,
        "time": obs.time,
        "late_ms": 1000 * late,
        "frames_skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--mavlink-port", type=int, default=14550)
    parser.add_argument("--vision-port", type=int, default=5600)
    parser.add_argument("--race", action="store_true", help="fly one race")
    parser.add_argument("--track", choices=tracks.NAMES, help="race on a competition track")
    parser.add_argument("--look", choices=("red",), help="red gates before a dark world")
    parser.add_argument("--no-attitude", dest="attitude", action="store_false",
                        help="send no ATTITUDE messages")
    parser.add_argument("--sensor-seed", type=int,
                        help="seed of the sensor errors and images, by default --seed")
    args = vars(parser.parse_args())
    seconds = args.pop("seconds")
    if args.pop("race"):
        summary = race(**args)
    else:
        if seconds is None:
            parser.error("--seconds is required without --race")
        if (args.pop("sensor_seed") is not None or args.pop("track") or args.pop("look")
                or not args.pop("attitude")):
            parser.error("--track, --look, --no-attitude and --sensor-seed need --race")
        summary = run(seconds, **args)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
