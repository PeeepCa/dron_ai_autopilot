# Spec: foundation (first batch)

## Goal

One autopilot interface that flies a randomised gate course in RotorPy using exact position, and also connects unchanged to a stand-in for the official AI Grand Prix simulator.

## Constraints

- Python 3.10 or newer, managed with `uv`. Runs on Linux (x86_64 and the Jetson Orin AGX). The package stays pure Python and sockets with no Linux-only code, so it can move to Windows later.
- Runtime dependencies: `rotorpy` 3.x, `numpy`, `scipy`, `pymavlink`, `opencv-python-headless`. `torch`, `torchdiffeq` and `roma` are an optional extra, because the Jetson needs NVIDIA's own torch build.
- All work and training runs on the Jetson. No Windows PC is available now; nothing in this batch depends on one.
- The interface is NED for the world and forward-right-down for the body, matching the official specification. Conversion to RotorPy's axes happens only inside the RotorPy link.
- Every autopilot step takes IMU, attitude and an optional camera frame, and returns normalised thrust (0 to 1) and three body rates (rad/s). Exact position is a separate, optional field that only our own simulator fills.
- 2026 official values: 640x360 JPEG at 30 Hz over UDP 5600, 24-byte little-endian header (`<IHHIIQ`: frame_id, chunk_id, total_chunks, jpeg_size, payload_size, sim_time_ns), fx = fy = 320, cx = 320, cy = 180, camera tilted up 20 degrees; MAVLink 2 over UDP (HEARTBEAT, ATTITUDE and HIGHRES_IMU in, SET_ATTITUDE_TARGET out), commands below 100 Hz, heartbeat at least 2 Hz, physics at 120 Hz; gate 2.7 m outside, 1.5 m opening, 0.26 m deep; drone 0.28 x 0.28 x 0.16 m; 8 minute limit.
- No code copied from other teams' repositories.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv run python -m autopilot.race --seeds 100` -> prints `finished 100/100` on 10-gate courses with mass, thrust and drag each randomised by up to 10%, exit 0.
- `uv run python -m autopilot.video --seed 0 --out flight.mp4` -> saves a 640x360, 30 fps video of a finished race from the drone's camera, exit 0.
- `uv run python -m autopilot.dcl.check --seconds 60` -> the same autopilot code connects to the stand-in over UDP; prints 0 lost frames, at least 90% of the expected frames and a command rate from 50 to 99 Hz, exit 0. This proves the connection, timing and message format only: the interface sends no position, so the autopilot just holds level here.
- `uv run --extra batched python scripts/bench_rotorpy.py --drones 1024 --steps 200` -> prints steps per second and the device used, exit 0. On the Jetson, Josef runs it with `uv run --no-sync` so that uv keeps NVIDIA's torch.
- `bash scripts/check.sh` -> exit 0.
- By hand, by Josef, after the pull request opens: the tests, `autopilot.dcl.check` and the benchmark, all on the Jetson.

## Out of scope

- Gate detection, state estimation and any learned controller.
- ArduPilot, Betaflight and real hardware. Those are the next batch.
- Realistic images: the stand-in draws plain gates only.
- The official simulator itself, and any Season 2 change to its interface.
- Setting up or testing on Windows.
- Racing speed. The first controller only has to be reliable.
