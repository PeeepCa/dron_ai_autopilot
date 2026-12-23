# Spec: fly faster (fifth batch)

## Goal

Fly our simulated courses by vision about a third quicker than now, with the same reliability, and make the gate detector fast enough for this on the Jetson's GPU.

## Constraints

- Everything in the earlier specs still holds. Without the new options every race, video and check gives the same results as before, except for steeply rolled images (D71).
- The speed is an option, from 2 to 8 m/s. The present 4 m/s stays the default. The steepest tilt grows with the speed: 35 degrees at 4 m/s, 55 at 8.
- The method stays the same: the present controller, estimator and detector model, with a higher speed. No learned controller in this batch, because the trial did not need one.
- At a chosen speed, the images are blurred by the drone's own turning, for an exposure time of 10 ms. This is our assumption; it is long for a racing camera, so it is on the hard side.
- The sensor errors, the late images and the second without gates of specs/fly-by-vision.md stay.
- The GPU is used only when asked for. If it cannot be used, the program says so and stops; it never falls back to the processor in silence.
- The GPU needs one new optional package, ONNX Runtime (MIT licence). It needs Python 3.11 or newer; everything else still runs on 3.10 without it.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv run python -m autopilot.race --vision --speed 8 --seeds 100` -> at least 95 of 100 finish, and the finished races take 19.5 s or less on average (now about 27.5 s); exit 0.
- `uv run python -m autopilot.fc.race --fc ardupilot --vision --speed 6 --seeds 10` and the same with `--fc betaflight` -> at least 9 of 10 finish, exit 0.
- `uv run python -m autopilot.race --vision --seeds 3` -> as before, exit 0.
- `uv run python -m autopilot.video --vision --speed 8 --seed 0 --out /tmp/fast.mp4` -> video of a fast flight, exit 0.
- `bash scripts/check.sh` -> exit 0.
- On the Jetson: `race --vision --speed 8 --gpu --seeds 1` finishes and the output of the GPU agrees with that of the processor.

## Out of scope

- A learned controller, and planning the quickest line through several gates. These are the next step if we need to be faster still.
- 8 m/s through the flight controllers. We measure and report it, without a limit.
- Raising the Jetson's clocks or power mode.
- The Orin Nano, a real camera and the real Orange Cube.

## Trial results (2026-12-23, throwaway code)

Races of 10 gates by vision in our own simulator:

| Top speed | Finished | Average time |
|---|---|---|
| 5 m/s | 8 of 8 | 23.2 s |
| 6 m/s | 8 of 8 | 20.5 s |
| 7 m/s | 8 of 8 | 19.2 s |
| 8 m/s | 8 of 8 | 18.2 s |
| 10 m/s | 6 of 8 | 19.1 s |
| 12 m/s | 4 of 8 | 18.6 s |

- With exact position, 10 m/s finished 8 of 8 in 16.4 s. So above 8 m/s seeing limits us, not steering.
- With images blurred for 10 ms, 4 of 4 finished at 8 m/s in 19.0 s. A first run of 8 such races was stopped after 5 minutes without a result, so some may take much longer.
- By vision through the flight controllers, 6 m/s finished 3 of 3 with each. 8 m/s finished 4 of 5 with ArduPilot and 3 of 4 with Betaflight, and was hardly quicker than 6 m/s.
- Detector on the Jetson AGX, middle value per image at 30 images per second: 10.3 ms with ONNX Runtime on the GPU, 18.5 ms on the processor. Finding the gates in the output adds about 6.6 ms in both cases. The outputs differ by at most 0.0043 over 50 images.
