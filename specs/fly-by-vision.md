# Spec: fly by vision (third batch)

## Goal

Fly our simulated courses using only what the 2026 qualifier gives the drone: camera images, motion sensors and attitude. No exact position, no map of the gates and no gate count.

## Constraints

- Everything in specs/foundation.md and specs/gate-vision.md still holds, including no new runtime dependency and no code copied from other teams' repositories.
- The vision autopilot gets an Observation with `exact` set to None and nothing about the course: not the gates, not their number, not the start position. It works in its own frame, which starts at zero where the drone starts. At the start the drone faces the first gate, as in our courses.
- The simulator and the scoring may use exact position; the autopilot may not.
- The present controller, the committed detector model and the exact-position race keep their behaviour. Without the new options, every command gives the same result as before.
- Images arrive late and carry their own time (`frame_time`). The autopilot must use the image at the time it was taken, not at the time it arrived.
- The vision race adds errors to the sensors. The official documents give no figures, so these are our assumptions:
  - accelerometer: constant error up to 0.2 m/s² per axis, noise 0.3 m/s²;
  - gyro: constant error up to 0.01 rad/s per axis, noise 0.02 rad/s;
  - attitude: constant tilt and heading error up to 0.5 degrees per axis;
  - 1% of accelerometer samples corrupt: not a number, or anywhere within 150 m/s²;
  - images 67 ms late;
  - for 1 s, at a random time 3 to 20 s into the race, no gate visible in the images.
- The race images have patterned backgrounds that stay fixed in the world as the drone turns, random gate colours, blur, noise, changing brightness and JPEG compression. The patterns are the test styles that the detector was never trained on.
- All random choices follow from the seed, so a failed race can be repeated.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv run python -m autopilot.race --vision --seeds 100` -> prints each race, the position error and the share finished; exit 0 only if at least 95 of the 100 races finish.
- `uv run python -m autopilot.race --seeds 3` -> as before, exit 0.
- `uv run python -m autopilot.video --vision --seed 0 --out /tmp/vision.mp4` -> video of a flight by vision, showing the found gates and the position error, exit 0.
- `uv run python -m autopilot.vision.evaluate --images 500` -> every limit of the second batch still holds, exit 0.
- `bash scripts/check.sh` -> exit 0.
- By hand, on the Jetson: one vision race finishes, and image plus estimate takes under 33 ms per image.

## Out of scope

- Flying faster than the present 4 m/s, and any learned controller.
- Flying by vision through the official UDP interface. The stand-in sends its own images and the autopilot there still holds level; connecting the two is a later batch.
- Obstacles, moving gates, lens distortion, rolling shutter.
- Retraining the detector.
- Courses unlike ours: gates that stand upright, 6 m or more apart, each roughly ahead of the one before.

## Trial results (2026-12-23, throwaway code)

With all the sensor errors, late images and patterned backgrounds above, 47 of 47 races finished: 7 on courses where earlier versions had crashed, and 40 on other courses (seeds 3000 to 3039), 31 of them never flown before. A race of 10 gates took about 28 s at 4 m/s. The largest position error in a race was typically 0.9 m and at worst 2.1 m. It grows with distance from the start, but does not matter much, because the drone steers by gates it has just seen.

A race costs about 70 s of one CPU core, so 100 races take about 30 minutes on 4 cores.

What earlier versions got wrong, in order of importance: ignoring gates partly outside the image, trusting weak half-seen gates in patterned backgrounds, never forgetting wrongly placed gates, and matching a sighting to a gate far away.
