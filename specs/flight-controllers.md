# Spec: connect flight controllers (fourth batch)

## Goal

Our present autopilot flies our simulated courses, by exact position and by vision, through the real software of two flight controllers: ArduPilot, as on our Orange Cube, and Betaflight, as reported on the 2026 race drones. Both run as programs on the PC, without hardware.

## Constraints

- Everything in the earlier specs still holds. No new Python dependency.
- The flight controller gets only what its real sensors would give it, plus the GPS and compass that the simulated programs expect. The autopilot gets only what the flight controller reports, and camera images. Exact position is used only by the simulator, the scoring and the exact-position race.
- ArduPilot is commanded with the MAVLink message our client already sends (body rates and thrust) in the mode GUIDED_NOGPS. Betaflight is commanded and read over MSP, its own serial protocol.
- The flight controller drives four motors. The simulated drone starts on a stand, lifts off by its own thrust, and has the same mass, thrust and drag spread as in our other races.
- The vision pilot must not depend on the flight controller's compass heading. It works out its own attitude from the gyro, starting level from the sensors while the drone stands still.
- With `--vision`, the sensors have the constant errors and noise of specs/fly-by-vision.md, and images are 67 ms late. The corrupt samples and the second without gates are left out; the third batch covers them.
- Fixed versions: ArduPilot Copter-4.7.3 and Betaflight 2026.12.2. Both are GPL. A script downloads and builds them outside the repository. We commit our settings files, never their code or programs.
- Without the new commands nothing changes: the other races, the video and the check give the same results as before.
- The two programs may need Linux. The code in `autopilot/` stays free of Linux-only code.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass; tests that need the built programs skip themselves when those are missing.
- `bash scripts/build_fc.sh` -> both programs built, exit 0.
- `uv run python -m autopilot.fc.race --fc ardupilot --seeds 10` and the same with `--fc betaflight` -> 10 of 10 finish by exact position, exit 0.
- `uv run python -m autopilot.fc.race --fc ardupilot --vision --seeds 10` and the same with `--fc betaflight` -> at least 9 of 10 finish by vision, exit 0.
- `uv run python -m autopilot.fc.race --fc ardupilot --cut 14 --seeds 1` and the same with `--fc betaflight` -> all commands stop 14 s into the run; the drone is on the ground or its motors are off within 15 s, exit 0.
- `uv run python -m autopilot.race --vision --seeds 3` -> 3 of 3, exit 0.
- `bash scripts/check.sh` -> exit 0.
- By hand, on the Jetson: both programs build, one race by vision finishes through each, and one vision race of the third batch takes under 33 ms per image.

## Out of scope

- The real Orange Cube, a real camera and motors. That is the next milestone; the settings and messages here are its starting point.
- Tuning for a real drone. The settings fit our simulated drone only.
- Flying faster than 4 m/s.
- The official simulator's own interface, which stays as it is.

## Trial results (2026-12-23, throwaway code)

| Flight | ArduPilot | Betaflight |
|---|---|---|
| Exact position | 4 of 4 | 1 of 1 |
| Vision, no sensor errors | 3 of 3 | 3 of 3 |
| Vision, sensor errors and 67 ms late images | 3 of 3 | 2 of 2 |
| Largest position error in the last row | 2.6 m | 2.9 m |

- The numbers are small. They show that it works, not how often.
- ArduPilot's own heading was about 12.5 degrees wrong at take-off and moved during the flight, and its tilt was wrong by up to 8 degrees. With that attitude, about half of the vision flights hit a gate. With the attitude from the gyro, all finished. The gyro's constant error must be measured before take-off; without that, both ArduPilot flights with sensor errors hit a gate.
- ArduPilot's standard settings made the drone too slow to turn, and it hit the second gate. Removing its limits on turning acceleration and its command smoothing solved it.
- Through ArduPilot the autopilot has to turn the drone more gently: with our present setting, 2 of 3 vision flights with sensor errors crashed on the same courses that all finished with the gentler one.
- Betaflight answered about 300 ms late until its serial rate was raised from 100 to 1000 per second, then about 20 ms late.
- With the commands cut, ArduPilot levelled the drone and brought it down to the ground slowly. Betaflight kept the last command for about 0.3 s, then dropped the drone.
- A race takes 1 to 2 minutes: ArduPilot waits for our physics, Betaflight runs by the clock, slowed down to about 0.4 of real time.
