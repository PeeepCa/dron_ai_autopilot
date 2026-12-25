# Spec: races through the official interface (eighth batch)

## Goal

The vision pilot flies whole races in real time through the network interface of the 2026 official simulator, against our stand-in, also when the simulator sends no attitude and with the blue track line of the official pictures.

## Constraints

- Everything in the earlier specs still holds. Without the new options the races, the images and the results stay the same.
- The interface is the one in specs/foundation.md (VADR-TS-002, issue 00.02): camera images on UDP 5600, MAVLink 2 on UDP, body rates and thrust back at less than 100 Hz. The client uses only what this interface sends.
- The stand-in flies the races of our own simulator: random courses and the two competition tracks, both gate looks, changed mass, thrust and drag, sensor errors, blur, and images that arrive at least 67 ms late. The drone stands still until the first command. The stand-in knows the exact position and alone decides whether the race is finished.
- The stand-in runs in real time. It draws images beside the physics, so that drawing does not hold up telemetry. If drawing is too slow, images come late or are skipped (at most 10% in a race that counts); the physics may be at most 100 ms late.
- Every motion sample reaches the pilot, not only the newest one before a command.
- The pilot keeps sending commands at 60 Hz while the detector works on an image.
- Without attitude messages the pilot works out the attitude itself: from gravity while it stands still, then from the gyroscope, corrected by the gates it sees. The yaw at the start is known.
- The blue band in the look `red` is the track line, as in the video of the official simulator: it leads from the start through the lower part of every gate opening. The detector must find the gates behind and around it, so it is trained again on the Jetson (at most 3 runs of 45 minutes at 50 W). The pilot does not steer by the line yet.
- If attitude messages arrive, they are used as before.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv run python -m autopilot.dcl.race --speed 8 --seeds 20` -> at least 19 of 20 finish, 0 lost images, commands at 50 to 99 Hz.
- `uv run python -m autopilot.dcl.race --track qualifier1 --look red --speed 8 --seeds 10` -> at least 9 of 10 finish; the same with `--track california --speed 6` -> at least 9 of 10.
- `uv run python -m autopilot.race --vision --no-attitude --speed 6 --seeds 100` -> at least 95 of 100 finish; 8 m/s is measured and reported.
- `uv run python -m autopilot.dcl.race --no-attitude --speed 6 --seeds 10` and the same with each track and `--look red` -> at least 9 of 10 finish each time.
- `uv run python -m autopilot.race --vision --speed 8 --seeds 100` -> at least 97 of 100 finish with the new detector (now 100).
- `uv run python -m autopilot.dcl.check --seconds 60` -> passes as before.
- `bash scripts/check.sh` -> exit 0.
- By hand, on the Jetson at 50 W: 5 races through the interface at 6 m/s, reported.

## Out of scope

- The official simulator itself. We do not have it, so how it is armed, started and reset, its thrust at hover and its reaction to body rates stay unknown. The specification does not say, and we do not guess.
- Any Season 2 change to the interface. No rules are published yet.
- Windows, which the official simulator needs.
- Races without attitude through the flight controllers: these send their own.
- Faster flying, and steering by the blue line.
- Elodin's simulator: its Python package has no build for the Jetson, and it takes stick commands through Betaflight instead of this interface.

## What is known about round 2 of 2026

The specification lists an attitude message. Two teams write that the simulator of the second online round did not give it: one lists every message it logged, without attitude (github.com/jhk-a1/ai-grand-prix-work-2); the other says attitude was estimated, not given (henryspeiser.com/projects/ai-grand-prix). We could not check this ourselves. The same first team reports images in another format (H.264) and 200 motion samples a second; the specification says JPEG, so we stay with JPEG, and the client accepts any sample rate.

## Trial results (2026-12-25, throwaway code)

In real time through the interface, with attitude, on 4 cores:

| | Finished | Average time |
|---|---|---|
| Random courses, 8 m/s | 20 of 20 | 18.3 s |
| First online qualifier, red, 8 m/s | 10 of 10 | 24.2 s |
| California, red, 6 m/s | 10 of 10 | 26.2 s |

- No image was lost. With the detector in the same loop as the commands the rate fell to about 36 to 42 Hz; with the detector beside it, it was 60 Hz.
- Two races at a time were too much for this computer: the stand-in ran up to 4 s late and then caught up. The races are therefore flown one after another.

Without attitude, in our simulator, not through the interface:

| | Finished |
|---|---|
| Random courses, 6 m/s | 10 of 10 |
| First online qualifier, red, 6 m/s | 10 of 10 |
| California, red, 6 m/s | 8 of 8 |
| Random courses, 8 m/s | 18 of 21 |

The estimated tilt was at most about 3 degrees wrong.

With the blue line drawn from gate to gate, in our simulator, with the present detector:

| | Finished | Before, line at random places |
|---|---|---|
| First online qualifier, red, 8 m/s | 3 of 5 | 10 of 10 |
| California, red, 6 m/s | 4 of 4 | 10 of 10 |
