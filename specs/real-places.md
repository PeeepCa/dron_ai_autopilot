# Spec: less braking and real places (sixth batch)

## Goal

Fly our courses without the needless braking before gates, and fly races by vision in photorealistic images of real places, to see whether the autopilot copes with surroundings we did not draw ourselves.

## Constraints

- Everything in the earlier specs still holds, except that races now have other times, because the controller brakes less.
- Braking: the drone slows down only as much as it needs to come within 0.3 m of the gate's centre line before it reaches the gate. Within 0.3 m it does not brake.
- A place is a 3D scan of a real place (3D Gaussian splatting) in the usual PLY file. The images are drawn from the scan at every position of the drone; our gates are drawn into them and hidden by nearer things.
- A scan has no size in metres. A small file per place in `places/` gives its size, its ground and upward direction, the web address of the scan, its checksum and its licence.
- Races in a place have 7 gates, because a scan is good only near where it was filmed. The seed lays the course through the free air of the scan: 7 to 11 m between gates, turns up to 45 degrees, at least 1.2 m away from scanned things.
- The scan is only a picture: the drone cannot crash into its objects. That is why the courses keep away from them.
- Losing sight of the gates for a second just before a gate must not end a race: the pilot keeps flying to the remembered gates and does not turn back to a gate it has passed.
- Drawing needs an NVIDIA graphics chip and new optional packages (gsplat, Apache-2.0; PyTorch). Everything else still runs without them. If they are missing, the program says so and stops.
- The scans are not stored in this repository. They are used for tests only, not for training, until their licences are clear.
- The sensor errors, late images, the second without gates and the blur stay as in the earlier specs.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass, without a graphics chip.
- `uv run python -m autopilot.race --vision --speed 8 --seeds 100` -> at least 95 of 100 finish, in 17.5 s or less on average (now 18.3 s).
- `uv run python -m autopilot.race --vision --seeds 20` -> at least 19 of 20 finish.
- `uv run python -m autopilot.fc.race --fc ardupilot --vision --speed 6 --seeds 10` and the same with `--fc betaflight` -> at least 9 of 10 finish.
- On the Jetson: `race --vision --speed 6 --place P --seeds 10` for each of the places train, truck and playroom -> at least 8 of 10 finish.
- On the Jetson: `video --vision --speed 6 --place train --seed 0 --out place.mp4` -> video of the flight.
- `bash scripts/check.sh` -> exit 0.

## Out of scope

- New training of the detector with real places. If false gates turn out to be the reason for failed races, it is the next step.
- Making our own scan from a phone video. The next step once this works.
- Liftoff, Elodin's simulator and the official simulator.
- 8 m/s through the flight controllers: measured and reported, without a limit.

## Trial results (2026-12-24, throwaway code)

Braking rule, races by vision:

| | Old rule | New rule |
|---|---|---|
| 8 m/s, seeds 1000 to 1015 | 16 of 16, 18.4 s | 16 of 16, 16.8 s |
| 8 m/s, seeds 1016 to 1075 | not flown again | 58 of 60, 17.0 s |
| 4 m/s, seeds 1000 to 1015 | 15 of 16, 27.6 s | 16 of 16, 27.4 s |
| 8 m/s, ArduPilot, seeds 0 to 9 | 4 of 10 | 6 of 10 |
| 8 m/s, Betaflight, seeds 0 to 9 | 7 of 10 | 10 of 10 |
| 6 m/s, both flight controllers | 19 of 20 | 15 of 15, then stopped |

Drawing on the Jetson AGX Orin (MAXN), 640x360 with distances: 12 to 18 ms (median) for scans of 1.1 to 2.1 million splats.

Present detector on single images, our gates 3 to 10 m away (scan sizes guessed):

| Place | Gates found | Same gates on our own patterns | False gates in 100 images without gates |
|---|---|---|---|
| train | 98.2% | 99.7% | 0 |
| truck | 96.5% | 99.7% | 0 |
| playroom | 99.8% | 98.5% | 11 |

Whole races by vision on the Jetson (50 W), 7 gates, 6 m/s, old braking rule, 10 ms exposure:

| Place | Finished |
|---|---|
| train | 3 of 4 |
| truck | 3 of 4 |
| playroom | 3 of 4 |

- In all three failed races, the second in which our simulator hides every gate came just before gate 4. The drone hit the gate, missed it and drifted away, or turned back into a gate it had passed.
- A first try with the gates on a ring failed in the train scan (0 of 4), because the ring went through the locomotive.
- A race takes 16 to 39 ms per image for drawing and 28 to 39 ms for the pilot (processor, 50 W).
