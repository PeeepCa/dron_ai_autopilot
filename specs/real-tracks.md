# Spec: reliable at 8 m/s and the competition tracks (seventh batch)

## Goal

Fly the layouts of two 2026 competition tracks by vision, past gates that look like the competition's red ones, and fail fewer races at 8 m/s on our random courses.

## Constraints

- Everything in the earlier specs still holds. Without the new options the courses and images stay the same; the results change, because the pilot and the detector change.
- Two tracks, as fixed data in the code, each with its source and what is not known about it:
  - `qualifier1`, the first online qualifier: 6 gates, about 160 m, 26 m downhill. Another team read the positions out of the official simulator (click-b8/ai-grandprix-, MIT). It is not known whether they are the middle of the opening; we use them as such.
  - `california`, the physical qualifier: 10 gates and 11 passes in one lap, turns up to 90 degrees and more. From the organizers' table as written down by another team (etienne-sasenarine/ai-grand-prix). One gate is double; its heights and the order there are that team's reading.
- On these tracks the pilot knows the layout roughly before the start. The real gates stand up to 0.5 m sideways, 0.2 m in height and 0.08 rad from it, different for each seed. It still gets no position. On random courses it knows nothing, as before.
- Gate look `red`: a red frame with white marks in a dark world with outlined blocks, drawn by ourselves after what the video shows. We copy no logos and no pictures from the video or the simulator.
- The detector is trained again on the Jetson, in its 50 W mode, one run at a time, with our generated images of both looks and the TII flights. It replaces the present one only if every limit of specs/gate-vision.md still holds.
- A gate that was seen only briefly is still a gate: the drone does not skip it for a farther one that it saw more often.
- The drone flies slower towards a near gate that it cannot see at the moment.
- A drone that comes to a gate too far from the middle flies round and tries again; it does not hover or go through the frame.
- The sensor errors, late images, blur and the second without gates stay.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv run python -m autopilot.race --vision --speed 8 --seeds 100` and the same with `--start 5000` -> together at least 194 of 200 finish (now 192), in 17.5 s or less on average.
- `uv run python -m autopilot.race --vision --seeds 20` -> at least 19 of 20 finish.
- `uv run python -m autopilot.race --vision --track qualifier1 --look red --speed 8 --seeds 10` -> at least 9 of 10 finish.
- `uv run python -m autopilot.race --vision --track california --look red --speed 4 --seeds 10` -> at least 9 of 10 finish one lap; the same at 6 m/s -> at least 8 of 10; 8 m/s is measured and reported.
- `uv run python -m autopilot.fc.race --fc ardupilot --vision --speed 6 --seeds 10` and the same with `--fc betaflight` -> at least 9 of 10 finish.
- `uv run python -m autopilot.vision.evaluate --images 500` and the same with `--look red` -> every limit holds.
- By hand, not in the repository: the new detector finds the near gate in the pictures from the video of the official simulator (the present one finds none).
- `uv run python -m autopilot.video --vision --track california --look red --speed 6 --seed 0 --out lap.mp4` -> video of a lap.
- `bash scripts/check.sh` -> exit 0.

## Out of scope

- The official simulator itself, its physics and its real pictures.
- The second online qualifier and the final: we found no layout.
- Best lap times, two laps, and a learned controller.
- The tracks through the flight controllers.

## Trial results (2026-12-24, throwaway code, present detector, our old gate look)

Random courses by vision at 8 m/s:

| | Present code | With the fixes |
|---|---|---|
| Seeds 0 to 99 | 95 of 100, 17.1 s | 99 of 100, 17.1 s |
| Seeds 5000 to 5099 | 97 of 100, 17.0 s | not finished when the plan was written |

- The fixes are the way round a gate, the briefly seen gates and the slower approach to an unseen gate. Seeds 0 to 99 include races used to find the causes, so new seeds may do a little worse.
- Three known races still fail: 20, 5096 and 1046.

Tracks by vision, with a rough layout, before the slower approach was added:

| | 4 m/s | 6 m/s | 8 m/s |
|---|---|---|---|
| First online qualifier | not flown | 4 of 4, 31 s | 6 of 6, 24 s |
| California | 4 of 4, 34 s | 6 of 8 | 3 of 6 |

Without a layout, California did not finish (0 of 2 at 4 m/s) and the first qualifier finished 1 of 2 at 6 m/s.

The present detector found no gate in three pictures from the video of the official simulator.
