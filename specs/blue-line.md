# Spec: follow the blue line (eleventh batch)

## Goal

The vision pilot finishes the California track without its layout. It looks at the blue track line behind a gate to know if the way goes on there or comes back.

## Constraints

- Everything in the earlier specs still holds.
- The new rules work only without a layout and without `--line`. With either, every command stays as it is now.
- The pilot uses only the images and its own estimate, never the exact course.
- Where no blue line can be seen, as on the usual random courses, the pilot flies on as now.
- A gate behind which the line stops is turned round and flown again from the other side, once per gate and never at the first gate.
- Of two gates on top of each other (less than 1.2 m apart sideways, 2 to 3.5 m in height), the upper one is flown first, then the lower one straight back.
- The first gate is at most 30 degrees off the direction the drone faces at the start.
- `--track hall`: the indoor track of our simulator gate-race-sim, 10 gates.
- No new packages, no new training, no races on the Jetson.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `race --vision --track california --no-layout --look red --speed 8 --seeds 50` -> at least 40 of 50 finish, 26 s or less on average (now 0).
- `race --vision --learn --line --track california --look red --speed 12 --seeds 20` -> at least 13 of 20 finish both flights, 19 s or less in the second.
- `race --vision --track hall --no-layout --look red --speed 8 --seeds 10` -> at least 9 of 10 finish, 18 s or less (now 0 of 4).
- As before: qualifier1 with `--no-layout` at 8 m/s -> at least 9 of 10, 28 s or less; wide at 8 m/s -> at least 45 of 50; qualifier1 with `--learn --line --speed 12` -> at least 9 of 10, 16.0 s or less; usual random courses at 8 m/s -> at least 96 of 100.
- Through the interface (`autopilot.dcl.race`, 8 m/s, `--no-layout`, 10 seeds each): California -> at least 7 of 10, hall -> at least 8 of 10; commands at 50 to 99 Hz, no lost image.
- `bash scripts/check.sh` -> exit 0.

## Out of scope

- Steering along the line itself. It only answers whether the way goes on behind a gate.
- The flight controllers, the Jetson and flying without attitude.
- The track `hard` of gate-race-sim.

## Not known

- How the official line looks at California's sixth gate. Ours is a curve we made up: it reaches 1.3 m behind the gate and comes back. If the official line turns wider, the pilot will not turn back there.
- If the rules allow a first pass from the wrong side. Our judge does not count it and does not punish it.
- California's order and heights come from another team's notes.

## Trial results (2026-12-26, throwaway code, by vision, red look)

| Flight | Pilot now | Trial | Time |
|---|---|---|---|
| California, no layout, 8 m/s (6 m/s for the pilot now) | 0 of 4 | 17 of 20 | 24 s |
| California, flown twice, second at 12 m/s with the line | not flown | 5 of 7 | 17.8 s |
| Hall, no layout, 8 m/s | 0 of 4 | 4 of 4 | 16.4 s |
| Qualifier, no layout, 8 m/s (earlier version of the trial) | 10 of 10 | 4 of 4 | 24.4 s |
| Wide, 8 m/s (earlier version of the trial) | 49 of 50 | 11 of 12, the same seed fails now | |
| Usual random courses, 8 m/s, normal look | 99 of 100 | 24 of 24 | |

What the trials showed:

- The share of blue is taken from points 1.5 to 3.5 m behind the gate, 60 degrees to each side, seen through the opening or past the frame. Images from 2 to 5 m before the gate count, from up to 7 m if there are fewer than two nearer ones.
- The line stops if the share is under 0.15 straight on and under 0.35 on the slope to the next gate, and over 0.5 on some slope. With 0.22 the pilot also turned back at the seventh gate.
- Near a gate the line is level, so the slope there is 7.5 times the height difference over the square of the distance. The plain slope made the qualifier fail in all 8 races.
- A blue wall was once taken for the line, so there must be over 0.5 on some slope.
- Not solved: in about 3 of 20 races the sixth gate leaves the image too early or is judged wrongly.
