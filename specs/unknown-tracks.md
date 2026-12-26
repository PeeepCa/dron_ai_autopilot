# Spec: unknown tracks (tenth batch)

## Goal

The vision pilot flies a track whose layout it doesn't know, remembers the gates it found, and then races the same track with the racing line.

## Constraints

- Everything in the earlier specs still holds.
- `--no-layout` (with `--track`): the pilot gets no layout of the competition track.
- `--track wide`: new random courses. 12 gates, 6 to 30 m apart, up to 60 degrees of turn to the next gate, gates turned up to 50 degrees more. Always flown without a layout. On such a course the next gate is always at least 2 m nearer than any other gate the pilot could fly to, else nobody could know the order.
- `--learn`: every seed is flown twice. The first flight is without a layout, at 8 m/s at most and without the line. The second gets the gates found in the first as its layout, and flies with the given `--speed` and `--line`. The gates stand in the same places in both flights, the sensor errors and images differ. If the first flight fails, the seed counts as failed.
- The remembered gates come only from what the pilot saw, never from the exact course.
- Gates up to 40 m away are used (now 25 m), in flights without a layout and without the line.
- With a layout or with the line, the pilot flies as before. The usual random courses have no layout, so their races without the line change too.
- No new packages, no new training.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `race --vision --track qualifier1 --no-layout --look red --speed 8 --seeds 10` -> at least 9 of 10 finish, 28 s or less on average (now 0).
- `race --vision --track wide --look red --speed 8 --seeds 50` -> at least 45 of 50 finish (now about half at 6 m/s).
- `race --vision --learn --line --track qualifier1 --look red --speed 12 --seeds 10` -> at least 9 of 10 finish, 16.0 s or less in the second flight (14.4 s with the official layout).
- `race --vision --learn --line --track wide --look red --speed 12 --seeds 50` -> at least 40 of 50 finish both flights, 26 s or less in the second.
- As before: `race --vision --speed 8 --seeds 100` -> at least 96 of 100 (98 before); `race --vision --line --speed 10 --seeds 100` -> at least 95 of 100, 16.0 s or less; both tracks with their layout and `--line --speed 12` -> at least 9 of 10 each, 16.5 s or less on the qualifier and 18.0 s or less in California.
- Through the interface (`autopilot.dcl.race`, 10 seeds each): qualifier1 with `--no-layout` at 8 m/s, and qualifier1 with `--learn --line --speed 12` -> at least 9 of 10 finish each; wide at 8 m/s -> at least 8 of 10; commands at 50 to 99 Hz, no lost image.
- `bash scripts/check.sh` -> exit 0.

## Out of scope

- California without a layout. After its fifth gate the next one must be flown from the far side, and a gate looks the same from both sides. Only the blue track line shows the way there, and following it is a batch of its own.
- Races on the Jetson, the flight controllers and flying without attitude: not measured in this batch.
- Saving the remembered gates in a file. Season 2 has no published rules yet on how often a track may be flown.

## Trial results (2026-12-26, throwaway code, by vision, red look)

| Flight | Finished | Time |
|---|---|---|
| Pilot of batch 9, qualifier and California, no layout, 6 m/s | 0 of 8 | |
| Qualifier, no layout, 8 m/s | 8 of 8 | 25.8 s |
| Wide, no layout, 8 m/s | 23 of 24 | 37.2 s |
| Qualifier, flown twice, second at 12 m/s with the line | 7 of 8 | 14.3 s |
| Wide, flown twice, second at 12 m/s with the line | 20 of 24 | 23.6 s |
| Usual random courses, 8 m/s, normal look | 59 of 60 | |

What made the difference:

- Gates farther than 25 m were ignored, but the second leg of the qualifier is 28 m and the third 39 m.
- The distance of a gate over 25 m away is wrong by up to a third when the blue line covers its lower edge. So the place of a far gate must follow the newest sighting, and its match must allow a larger distance. Otherwise one gate becomes several.
- After its last known gate the drone stopped with its nose up and could not see a gate below it. Now it flies on up to 34 m, 8 m at a time, while it looks around.
- False gates in the memory came from early, far sightings. Only gates seen from within 10 m are kept. This rule sometimes drops a true gate (wide seed 1), so it still needs work.
