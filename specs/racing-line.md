# Spec: racing line (ninth batch)

## Goal

The vision pilot flies one smooth, quick line through the next gates instead of lining up with one gate at a time, at up to 12 m/s.

## Constraints

- Everything in the earlier specs still holds. Without the new option every race gives the same result as before.
- The new option is `--line`. With it `--speed` goes up to 12 m/s, without it the limit stays 8.
- The line is a chain of curves between gates. The planner looks up to 3 gates ahead and picks the direction and speed at each gate that give the shortest time, within a limit on acceleration and speed. The curves keep clear of the frames of both gates of each leg and of the ground.
- The line is planned again when a gate comes into view or turns out to stand elsewhere, and when a clearly quicker one is found.
- Only gates the pilot has seen, or the rough layout of a competition track, may be used. Never the exact position.
- When no next gate is known, the present behaviour takes over: slow down, look around.
- Planning must not hold up the commands: they stay at 60 Hz, also on the Jetson at 50 W.
- No new packages, no new training, no learned controller.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `race --vision --line --speed 10 --seeds 100` -> at least 95 of 100 finish, 16.0 s or less on average (now 17.1 s at 8 m/s).
- `race --vision --line --track qualifier1 --look red --speed 12 --seeds 10` -> at least 9 of 10 finish, 16.5 s or less (now 24.3 s).
- `race --vision --line --track california --look red --speed 12 --seeds 10` -> at least 9 of 10 finish, 18.0 s or less (now 23.5 s).
- `race --vision --speed 8 --seeds 100` -> 98 of 100 finish, as before.
- The three groups with `--line` through the interface (`autopilot.dcl.race`, 10 seeds each) -> at least 9 of 10 finish each, commands at 50 to 99 Hz, no lost image.
- By hand, on the Jetson at 50 W: 5 races through the interface with `--line`, reported.
- `bash scripts/check.sh` -> exit 0.

## Out of scope

- The line through the flight controllers and without attitude: measured and reported, without a limit.
- Competition tracks without a known layout. In the final of 2026 the teams had no track map, so this is the next step to propose.
- Real drones. The acceleration limits fit our simulated drone (thrust 4 times its weight).

## What limits us now

More top speed alone does not help on twisty courses, even with the exact position: random courses take 16.1 s at 8 m/s and 15.9 s at 15 m/s, California 23.6 and 24.4 s. Only the straight first qualifier gets quicker, from 24.4 to 16.6 s.

## Trial results (2026-12-25, throwaway code)

With the exact position, seeds 1000 to 1015:

| | Random | First qualifier | California |
|---|---|---|---|
| Now, 8 m/s | 16 of 16, 16.1 s | 16 of 16, 24.4 s | 16 of 16, 23.6 s |
| Line, 10 m/s | 16 of 16, 13.7 s | 16 of 16, 18.4 s | 16 of 16, 19.0 s |
| Line, 12 m/s | 15 of 16, 12.3 s | 16 of 16, 15.7 s | 16 of 16, 17.0 s |

By vision (tracks 12 seeds, random 24, from seed 1000):

| | Random | First qualifier | California |
|---|---|---|---|
| Line, 10 m/s | 20 of 24, 15.6 s | 12 of 12, 18.4 s | 9 of 12, 19.6 s |
| Line, 12 m/s | 20 of 24, 14.2 s | 10 of 12, 15.7 s | 11 of 12, 17.2 s |

- On random courses most failures at 12 m/s begin when the drone passes a gate and knows no next one: the trial code then coasted on for up to 14 s instead of looking around.
- All 4 California failures are on the way from the upper to the lower half of the double gate.
- Before the curves kept clear of the frames, the U-turn to California's sixth gate hit its frame.
- One plan took 23 ms on our PC. That is longer than the 16.7 ms between two commands.
