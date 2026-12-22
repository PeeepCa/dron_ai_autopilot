# Architecture

## Directory layout
```
autopilot/types.py       Observation, Command, Autopilot contract
autopilot/course.py      random gate courses, pass/hit checks
autopilot/sim/           RotorPy link: axes, IMU, randomisation
autopilot/controller.py  exact-state controller
autopilot/race.py        races by seed; video.py saves one
autopilot/camera.py      projection, plain gate images
autopilot/dcl/           vision packets, stand-in, client, check
scripts/                 factory scripts, RotorPy benchmark
```

## Core components
- Autopilot: `step(Observation) -> Command`; same code in both paths.
- Controller: conventional; without exact state it only holds level.
- Stand-in: RotorPy in real time behind the official UDP interface.

## Data flow
race: course -> RotorPy link -> Observation with exact state -> controller -> Command -> link

check: stand-in -> MAVLink and JPEG/UDP -> client -> Observation -> controller -> Command -> MAVLink

## Constraints
- Python 3.10+, managed with `uv`.
- Runs on Linux (x86_64, Jetson); no Linux-only code in `autopilot/`, so it can move to Windows later.
- Interfaces use NED world and forward-right-down body axes.
- Exact position is never used outside our simulator.
- Git 2.5+ (worktrees).
- Task IDs are `T<n>`; branches are `task/T<n>`; worktrees live in `../wt/`.
- Task lines read `- [ ] T<n>: <task> | files: <paths> | verify: `<cmd>` -> <expected>`; `wt-done.sh` finds them by `T<n>:`.
- Git `user.name` and `user.email` must be set (`wt-done.sh` makes a merge commit).
- Tasks whose `files:` lists overlap never run in parallel.
- docs/TASKS.md is edited only on main.
- Implementers never edit verify commands or their tests unless the task says so.
