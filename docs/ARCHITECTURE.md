# Architecture

## Directory layout
```
autopilot/types.py       Observation, Command, Autopilot
autopilot/course.py      courses, pass/hit checks
autopilot/sim/           RotorPy link, sensor errors, scenery
autopilot/controller.py  steers from position
autopilot/estimator.py   position and gates from sightings
autopilot/pilot.py       flies by vision
autopilot/race.py        races; video.py films
autopilot/camera.py      projection, gate images
autopilot/vision/        training, detector, pose, evaluation
autopilot/dcl/           official UDP interface
autopilot/fc/            ArduPilot, Betaflight
models/                  trained detector
scripts/                 factory, benchmark
```

## Core components
- Autopilot: `step(Observation) -> Command`.
- Controller: conventional; level without exact state.
- Detector: ONNX, OpenCV.

## Data flow
race: RotorPy link -> Observation with exact state -> controller -> Command -> link

check: stand-in (real-time RotorPy) and client replace the link; no exact state

vision race: scenery + sensor errors -> detector -> pose -> estimator -> controller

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
