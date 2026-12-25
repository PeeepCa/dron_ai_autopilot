# Spec: a small public race simulator (batch after the eighth)

## Goal

Another team installs our simulator with one command, races its own program on our tracks through the network interface, and sends us a result that we can check and list in a public table.

## Constraints

- Work starts only when batch 8 (specs/official-interface.md) is merged: this uses its real-time stand-in races.
- Everything in the earlier specs still holds. Existing commands, races and images stay the same.
- It stays in this repository. No server, website, database or account, and no new runtime dependency.
- The package has a neutral working name, `gate-race-sim`, and one command, `gate-race`. The names AI Grand Prix, Anduril, Drone Champions League and Neros are not used in the package, its tracks or its guide. The package does not contain the two competition tracks.
- The package contains only the simulator: courses, physics, camera images, sensor errors and the network interface. Our pilot, detector, trained model, 3D scans and flight controller code are not in it.
- A licence file says which files other teams may use, and how. **Josef chooses the licence before the first task.**
- Interface as in batch 8: camera images on UDP 5600, MAVLink 2 on UDP 14550, commands below 100 Hz. The guide describes it completely, so that a team does not have to read our code.
- Tracks are JSON files: a name, the start position and yaw, and for each gate its centre and yaw, in the axes of this project. A bad file is refused with a message that names the fault. Three tracks of our own come with the package: easy, medium and hard. `gate-race --track FILE` flies a team's own track.
- A ranked result is 10 races on one of our three tracks, seeds 0 to 9. The seed changes mass, thrust, drag, sensor errors and the background. The ranking is by races finished, then by average time of the finished races.
- The result is one JSON file: simulator version, track, seeds, team name, each race's end and time, and every command with the physics step in which it took effect.
- `gate-race verify FILE` flies the commands again without images or network and compares the end, gates and time of each race. A result is refused if it does not match, if the version or seeds are wrong, or if the simulator ran more than 0.1 s late.
- The table is a Markdown file made from the checked result files in `results/`. Teams send a result by pull request; Josef checks and merges it.
- An automatic check on GitHub installs the package on Linux, macOS and Windows and verifies a stored race on each.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv build --wheel` -> exit 0. A test lists the files in the wheel: no pilot, detector, model, scan, competition track or flight controller file.
- In an empty folder and a new Python 3.12 environment with only the wheel: `gate-race --help` -> exit 0.
- There, `gate-race --track easy --seeds 10 --team test --out r.json`, with our pilot flying from the repository through UDP -> 10 races are run and `r.json` is written; at least 9 finish. The same with `medium` and `hard` is measured and reported.
- `gate-race verify r.json` -> `valid`, exit 0, in less than 2 minutes on 4 cores.
- The same file with one time, one command, the version or a seed changed -> `not valid` with the reason, exit 1 (one test for each).
- A track file with a missing field, a value that is not finite, a gate below the ground or two gates less than 4 m apart -> a message that names the fault, exit 2 (one test for each).
- `gate-race table results/` -> writes the same table each time, in the right order, with our pilot as the first entry.
- The GitHub check -> passes on Linux, macOS and Windows.
- `bash scripts/check.sh` -> exit 0.
- By hand, by Josef: follow the guide on the MacBook, from installation to a finished race with the example program.

## Out of scope

- Running other teams' programs ourselves, hidden tracks, accounts and a website. If teams come, that is a later step.
- Proof that a result was flown by camera only. The check proves that the commands really give that time on that track, not how they were found. The table says so.
- The look of the official simulator, photorealistic images and moving obstacles.
- Several drones in one race.
- Announcing it, writing to other teams or to the organizers. Josef decides that.
- Publishing on PyPI; teams install from GitHub.

## What was tried (2026-12-25)

- Installing today's code as a package fails: `uv build --wheel` stops with an error. The project runs only from its own folder.
- Flying the recorded commands again works: 5 of 5 races (exact position, seeds 0 to 4, not in real time) ended at exactly the same time and place. With the start moved by a millionth of a metre the time stayed the same and the end moved by a millionth of a metre, so small rounding differences between computers should not matter. Not yet tried on two different computers.
- Checking one 27 s race took about 4 s, and its commands about 140 kB.
