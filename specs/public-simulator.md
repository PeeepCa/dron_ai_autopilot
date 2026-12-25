# Spec: a small public race simulator (batch after the eighth)

## Goal

Another team installs our simulator with one command, races its own program on our tracks through the network interface, watches the drone fly in 3D, and sends us a result that we can check and list in a public table.

## Constraints

- Building starts only when batch 8 (specs/official-interface.md) is merged: this uses its real-time stand-in races.
- Everything in the earlier specs still holds. Existing commands, races and images stay the same.
- It gets its own repository, `gate-race-sim` (Josef, 2026-12-25), private until Josef makes it public. It starts with copies of our simulator files; this repository keeps its own files and does not change. Our pilot races there like any other team, through the network interface.
- The new repository starts with docs/ARCHITECTURE.md, docs/TASKS.md and CLAUDE.md, with the same working rules as here.
- No server on the internet, database or account. The only new runtime dependency is three.js (MIT), one fixed version, included as a file so that the view works offline.
- The package has the name of the repository and one command, `gate-race`. The names AI Grand Prix, Anduril, Drone Champions League and Neros are not used in the package, its tracks or its guide. The package does not contain the two competition tracks.
- The repository contains only the simulator: courses, physics, camera images, sensor errors, the network interface and the 3D view. Our pilot, detector, trained model, 3D scans and flight controller code are never put there, also not in its history. So all of it is under MIT (chosen by Josef for the simulator only, 2026-12-25).
- 3D view: `gate-race` opens a page in the browser of the same computer, on Linux, macOS and Windows. It shows the drone, the gates, the time, the gates passed and the speed, with three cameras: behind the drone, on board, and free. The page can be reached only from the same computer.
- Controls in the view, as buttons and keys: Start, Restart, Exit, camera, and the choice of track. Start begins the race once the team's program is connected. Restart begins the race again; in a ranked result it begins all 10 races again, so that nobody can keep only the good ones.
- `--no-view` runs without the page, for training and automatic tests. The view only watches: it does not change the race, and nothing from it reaches the pilot. The pilot's camera images stay as simple as they are now.
- The view also plays a stored result file.
- Interface as in batch 8: camera images on UDP 5600, MAVLink 2 on UDP 14550, commands below 100 Hz. The guide describes it completely, so that a team does not have to read our code.
- Tracks are JSON files: a name, the start position and yaw, and for each gate its centre and yaw, in the axes of this project. A bad file is refused with a message that names the fault. Three tracks of our own come with the package: easy, medium and hard. `gate-race --track FILE` flies a team's own track.
- A ranked result is 10 races on one of our three tracks, seeds 0 to 9. The seed changes mass, thrust, drag, sensor errors and the background. The ranking is by races finished, then by average time of the finished races.
- The result is one JSON file: simulator version, track, seeds, team name, each race's end and time, and every command with the physics step in which it took effect.
- `gate-race verify FILE` flies the commands again without images or network and compares the end, gates and time of each race. A result is refused if it does not match, if the version or seeds are wrong, or if the simulator ran more than 0.1 s late.
- The table is a Markdown file made from the checked result files in `results/`. Teams send a result by pull request; Josef checks and merges it.
- The table and the replays of its races can be shown as a free GitHub page.
- An automatic check on GitHub installs the package on Linux, macOS and Windows and verifies a stored race on each.

## Acceptance

- `uv run --extra dev pytest -q` -> all tests pass.
- `uv build --wheel` -> exit 0. A test searches the repository for the names listed above and for any pilot, detector, model or competition track file: none.
- In an empty folder and a new Python 3.12 environment with only the wheel: `gate-race --help` -> exit 0.
- There, `gate-race --track easy --seeds 10 --team test --out r.json`, with our pilot flying from this repository through UDP -> 10 races are run and `r.json` is written; at least 9 finish. The same with `medium` and `hard` is measured and reported.
- `gate-race verify r.json` -> `valid`, exit 0, in less than 2 minutes on 4 cores.
- The same file with one time, one command, the version or a seed changed -> `not valid` with the reason, exit 1 (one test for each).
- A track file with a missing field, a value that is not finite, a gate below the ground or two gates less than 4 m apart -> a message that names the fault, exit 2 (one test for each).
- In a real browser (Playwright, on Linux): Start, Restart, Exit and each camera work; the time and gates shown match the result; a stored result plays to its end.
- The same 10 races with and without the view open -> the simulator is never more than 0.1 s late on 4 cores.
- `gate-race table results/` -> writes the same table each time, in the right order, with our pilot as the first entry.
- The GitHub check -> passes on Linux, macOS and Windows.
- `bash scripts/check.sh` -> exit 0.
- By hand, by Josef: watch a race in the view and use the controls; follow the guide on the MacBook, from installation to a finished race with the example program.

## Out of scope

- Running other teams' programs ourselves, hidden tracks, accounts and a website. If teams come, that is a later step.
- Proof that a result was flown by camera only. The check proves that the commands really give that time on that track, not how they were found. The table says so.
- The look of the official simulator, photorealistic images and moving obstacles. Better images for the pilot's camera are a separate step.
- Flying the drone by hand.
- Several drones in one race.
- Announcing it, writing to other teams or to the organizers. Josef decides that.
- Publishing on PyPI; teams install from GitHub.

## What was tried (2026-12-25)

- Installing today's code as a package fails: `uv build --wheel` stops with an error. The project runs only from its own folder.
- Flying the recorded commands again works: 5 of 5 races (exact position, seeds 0 to 4, not in real time) ended at exactly the same time and place. With the start moved by a millionth of a metre the time stayed the same and the end moved by a millionth of a metre, so small rounding differences between computers should not matter. Not yet tried on two different computers.
- Checking one 27 s race took about 4 s, and its commands about 140 kB.
- The 3D view was tried with two recorded races of our pilot (random courses, seeds 3 and 7, by camera, up to 8 m/s). Start, pause, restart, exit and the three cameras work in Chromium, also at phone size. It showed recordings, not a running race. Smoothness was not measured on a real graphics chip.
