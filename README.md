# Drone autopilot

An autopilot for a racing drone. The goal is the AI Grand Prix drone race. The same autopilot code is used in two places:

- **Our simulator:** it uses RotorPy physics and flies random courses with 10 gates (or harder ones with 12, see [Unknown tracks](#unknown-tracks)). It can also draw the pictures from 3D scans of real places (see [Real places](#real-places)) and fly the layouts of two competition tracks (see [Competition tracks](#competition-tracks)).
- **A stand-in:** our own program that imitates the UDP interface (MAVLink and camera packets) of the official simulator. Behind it runs our simulator, and it can fly races in real time (see [Races through the interface](#races-through-the-interface)). It is not the official simulator.

## Present limits

Please read these first.

- The autopilot flies through gates only in our simulator, directly or through the stand-in. The normal race gets the **exact position** of the drone and the **map of the gates**. The vision race gets no position, and only a rough layout on the [competition tracks](#competition-tracks), which can be left out (see [Unknown tracks](#unknown-tracks) and [Flying by vision](#flying-by-vision)).
- Through the stand-in, it flies races by vision. It gets no position. The stand-in check is different: there the drone only holds level, and the check tests the connection, timing and message format, not flying.
- **Flying by vision works only with our simulator.** Its sensor errors are our own assumptions. It is **not proven** with real cameras, real motion blur, a rolling shutter or the official simulator. The normal top speed is 4 m/s; up to 8 m/s is an option (see [Fast flight and GPU](#fast-flight-and-gpu)), and up to 12 m/s with `--line` (see [Racing line](#racing-line)). There is no learned controller.
- ArduPilot and Betaflight fly only as programs on the PC, against our physics (see [Flight controllers](#flight-controllers)). No real board has been used.
- Outside the vision race, the camera pictures of our simulator are plain drawings of gates and IMU data has no noise.
- On the [competition tracks](#competition-tracks) only the layout is real. The gates are our own drawings, and the physics is ours.
- In [real places](#real-places) only the pictures are real scans. The flights are still simulated.
- Some drone and course values are our own guesses (see [docs/DECISIONS.md](docs/DECISIONS.md)).
- It is not tested with the official simulator (we do not have it) and has never flown real hardware. The detector was tested on real racing photos, with limits (see [Gate detector](#gate-detector)).
- **Windows is not set up and not tested.**

## Setup on Linux

You need git and [uv](https://docs.astral.sh/uv/). Python must be 3.10 or newer. In the project folder:

```
uv sync --extra dev
```

## Setup on the Jetson

This was run on a Jetson AGX Orin with JetPack 7.2.2 (Ubuntu 24.04, 50 W mode). **Use Python 3.12.** With Python 3.10, `uv.lock` gives an older torch (2.14.1), which warned that it does not support this GPU.

```
uv run --python 3.12 --extra dev --extra train pytest -q
```

This makes the environment, with the standard torch from PyPI, and runs the tests. Later commands keep Python 3.12, so the commands below work as on Linux.

Measured there:

- The check ran for 60 s: 1800 frames, 0 lost, commands at 60.0 Hz. 8 of 8 races finished.
- The zero-thrust test and the vision tests pass.
- Two speed tests in `tests/test_scenery.py` fail, because drawing the simulated pictures is slower there: 17.4 ms (limit 15 ms) and 42.5 ms (limit 20 ms). This concerns the simulator, not the autopilot.
- Benchmark, drone steps per second: GPU 19,035 (1,024 drones), 74,393 (4,096) and 236,433 (16,384); CPU 35,580 (1,024).

To run the detector on the GPU, add `--extra gpu` to every command that has `--gpu`:

```
uv run --python 3.12 --extra gpu python -m autopilot.race --vision --speed 8 --gpu --seeds 1
```

The first such run downloads ONNX Runtime and NVIDIA's CUDA packages (licences: [DISCLOSURE.md](DISCLOSURE.md)). On the Jetson (one race, seed 0) it finished in 17.2 s with 24.1 ms per picture; without `--gpu` 31.6 ms (measured before the softer braking).

## Commands

These commands are for Linux and the Jetson. The video commands in this table have not been run on the Jetson.

| Task | Command |
|---|---|
| Race | `uv run python -m autopilot.race --seeds 3` |
| Video | `uv run python -m autopilot.video --seed 0 --out /tmp/flight.mp4` |
| Race by vision | `uv run python -m autopilot.race --vision --seeds 4` |
| Video by vision | `uv run python -m autopilot.video --vision --seed 0 --out /tmp/vision.mp4` |
| Fast race by vision | `uv run python -m autopilot.race --vision --speed 8 --seeds 4` |
| Fast video | `uv run python -m autopilot.video --vision --speed 8 --seed 0 --out fast.mp4` |
| Track by vision | `uv run python -m autopilot.race --vision --track california --look red --speed 6 --seeds 4` |
| Race by vision without attitude | `uv run python -m autopilot.race --vision --no-attitude --speed 6 --seeds 4` |
| Racing line by vision | `uv run python -m autopilot.race --vision --line --track qualifier1 --look red --speed 12 --seeds 4` |
| Wide course, no layout | `uv run python -m autopilot.race --vision --track wide --look red --speed 8 --seeds 4` |
| Track without its layout | `uv run python -m autopilot.race --vision --track qualifier1 --no-layout --look red --speed 8 --seeds 4` |
| Unknown track, flown twice | `uv run python -m autopilot.race --vision --learn --line --track wide --look red --speed 12 --seeds 4` |
| Race through the interface | `uv run python -m autopilot.dcl.race --speed 8 --seeds 4` |
| Check | `uv run python -m autopilot.dcl.check --seconds 60` |
| Stand-in | `uv run python -m autopilot.dcl.standin --seconds 5 --seed 0` |
| Benchmark | `uv run --extra batched python scripts/bench_rotorpy.py --drones 1024 --steps 200` |
| Video with detector | `uv run python -m autopilot.video --seed 0 --detect --out /tmp/detect.mp4` |
| Evaluate detector | `uv run python -m autopilot.vision.evaluate --images 500` (also with `--look red`) |
| Train detector | `uv run --extra train python -m autopilot.vision.train --minutes 45 --real data/real --out data/gates.onnx` |
| Tests | `uv run --extra dev pytest -q` |

- **Race** flies seeds 0 to N-1. A seed fixes the course and small changes of mass, thrust and drag. A race fails if the drone hits a gate or the ground, or after 8 minutes of simulated time. It prints each failed seed and then `finished X/N`. The full acceptance run uses `--seeds 100` and takes much longer.
- **Video** flies one race and saves the drone's camera view (640x360, 30 fps). With `--vision` it shows the gates the pilot found and its position error. The picture is the one the pilot looked at last, about 0.1 s older than the text.
- **Check** starts the stand-in and the client together. It fails if camera frames are lost, too few frames arrive, or the command or heartbeat rate is wrong.
- **Stand-in** runs alone and sends data to `127.0.0.1` (MAVLink to port 14550, camera to port 5600). At the end it prints one line of JSON. With no client, the command count is 0. Use `--help` to see how to change the host and ports.
- **Benchmark** measures how fast many simulated drones run at once. It uses the GPU (CUDA) if there is one, else the CPU. The first run downloads torch, which is large.

## Flying by vision

The pilot gets only camera pictures, motion sensor data (accelerometer and gyro) and attitude, if it is sent. It gets no position, gate map or gate count (on the [competition tracks](#competition-tracks) it gets a rough layout, unless it flies [without one](#unknown-tracks)).

It finds whole and partly visible gates in each picture. It combines them with the motion data to estimate its own position and remember the gates. It picks the next gate ahead, and the same controller as in the normal race steers to it. If it knows no next gate, it turns left and right to look for one (without a layout and without `--line` it also flies on, see [Unknown tracks](#unknown-tracks)). If it comes to a gate too far from the middle, it flies round and tries again. It slows down towards a near gate that it has not seen for 0.7 s.

The vision race adds these errors. The official documents give no figures, so **they are our assumptions**:

- Accelerometer: constant error up to 0.2 m/s² per axis, noise 0.3 m/s². 1% of samples are corrupt (not a number, or anywhere within 150 m/s²).
- Gyro: constant error up to 0.01 rad/s per axis, noise 0.02 rad/s.
- Attitude: constant tilt and heading error up to 0.5 degrees per axis.
- Pictures arrive 67 ms late. They have patterned backgrounds (in [real places](#real-places), the scan; with `--look red`, a dark world with red gates and a blue track line), random gate colours, blur, noise, changing brightness and JPEG compression.
- For 1 s, starting 3 to 20 s into the race, no gate is visible.

With `--no-attitude` the pilot gets no attitude. The drone first stands still for 1 s. The pilot finds its tilt from gravity, then follows its turning with the gyro and corrects it with the gates it sees. It knows which way it faces at the start. This needs `--vision` and does not work with `--place`. **Measured on a 4-core Linux PC** at 6 m/s with the detector of 2026-12-24: 99 of 100 races finished, in 20.0 s on average. At 8 m/s with the new detector: 39 of 40, in 17.0 s.

Pictures that are steeply rolled (more than about 34 degrees) are turned upright before the detector sees them.

A vision race fails after 120 s of simulated time. For each seed it prints the result, the gates passed, the time and the position error. At the end it prints the share of finished races and the time per picture.

The acceptance run passes if at least 95% of the races finish:

```
uv run python -m autopilot.race --vision --seeds 100
```

It takes about 30 minutes on 4 CPU cores. When tuning, add `--start 1000` to use other seeds, so that seeds 0 to 99 stay for acceptance.

The controller brakes before a gate only as much as it needs to come within 0.3 m of the gate's centre line. Within 0.3 m it does not brake.

**Measured on Linux (x86_64) at 4 m/s: 20 of 20 races finished** (seeds 0 to 19). The drone steers by gates it has just seen, so the position error matters less than it looks. A race repeats exactly only with the same Python and package versions; tiny rounding differences can change a race.

With `--seeds 1`, the vision race uses all cores for the detector, so its time per picture shows what the computer can do. Several races share the cores.

Details: [specs/fly-by-vision.md](specs/fly-by-vision.md).

## Fast flight and GPU

- `--speed V` sets the top speed, from 2 to 8 m/s (to 12 m/s with `--line`). It needs `--vision`, except in `autopilot.dcl.race`, which always flies by vision. The drone may tilt more at higher speeds (up to 55 degrees at 8 m/s, 62 with `--line`). Pictures are also blurred by the drone's own turning, for an exposure time of 10 ms (**our assumption**). Without `--speed`, the speed is 4 m/s and this blur is off; in `autopilot.dcl.race` it is always on.
- `--gpu` runs the detector with CUDA. It needs `--vision`, except in `autopilot.dcl.race`. It needs the extra `gpu` and Python 3.11 or newer, on Linux. If CUDA cannot be used, the program stops with an error. It was tried only on the Jetson.
- Both options work with `autopilot.race`, `autopilot.fc.race` and `autopilot.dcl.race`. The video has `--speed` only.

**Measured on a 4-core Linux PC** with `uv run python -m autopilot.race --vision --speed 8 --seeds 100` and the new detector: **99 of 100 races finished**, 17.1 s on average.

Through the flight controllers at 6 m/s (seeds 0 to 9, `autopilot.fc.race --vision --speed 6`): **ArduPilot 10 of 10, Betaflight 10 of 10**, measured with the detector of 2026-12-24. These race times include a wait on the start stand, so they are not comparable with the times above.

**Do not use 8 m/s through a flight controller**; 6 m/s is the speed we require there. With the old braking, 8 m/s finished 4 of 10 (ArduPilot) and 7 of 10 (Betaflight).

**Measured on a Jetson AGX Orin** (highest power mode, MAXN, 30 pictures per second), median time per picture:

| | CPU | GPU |
|---|---|---|
| Network | 17.0 ms | 9.9 ms |
| Network and finding the gates | 17.5 ms | 14.1 ms |

CPU and GPU found the same number of gates in 50 pictures.

**Not proven:** real cameras, real motion blur, a rolling shutter, and running in real time at 8 m/s on the Jetson.

Details: [specs/fly-faster.md](specs/fly-faster.md).

## Competition tracks

`--track NAME` flies the layout of a real track of the 2026 season:

- `qualifier1`: the first online qualifier, 6 gates, about 160 m, downhill. Another team read the positions out of the official simulator.
- `california`: the physical qualifier, 10 gates and 11 passes in one lap. One gate is double and is flown twice. The table is from the organizers, as another team wrote it down.

`--look red` draws red gates with white marks in a dark world, similar to the official simulator. It also draws a blue track line, as in a video of the official simulator. The line leads from the start through the lower part of every gate opening. The pilot does not steer by it.

In `autopilot.race` and `autopilot.video`, both options need `--vision` and do not work with `--place`. `autopilot.dcl.race` has them too.

```
uv run python -m autopilot.race --vision --track california --look red --speed 6 --seeds 10
uv run python -m autopilot.video --vision --track california --look red --speed 6 --seed 0 --out lap.mp4
```

Here the pilot knows the **rough layout** before the start. The real gates stand up to 0.5 m sideways, 0.2 m in height and 0.08 rad from it, different for each seed. It gets no position.

**Measured on a 4-core Linux PC**, red look with the track line, new detector, seeds 0 to 9:

| Track | Speed | Finished | Time on average |
|---|---|---|---|
| `qualifier1` | 8 m/s | 10 of 10 | 24.3 s |
| `california`, one lap | 6 m/s | 10 of 10 | 25.9 s |
| `california`, one lap | 8 m/s | 10 of 10 | 23.5 s |

**Not proven:**

- We do not know if the pilot may know the layout in the next season. California is not proven without it (see [Unknown tracks](#unknown-tracks)).
- Some details of the layouts are uncertain: if the positions of `qualifier1` are the middle of the opening, and the heights and the order at the double gate of `california`.
- The gates and the world are our own drawings. The detector finds the near gate in all three pictures we have from a video of the official simulator.
- The tracks were not flown through the flight controllers.

Details: [specs/real-tracks.md](specs/real-tracks.md).

## Unknown tracks

For a track whose layout the pilot does not know. All three options need `--vision` in `autopilot.race` and work in `autopilot.dcl.race`.

- `--track wide`: new random courses with 12 gates, 6 to 30 m apart, with sharper turns. They never have a layout. The video has it too.
- `--no-layout` (with `--track`): the pilot gets no layout of the track. The video has it too.
- `--learn` (with `--track`): each seed is flown twice. The first flight has no layout and no line, at `--speed` but 8 m/s at most. The second gets the gates the pilot learned as its layout, with your `--speed` and `--line`. The course is the same, the sensor errors and images differ. If the first flight fails, the seed counts as failed. The result and time are the second flight's. The gates are not saved in a file. Not with `--no-layout`.

**Without a layout, the new search is used only without `--line`. So fly an unknown track with `--learn`.** The new search uses gates up to 40 m away (else 25 m), looks farther to each side and flies on while it looks. The usual random courses have no layout either, so their races without `--line` use it too. Only the race at 8 m/s in our simulator was measured again (99 of 100). The other results on random courses without `--line` (4 m/s, no attitude, interface, flight controllers, Jetson) are from before the new search.

```
uv run python -m autopilot.race --vision --track wide --look red --speed 8 --seeds 50
uv run python -m autopilot.race --vision --learn --line --track wide --look red --speed 12 --seeds 50
```

**Measured in our simulator**, by vision, red look:

| Course | How | Finished | Time on average |
|---|---|---|---|
| `qualifier1` | no layout, 8 m/s | 10 of 10 | 24.5 s |
| `wide` | 8 m/s | 49 of 50 | 36.9 s |
| `qualifier1` | `--learn --line`, 12 m/s | 10 of 10 | 14.3 s (second flight) |
| `wide` | `--learn --line`, 12 m/s | 46 of 50 | 24.0 s (second flight) |

Through the interface (`autopilot.dcl.race`, seeds 0 to 9):

| Course | How | Result |
|---|---|---|
| `qualifier1` | `--no-layout`, 8 m/s | 10 of 10, 24.8 s |
| `qualifier1` | `--learn --line`, 12 m/s | 9 of 10, 14.2 s (second flight) |
| `wide` | 8 m/s | 9 of 10, 37.2 s |

**Not proven:**

- California without a layout. Its sixth gate must be flown from the far side, and only the blue track line shows this. The pilot does not follow that line.
- Places (`--place`) and flight controllers. Their races use the new search too and were not measured.
- The Jetson.
- Flying without attitude with far gates.
- That the rules allow a flight before the race. This is our assumption.

Details: [specs/unknown-tracks.md](specs/unknown-tracks.md).

## Racing line

Without `--line`, the drone flies from gate to gate. With `--line`, the pilot plans one smooth path through up to 3 gates ahead and follows it, up to 12 m/s. It plans again when a gate appears or moves in its estimate.

`--line` works with `autopilot.race`, `autopilot.video` (both need `--vision`) and `autopilot.dcl.race`. It does not work with `autopilot.fc.race`.

```
uv run python -m autopilot.race --vision --line --speed 10 --seeds 100
uv run python -m autopilot.video --vision --line --track california --look red --speed 12 --seed 0 --out line.mp4
uv run python -m autopilot.dcl.race --line --track qualifier1 --look red --speed 12 --seeds 10
```

**Measured on a 4-core Linux PC**, tracks with the red look:

| Course | Top speed | `autopilot.race` | Through the interface | Without the line, 8 m/s |
|---|---|---|---|---|
| Random | 10 m/s | 95 of 100, 15.1 s | 37 of 40, 15.1 s | 99 of 100, 17.1 s |
| `qualifier1` | 12 m/s | 10 of 10, 14.4 s | 10 of 10, 14.4 s | 10 of 10, 24.3 s |
| `california`, one lap | 12 m/s | 10 of 10, 17.5 s | 10 of 10, 17.7 s | 10 of 10, 23.5 s |

- **The line is faster but less safe on random courses**, where the pilot does not know the gates before the start: 8 of these 140 races crashed or got lost.
- Our limit through the interface was 9 of 10 on seeds 0 to 9. **It was missed: 8 of 10.** Seeds 1000 to 1029 finished 29 of 30.
- Two causes of the failures: the detector sees a gate too late or not at all, or the drone cannot tilt fast enough for a sharp turn right after a gate.

Without attitude messages (`autopilot.race --vision --line --no-attitude`): `qualifier1` at 12 m/s 9 of 10 in 14.4 s, `california` at 12 m/s 10 of 10 in 17.8 s, but random courses at 10 m/s **only 23 of 30**.

**On a Jetson AGX Orin at 50 W**, through the interface: `qualifier1` at 12 m/s 3 of 3 in 14.3 s, random courses at 10 m/s 2 of 2 in 15.2 s, commands at 59.4 to 59.9 Hz. This was measured shortly before the last change, which lets the drone turn harder after a gate.

**Not proven:**

- Real drones. To follow the path, the pilot uses the drag and lift of our simulated drone.
- That the official rules allow the way to California's sixth gate: the drone may fly back through the opening of the gate it has just passed.
- Flight through a flight controller. **It does not work yet:** in a trial at 8 m/s on random courses, ArduPilot finished 0 of 5, crashing before the first gate, and Betaflight 2 of 5. `autopilot.fc.race` therefore has no `--line`.

Details: [specs/racing-line.md](specs/racing-line.md).

## Races through the interface

`autopilot.dcl.race` flies races the way the official simulator would be flown. It starts the stand-in and the client. They talk only over UDP: camera pictures and motion data one way, body rates and thrust back. It runs in real time.

```
uv run python -m autopilot.dcl.race --speed 8 --seeds 20
uv run python -m autopilot.dcl.race --track qualifier1 --look red --speed 8 --seeds 10
uv run python -m autopilot.dcl.race --no-attitude --track california --look red --speed 6 --seeds 10
```

- The other options are `--start N`, `--gpu`, `--no-layout` and `--learn` (see [Unknown tracks](#unknown-tracks); with `--learn` both flights are checked). The speed is 4 m/s without `--speed`.
- `--no-attitude`: the stand-in sends no attitude messages, and the pilot works out the attitude itself. Without this option the pilot uses the messages.
- The stand-in alone knows the exact position and decides if a race is finished. The drone stands still until the first command.
- The detector works beside the commands, so they keep coming at 60 Hz.
- Run one race command at a time. In a trial, two at once were too much for a 4-core PC.
- The program exits 0 only if at least 90% of the races finish, no picture is lost, commands come at 50 to 99 Hz, the stand-in is never more than 100 ms late, and it skips at most 10% of the pictures of a race. It skips pictures when drawing them is too slow.
- Because the races run in real time, they do not repeat exactly.

**Measured on a 4-core Linux PC**, one race after another. Commands came at 60.0 Hz and no picture was lost:

| Course | Attitude messages | Speed | Finished | Time on average |
|---|---|---|---|---|
| Random | yes | 8 m/s | 20 of 20 | 17.4 s |
| `qualifier1`, red | yes | 8 m/s | 10 of 10 | 24.3 s |
| `california`, red | yes | 6 m/s | 10 of 10 | 26.0 s |
| Random | no | 6 m/s | 10 of 10 | 20.3 s |
| `qualifier1`, red | no | 6 m/s | 10 of 10 | 31.3 s |
| `california`, red | no | 6 m/s | 10 of 10 | 26.0 s |

**On a Jetson AGX Orin at 50 W**, `--speed 6 --seeds 5`: 5 of 5 races finished, 20.5 s on average, commands at 59.7 to 59.9 Hz, no picture lost, at most 12 skipped per race.

**Not proven:**

- The official simulator. We do not have it.
- How it is armed, started and reset. The program does none of this.
- Its thrust at hover and how it reacts to body rates.
- That round 2 of 2026 sent no attitude. The specification lists the message; only two teams wrote that it was missing.
- That the drone stands still before the start and that its heading there is known. Both are our assumptions.
- More on the Jetson: only five random courses at 6 m/s and the five races with `--line` were flown there, all with attitude messages. `california` and `--no-attitude` were not.

Details: [specs/official-interface.md](specs/official-interface.md).

## Races in gate-race-sim

[gate-race-sim](https://github.com/PeeepCa/gate-race-sim) is our public simulator with a 3D view. It has no autopilot inside. `autopilot.dcl.join` flies ours in it, race after race, until Ctrl-C. Start the simulator in one terminal and the autopilot in another, in either order. Then press Start on the page:

```
uv tool install --python 3.12 git+https://github.com/PeeepCa/gate-race-sim   # once
gate-race
uv run --python 3.12 python -m autopilot.dcl.join                            # second terminal
```

It also works on a Mac: one race on `easy` at GitHub on macOS 15 (Intel), 8 of 8 gates in 13.3 s. That computer was too slow for real time (9 s late). With Python 3.15 the installation fails on Apple chips, because a needed package has no ready file for it; so both commands name 3.12.

This flies by camera only, at 8 m/s. With `--track-file FILE` the autopilot also knows where the gates of that track are, and flies the racing line, up to `--speed 12`. Choose the same track on the page.

| track | without the track file, 8 m/s | with it, 8 m/s | with it, 12 m/s |
| --- | --- | --- | --- |
| easy | 10 of 10, 13.0 s | not flown | not flown |
| medium | 10 of 10, 17.0 s | not flown | not flown |
| hard | 0 of 10 (before batch 10) | 10 of 10, 20.2 s | 2 of 3, 17.0 s |
| hall (indoor) | 7 of 10, 15.9 s (before batch 10) | 10 of 10, 14.0 s | not flown |

Measured in real time on a 4-core Linux computer with version 0.3.0 (the last column with 0.2.0, which has the same physics and images).

**Learning.** With `--learn` the autopilot flies by camera only until it finishes a race, at 8 m/s at most. Then it remembers the gates it found and races through them at `--speed`. After two failed races in a row it learns again. Choose more than 1 race on the page:

```
uv run --python 3.12 python -m autopilot.dcl.join --learn --speed 12
```

**Tracks of the 2026 competition.** They are in `tracks/`, not in the public simulator. This puts them into its menu:

```
gate-race --tracks tracks
```

`qualifier1` opens in the location neon, `california` in the hall. California cannot be learned: after gate 5 the next gate must be flown from its far side, and the camera cannot see that. Give the autopilot its file: `--track-file tracks/california.json`.

| track | option | races | result |
| --- | --- | --- | --- |
| qualifier1 | `--learn --speed 12` | 4 | learned in race 1 (23.1 s), then 13.8 s, 4 of 4 finished |
| hard | `--learn --speed 12` | 5 | two races failed, learned in race 3 (24.1 s), then 16.9 s |
| hall | `--learn --speed 12` | 5 | one race failed, learned in race 2 (15.7 s), then 12.1 s |
| california | `--track-file`, 8 m/s | 3 | 3 of 3, 19.1 s |

These are few races, so the share of finished races is only a first sign. The camera images look the same in every location; neon changes only what you see.

## Real places

`--place NAME` draws the pictures from a 3D scan of a real place (3D Gaussian splatting): `train`, `truck` or `playroom`. Our gates are drawn into them, and nearer things of the scan hide them. It works with `autopilot.race` and `autopilot.video`, only with `--vision`. A race has 7 gates, and the seed lays the course through the free air of the scan.

You need:

- Linux, Python 3.11 or newer and the extra `places`.
- An NVIDIA chip. The first use of gsplat compiles its CUDA code, which needs the CUDA compiler `nvcc` and takes about 5 minutes.
- The scans. They are not in this repository. Download each from the `url` in `places/<name>.json` and save it as `$PLACES_DIR/<name>.ply`. The program checks the file against the `sha256` in the same file.

```
export PLACES_DIR=~/places
uv run --python 3.12 --extra places python -m autopilot.race --vision --speed 6 --place train --seeds 10
uv run --python 3.12 --extra places python -m autopilot.video --vision --speed 6 --place train --seed 0 --out place.mp4
```

**Measured on a Jetson AGX Orin** (50 W mode), 7 gates, 6 m/s, seeds 0 to 9, with the pilot and detector of 2026-12-24. The newer ones have not been flown there:

| Place | Finished | Drawing, per picture |
|---|---|---|
| train | 10 of 10 | 12 ms |
| truck | 9 of 10 | 17 ms |
| playroom | 9 of 10 | 20 ms |

In both failed races the drone nearly stopped, saw the next gate only in part or not at all, lost its exact position and then hit the gate.

**Not proven:**

- The scan is only a picture: the drone cannot crash into its objects, and the courses keep away from them.
- Our gates are drawn in. There are no real gates in the scans.
- There are only three scans, and they are known public ones. Nothing is known about other places. Their size in metres is our assumption.
- The flights are simulated.
- The detector was not trained on such places. The detector of 2026-12-24 saw false gates in playroom.

Details: [specs/real-places.md](specs/real-places.md).

## Flight controllers

The same autopilot can fly our courses through the real software of ArduPilot (Copter-4.7.3) or Betaflight (2026.12.2). Both run as programs on the PC and drive the four motors of our simulated drone.

Build both once. This needs git, uv, make, a C/C++ compiler and a network connection. It takes about 10 to 20 minutes and 1.2 GB in `../fc`, beside the project folder:

```
bash scripts/build_fc.sh
```

Then race. `--fc` is `ardupilot` or `betaflight`:

```
uv run python -m autopilot.fc.race --fc ardupilot --seeds 10
uv run python -m autopilot.fc.race --fc ardupilot --vision --seeds 10
uv run python -m autopilot.fc.race --fc ardupilot --cut 14 --seeds 1
```

- Races run one after another. `--start N` sets the first seed. Run only one Betaflight race at a time, because its ports are fixed.
- By exact position, all races must finish. With `--vision`, at least 90% must finish. The sensors have the constant errors and noise listed above and pictures are 67 ms late, but there are no corrupt samples and no second without gates.
- `--cut S` stops all commands after S seconds. It passes if the drone is then on the ground or its motors are off within 15 s.
- Tests that need the two programs are skipped if these are not built.

**Measured on a 4-core Linux PC (2026-12-23, before the softer braking), seeds 0 to 9:**

| | ArduPilot | Betaflight |
|---|---|---|
| Exact position | 10 of 10 | 10 of 10 |
| By vision | 10 of 10 | 10 of 10 |
| Commands cut at 14 s | lands slowly, down at 23.4 s | drops the drone, down at 15.0 s |

The largest position error in the 20 vision races was 4.09 m.

**Not proven:**

- Real flight controller boards.
- The settings for a real drone. They fit our simulated drone only. **Do not copy them to a real board:** `ardupilot.parm` skips an arming check (`ARMING_SKIPCHK 16`), for simulation only.
- Running in real time. Betaflight's simulator was slowed to 0.4 of real time or less, and ArduPilot waits for our physics.
- Building and racing on the Jetson.

Details: [specs/flight-controllers.md](specs/flight-controllers.md).

## Gate detector

It finds the four inner corners of each gate in one picture. From the corners and the drone's attitude it works out the distance and direction of the gate. See [specs/gate-vision.md](specs/gate-vision.md).

- `--detect` draws the found corners, distance and score on the video.
- **Evaluate** tests `models/gates.onnx` on generated pictures and exits 0 only if all limits hold. `--model FILE` tests another model. `--start 100000` uses other pictures, for tuning. `--real data/real` also tests on the real test flights.
- **Train** makes new pictures while it runs. `--real data/real` adds real ones; make that folder first (see [Real images](#real-images)) or leave the option out. It uses the GPU if there is one. **`--out` is overwritten at once with an untrained network, so always train to a new file name.** `--resume MODEL` goes on from a trained model instead of starting new; then `--out` is first written after some minutes.

The new detector is trained on the Jetson with real images, both gate looks and the track line. On 500 generated test images it finds 96.67% of the gates 3 to 10 m away, and 98.98% with the red look. On 1797 real images from 3 flights not used in training it finds 89.0%; it was chosen from three runs for this share, so the figure is a little flattering.

The model of 2026-12-24, trained without the track line, found 96.67% of the generated gates 3 to 10 m away (100% with the red look) and 88.7% of the real ones. **The real test flights are in the same hall, with the same gate design, as the training flights. Nothing is known about other gates.** All figures: [models/README.md](models/README.md).

### Real images

They are only needed for `--real`.

1. Download the three autonomous parts (5 GB) from release v3.0.0 of [drone-racing-dataset](https://github.com/tii-racing/drone-racing-dataset). Its script `data_downloader.sh` shows how to join and extract them.
2. Put the extracted `autonomous` folder and the dataset's `camera_calibration` folder into one folder, `SRC`.
3. Run `uv run python -m autopilot.vision.real SRC data/real`.

Credit and licence: [DISCLOSURE.md](DISCLOSURE.md).

## How work is done

We build with a "factory": work is cut into small tasks in [docs/TASKS.md](docs/TASKS.md). Each task has a list of files and a command that passes or fails. Each task is built in its own git worktree and is merged only if its command passes. To let Claude Code do the tasks, tell it: "Follow docs/PROGRAM.md." The full loop is in [docs/PROGRAM.md](docs/PROGRAM.md).

The scripts can also be run by hand, from a clean `main` (git `user.name` and `user.email` must be set):

```
bash scripts/wt-new.sh T<n>    # create ../wt/T<n> on branch task/T<n>
bash scripts/wt-done.sh T<n>   # run the task's command; merge only if it passes
bash scripts/wt-drop.sh T<n>   # or: delete the worktree and branch without merging
bash scripts/check.sh          # check the size of the architecture file and the task lines
bash scripts/test-wt.sh new    # test the worktree scripts (also: done, drop, log)
```

After `wt-done.sh`, tick the task in `docs/TASKS.md` on `main` and commit.

## More documents

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): parts of the program and data flow
- [docs/GLOSSARY.md](docs/GLOSSARY.md): meaning of project words
- [specs/foundation.md](specs/foundation.md): what this first batch must do
- [specs/gate-vision.md](specs/gate-vision.md): what the gate detector batch must do
- [specs/fly-by-vision.md](specs/fly-by-vision.md): what the flying by vision batch must do
- [specs/flight-controllers.md](specs/flight-controllers.md): what the flight controller batch must do
- [specs/fly-faster.md](specs/fly-faster.md): what the faster flight batch must do
- [specs/real-places.md](specs/real-places.md): what the softer braking and real places batch must do
- [specs/real-tracks.md](specs/real-tracks.md): what the competition tracks batch must do
- [specs/official-interface.md](specs/official-interface.md): what the batch for races through the interface must do
- [specs/racing-line.md](specs/racing-line.md): what the racing line batch must do
- [specs/unknown-tracks.md](specs/unknown-tracks.md): what the unknown tracks batch must do
- [models/README.md](models/README.md): how the committed model was trained and its figures
- [DISCLOSURE.md](DISCLOSURE.md): AI tools and open-source software used
