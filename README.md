# Drone autopilot

An autopilot for a racing drone. The goal is the AI Grand Prix drone race. The same autopilot code is used in two places:

- **Our simulator:** it uses RotorPy physics and flies random courses with 10 gates.
- **A stand-in:** our own program that imitates the UDP interface (MAVLink and camera packets) of the official simulator. It is not the official simulator.

## Present limits

Please read these first.

- The autopilot flies through gates only in our simulator. There it gets the **exact position** of the drone and the **map of the gates**.
- With the stand-in it gets no position. It **only holds the drone level**. The stand-in check tests the connection, timing and message format, not flying.
- A gate detector finds gates in a camera picture, but **the controller does not use it**. There is **no state estimation** and no learned controller.
- The camera pictures of our simulator are plain drawings of gates. IMU data has no noise.
- Some drone and course values are our own guesses (see [docs/DECISIONS.md](docs/DECISIONS.md)).
- It is not tested with the official simulator and has never flown real hardware. The detector was tested on real racing photos, with limits (see [Gate detector](#gate-detector)).
- **Windows is not set up and not tested.**

## Setup on Linux

You need git and [uv](https://docs.astral.sh/uv/). Python must be 3.10 or newer. In the project folder:

```
uv sync --extra dev
```

## Setup on the Jetson

This was run on a Jetson AGX Orin with JetPack 7.2.2 (Ubuntu 24.04, 50 W mode). **Use Python 3.12.** With Python 3.10, `uv.lock` gives a torch that is not built for this GPU.

```
uv venv --python 3.12
uv sync --extra dev
```

torch is the standard one from PyPI. Then use the commands below as on Linux, with plain `uv run --extra ...`.

Measured there:

- The check ran for 60 s: 1800 frames, 0 lost, commands at 60.0 Hz. 8 of 8 races finished.
- The zero-thrust test and the vision tests pass.
- Benchmark, drone steps per second: GPU 19,035 (1,024 drones), 74,393 (4,096) and 236,433 (16,384); CPU 35,580 (1,024).

## Commands

These commands are for Linux and the Jetson.

| Task | Command |
|---|---|
| Race | `uv run python -m autopilot.race --seeds 3` |
| Video | `uv run python -m autopilot.video --seed 0 --out /tmp/flight.mp4` |
| Check | `uv run python -m autopilot.dcl.check --seconds 60` |
| Stand-in | `uv run python -m autopilot.dcl.standin --seconds 5 --seed 0` |
| Benchmark | `uv run --extra batched python scripts/bench_rotorpy.py --drones 1024 --steps 200` |
| Video with detector | `uv run python -m autopilot.video --seed 0 --detect --out /tmp/detect.mp4` |
| Evaluate detector | `uv run python -m autopilot.vision.evaluate --images 500` |
| Train detector | `uv run --extra train python -m autopilot.vision.train --minutes 45 --out data/gates.onnx` |
| Tests | `uv run --extra dev pytest -q` |

- **Race** flies seeds 0 to N-1. A seed fixes the course and small changes of mass, thrust and drag. A race fails if the drone hits a gate or the ground, or after 8 minutes of simulated time. It prints each failed seed and then `finished X/N`. The full acceptance run uses `--seeds 100` and takes much longer.
- **Video** flies one race and saves the drone's camera view (640x360, 30 fps).
- **Check** starts the stand-in and the client together. It fails if camera frames are lost, too few frames arrive, or the command or heartbeat rate is wrong.
- **Stand-in** runs alone and sends data to `127.0.0.1` (MAVLink to port 14550, camera to port 5600). At the end it prints one line of JSON. With no client, the command count is 0. Use `--help` to see how to change the host and ports.
- **Benchmark** measures how fast many simulated drones run at once. It uses the GPU (CUDA) if there is one, else the CPU. The first run downloads torch, which is large.

## Gate detector

It finds the four inner corners of each gate in one picture. From the corners and the drone's attitude it works out the distance and direction of the gate. See [specs/gate-vision.md](specs/gate-vision.md).

- `--detect` draws the found corners, distance and score on the video.
- **Evaluate** tests `models/gates.onnx` on generated pictures and exits 0 only if all limits hold. `--model FILE` tests another model. `--start 100000` uses other pictures, for tuning. `--real data/real` also tests on the real test flights.
- **Train** makes new pictures while it runs. `--real data/real` adds real ones. It uses the GPU if there is one. **`--out` is overwritten at once with an untrained network, so always train to a new file name.**

Measured on the Jetson after 45 minutes of training with real images:

| | 1000 generated tuning images | 1797 real images |
|---|---|---|
| Gates found at 3 to 10 m | 97.77% | 92.5% (of 335) |
| Corner error, median and 90th percentile | 0.55 and 1.25 px | 1.24 and 3.21 px |
| False gates per 100 images | 0.90 | 0.06 |

On the generated images, the distance error was 0.38%, the yaw error 0.47 degrees and the time 22.8 ms per image. The real images are from 3 flights not used in training. Without real images in training, 0% of real gates were found. **The real test flights are in the same hall, with the same gate design, as the training flights. Nothing is known about other gates.** The figures of the committed model are in [models/README.md](models/README.md).

### Real images

They are only needed for `--real`.

1. Download the three autonomous parts (5 GB) from release v3.0.0 of [drone-racing-dataset](https://github.com/tii-racing/drone-racing-dataset). Its script `data_downloader.sh` shows how to join and extract them.
2. Put the extracted `autonomous` folder and the dataset's `camera_calibration` folder into one folder, `SRC`.
3. Run `uv run python -m autopilot.vision.real SRC data/real`.

Credit: "Race Against the Machine: A Fully-annotated, Open-design Dataset of Autonomous and Piloted High-speed Flight" by TII Racing, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We changed the images for training (lens distortion removed, resized, recoloured and mirrored).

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
- [models/README.md](models/README.md): how the committed model was trained and its figures
- [DISCLOSURE.md](DISCLOSURE.md): AI tools and open-source software used
