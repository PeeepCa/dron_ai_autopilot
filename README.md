# Drone autopilot

An autopilot for a racing drone. The goal is the AI Grand Prix drone race. The same autopilot code is used in two places:

- **Our simulator:** it uses RotorPy physics and flies random courses with 10 gates.
- **A stand-in:** our own program that imitates the UDP interface (MAVLink and camera packets) of the official simulator. It is not the official simulator.

## Present limits

Please read these first.

- The autopilot flies through gates only in our simulator. There it gets the **exact position** of the drone and the **map of the gates**.
- With the stand-in it gets no position. It **only holds the drone level**. The stand-in check tests the connection, timing and message format, not flying.
- There is **no gate vision and no state estimation** yet. The camera picture is not used for flying. There is no learned controller.
- Camera pictures are plain drawings of gates. IMU data has no noise.
- Some drone and course values are our own guesses (see [docs/DECISIONS.md](docs/DECISIONS.md)).
- It is not tested with the official simulator or with real hardware.
- **Windows is not set up and not tested.**

## Setup on Linux

You need git and [uv](https://docs.astral.sh/uv/). Python must be 3.10 or newer. In the project folder:

```
uv sync --extra dev
```

## Setup on the Jetson

**These steps are not yet tested on a real Jetson.**

The Jetson needs NVIDIA's own build of torch (PyTorch). The Python version must match the NVIDIA wheel. For JetPack 6 this is Python 3.10. Follow [NVIDIA's install page](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) to choose the wheel for your JetPack. That page asks for numpy 1.26.1, and newer PyTorch versions also need the `cusparselt` library.

```
uv venv --python 3.10
uv sync --extra dev
uv pip install numpy==1.26.1 <NVIDIA torch wheel for your JetPack>
uv pip install --no-deps torchdiffeq roma
```

After this, **always use `uv run --no-sync`**. A plain `uv run` or `uv sync` can replace the packages you installed with the versions in `uv.lock`. For example:

```
uv run --no-sync python -m autopilot.race --seeds 3
uv run --no-sync pytest -q
uv run --no-sync python scripts/bench_rotorpy.py --drones 1024 --steps 200
```

## Commands

These commands are for Linux. On the Jetson, replace `uv run` (and `--extra ...`) with `uv run --no-sync`.

| Task | Command |
|---|---|
| Race | `uv run python -m autopilot.race --seeds 3` |
| Video | `uv run python -m autopilot.video --seed 0 --out /tmp/flight.mp4` |
| Check | `uv run python -m autopilot.dcl.check --seconds 60` |
| Stand-in | `uv run python -m autopilot.dcl.standin --seconds 5 --seed 0` |
| Benchmark | `uv run --extra batched python scripts/bench_rotorpy.py --drones 1024 --steps 200` |
| Tests | `uv run --extra dev pytest -q` |

- **Race** flies seeds 0 to N-1. A seed fixes the course and small changes of mass, thrust and drag. A race fails if the drone hits a gate or the ground, or after 8 minutes of simulated time. It prints each failed seed and then `finished X/N`. The full acceptance run uses `--seeds 100` and takes much longer.
- **Video** flies one race and saves the drone's camera view (640x360, 30 fps).
- **Check** starts the stand-in and the client together. It fails if camera frames are lost, too few frames arrive, or the command or heartbeat rate is wrong.
- **Stand-in** runs alone and sends data to `127.0.0.1` (MAVLink to port 14550, camera to port 5600). At the end it prints one line of JSON. With no client, the command count is 0. Use `--help` to see how to change the host and ports.
- **Benchmark** measures how fast many simulated drones run at once. It uses the GPU (CUDA) if there is one, else the CPU. The first run downloads torch, which is large.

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
- [DISCLOSURE.md](DISCLOSURE.md): AI tools and open-source software used
