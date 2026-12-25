# Disclosure

The [2026 official rules](https://www.theaigrandprix.com/official-rules/) of the AI Grand Prix allowed generative AI and open-source software if they are disclosed in writing. This file is that disclosure. Check the rules again before you send an entry.

## AI tools

Claude Code, with the models Claude Opus 5.6 and Claude Sonnet 5.6, wrote the specification, code, tests and documents of this project.

## Open-source packages

These are the direct dependencies. Versions are from `uv.lock`. Licences are from the metadata of the installed packages (the Python 3.13 versions on x86_64 Linux). The packages have their own dependencies, which are listed in `uv.lock`.

| Package | Version | Used for | Licence |
|---|---|---|---|
| rotorpy | 3.0.0 | drone physics | MIT |
| numpy | 2.2.6 (Python 3.10), 2.4.6 (3.11), 2.5.5 (3.12 and newer) | arrays | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| scipy | 1.15.3 (Python 3.10), 1.17.1 (3.11), 1.18.1 (3.12 and newer) | rotations | BSD |
| pymavlink | 2.4.50 | MAVLink messages | LGPLv3; its licence file puts generated message code under MIT |
| opencv-python-headless | 4.11.0.86 | images and video | Apache 2.0; the package files are MIT and include third-party licences |
| pytest (extra `dev`) | 9.2.0 | tests | MIT |
| torch (extras `batched`, `train` and `places`) | 2.14.1 (Python 3.10), 2.16.0 (3.11 and newer) | batched simulation, training and drawing scans | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| torchdiffeq (extra `batched`) | 0.2.5 | batched simulation | MIT |
| roma (extra `batched`) | 1.8.1 | batched simulation | BSD-3-Clause |
| onnx (extra `train`) | 1.23.2 (Python 3.10), 1.24.0 (3.11 and newer) | export of the trained model | Apache-2.0 |
| ONNX Runtime, package `onnxruntime-gpu` (extra `gpu`, Linux, Python 3.11 and newer) | 1.32.0 | detector on the GPU | MIT |
| gsplat (extra `places`, Linux, Python 3.11 and newer) | 1.5.3 | drawing 3D scans | Apache-2.0 |
| ninja (extra `places`) | 1.13.2 | compiling gsplat | Apache-2.0 |
| packaging (extra `places`) | 26.4 | compiling gsplat | Apache-2.0 OR BSD-2-Clause |
| setuptools (extra `places`) | 84.2.1 | compiling gsplat | MIT |

The extra `gpu` also installs NVIDIA's CUDA and cuDNN packages (`nvidia-*`, versions in `uv.lock`). They are not open source: they have NVIDIA's own licences (`LicenseRef-NVIDIA-Proprietary`). The `onnxruntime-gpu` licence is from its metadata on pypi.org; NVIDIA's are from the files inside the packages for Python 3.12 on the Jetson (aarch64).

The licences of gsplat and ninja are from pypi.org and, for gsplat, the licence file in its package. On Linux, torch also installs NVIDIA packages, which have NVIDIA's own licences.

On the Jetson (JetPack 7.2, Python 3.12), torch is the standard PyPI package (2.16.0+cu132).

## Flight controllers

Our autopilot is tested with these two programs. They run as separate programs and talk to ours over network ports. Their code and programs are **not included** in this repository: `scripts/build_fc.sh` downloads and builds them outside it. Only our own settings files are here.

| Program | Version | Licence |
|---|---|---|
| [ArduPilot](https://github.com/ArduPilot/ardupilot) | Copter-4.7.3 | GPL, version 3 or later |
| [Betaflight](https://github.com/betaflight/betaflight) | 2026.12.2 | GPL, version 3 or later |

To build ArduPilot, the script also installs empy 3.3.4 (LGPL), pexpect 4.9.0 (ISC) and future 1.0.0 (MIT).

## Training data

The gate detector is trained on images made by our own code and on real racing images from this dataset:

- "Race Against the Machine: A Fully-annotated, Open-design Dataset of Autonomous and Piloted High-speed Flight" by TII Racing, [github.com/tii-racing/drone-racing-dataset](https://github.com/tii-racing/drone-racing-dataset), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- We changed the images for training: lens distortion removed, resized, recoloured and mirrored.
- No image of the dataset is in this repository.
- The present detector was trained again on 2026-12-24. A quarter of our generated scenes show red gates in a dark world, drawn by our own code. A third of each training batch is from the dataset.

## Scanned places

Some races are drawn from three 3D scans (Gaussian splatting) on the Hugging Face dataset [Voxel51/gaussian_splatting](https://huggingface.co/datasets/Voxel51/gaussian_splatting). They are used only for tests, not for training, and are **not included** in this repository. `places/*.json` has the address, checksum and licence of each.

| Scan | Licence |
|---|---|
| train | Apache-2.0 according to the dataset page; the rights to the original photos are not cleared |
| truck | Apache-2.0 according to the dataset page; the rights to the original photos are not cleared |
| playroom | Apache-2.0 according to the dataset page; the rights to the original photos are not cleared |

## Track layouts

The gate positions of two tracks in `autopilot/tracks.py` were published by other teams. We use them for tests only.

| Track | Source | Licence |
|---|---|---|
| `qualifier1` | `course_gates_cm.json` in [click-b8/ai-grandprix-](https://github.com/click-b8/ai-grandprix-), read by that team out of the official simulator | MIT |
| `california` | the organizers' gate table in `docs/campaign/SPEC.md` of [etienne-sasenarine/ai-grand-prix](https://github.com/etienne-sasenarine/ai-grand-prix) | BSD-3-Clause, according to its README |

The red gate look is our own drawing, made after a public video of the official simulator. It has no logos, and no picture of the simulator is in this repository or was used for training.

## Other sources

- No code was copied from other teams.
- The project started from `claude-factory-template` (task scripts, agent rules). Its rules and loop borrow from coding-agent guidelines in [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) and from the program.md and keep-only-what-passes loop in [autoresearch](https://github.com/karpathy/autoresearch).
