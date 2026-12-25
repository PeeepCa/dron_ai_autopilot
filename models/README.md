# models/gates.onnx

The gate detector: a U-Net with 859,780 weights, run by OpenCV. Trained on 2026-12-24.

| | |
|---|---|
| Code commit | `284c1fc` (the run log shows `f2dbfaf`: the two share changes were not yet committed) |
| Command | `uv run --python 3.12 --extra train python -m autopilot.vision.train --minutes 45 --real ../../.batch2/real --out ../models/run2.onnx` |
| Seed, batch | 0, 12 (defaults) |
| Training length | 45 minutes, about 43,700 steps, loss 5.35 at the start, 0.28 at the end |
| Device | Jetson AGX Orin, JetPack 7.2.2, 50 W mode, about 195 images per second |
| Versions | Python 3.12, torch 2.16.0+cu132, onnx 1.24.0, numpy 2.5.5, OpenCV 4.11.0 |
| Data | our generated scenes, a quarter of them with the `red` look; a third of each batch from the TII racing dataset v3.0.0 (TII Racing, CC BY 4.0), autonomous flights without 06a, 12a and 18a |
| sha256 | `d541667fc7c229af7485f3d0427b0f4b5fd573355f4950b5f9cb277e524d6d00` |

## Evaluation

| Figure | Limit | Final: 500 images from seed 0 | Final, `--look red` | Tuning: 1000 images from seed 100000 | Tuning, `--look red` | 1797 real images, flights 06a, 12a, 18a |
|---|---|---|---|---|---|---|
| Median corner error, px | 2 | 0.63 | 0.55 | 0.64 | 0.54 | 1.23 |
| 90th percentile corner error, px | 4 | 1.42 | 1.12 | 1.44 | 1.08 | 3.36 |
| Gates found at 3 to 10 m, % | 95 | 96.67 (of 180) | 100.00 (of 191) | 96.66 (of 359) | 99.43 (of 351) | 88.7 (of 335) |
| Median distance error, % | 3 | 0.49 | 0.38 | 0.46 | 0.36 | not measured |
| Median yaw error, degrees | 5 | 0.54 | 0.43 | 0.55 | 0.45 | not measured |
| False gates per 100 images | 2 | 0.40 | 0.60 | 0.20 | 0.00 | 0.11 |
| Median ms per image | none | 22.7 (x86, shared) | 23.4 (x86, shared) | 22.7 (Jetson CPU) | 22.0 (Jetson CPU) | |

The limits apply to the generated images only.

## The three runs

We wanted at least 90% on the real test flights. No run reached it:

| Run | Real images in a batch | Red scenes | Found: generated | Found: `red` | Found: real |
|---|---|---|---|---|---|
| Model before (batch 2) | 1/4 | none | 97.77% | 0% (of 58) | 92.5% |
| 1 | 1/4 | 1/3 | 96.66% | 99.72% | 85.7% |
| **2 (this one)** | 1/3 | 1/4 | 96.66% | 99.43% | 88.7% |
| 3 | 1/2 | 1/4 | 96.94% | 99.43% | 86.0% |

Run 2 was picked because of its real share, so its 88.7% is a little flattering. Only run 2 was evaluated on the final images.

In three pictures from a video of the 2026 official simulator, the model finds the near gate in two; in the third, a text covers the nearest gate. The model before found none. We have no other pictures from that simulator.

The real test flights are in the same hall, with the same gate design, as the training flights, so expect less with other gates.
