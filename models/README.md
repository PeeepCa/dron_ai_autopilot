# models/gates.onnx

The gate detector: a U-Net with 859,780 weights, run by OpenCV. Trained on 2026-12-23.

| | |
|---|---|
| Code commit | `93fd4b4` |
| Command | `uv run --python 3.12 --extra train python -m autopilot.vision.train --minutes 45 --real ../real --out ../models/real45.onnx` |
| Seed, batch | 0, 12 (defaults) |
| Training length | 45 minutes, 44,163 steps, loss 3.98 at 10 s, 0.27 at the end |
| Device | Jetson AGX Orin, JetPack 7.2.2, 50 W mode, about 196 images per second |
| Versions | Python 3.12.3, torch 2.16.0+cu132, onnx 1.24.0, numpy 2.5.5, OpenCV 4.11.0 |
| Data | our generated scenes; a quarter of each batch from the TII racing dataset v3.0.0 (TII Racing, CC BY 4.0), autonomous flights without 06a, 12a and 18a |
| sha256 | `bf964cf30b820c7fafd5287f3a20ae7402eb781fed62cdd55d8ae2a19064d49b` |

## Evaluation

| Figure | Limit | Final: 500 images from seed 0 | Tuning: 1000 images from seed 100000 | 1797 real images, flights 06a, 12a, 18a |
|---|---|---|---|---|
| Median corner error, px | 2 | 0.54 | 0.55 | 1.24 |
| 90th percentile corner error, px | 4 | 1.25 | 1.25 | 3.21 |
| Gates found at 3 to 10 m, % | 95 | 98.89 (of 180) | 97.77 (of 359) | 92.5 (of 335) |
| Median distance error, % | 3 | 0.40 | 0.38 | not measured |
| Median yaw error, degrees | 5 | 0.48 | 0.47 | not measured |
| False gates per 100 images | 2 | 0.60 | 0.90 | 0.06 |
| Median ms per image | none | 17.7 (4 x86 cores) | 22.8 (Jetson CPU) | |

The limits apply to the generated images only. This was the only model evaluated on the final images.

The real test flights are in the same hall, with the same gate design, as the training flights, so expect less with other gates. A model trained for 10 minutes on generated images alone found 97.8% of the generated gates and none of the real ones.
