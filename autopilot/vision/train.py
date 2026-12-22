"""Train the gate detector on freshly generated scenes and export it to ONNX."""

import argparse
import itertools
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from autopilot import camera
from autopilot.vision.detector import SIZE, Detector, encode
from autopilot.vision.net import Net
from autopilot.vision.scenes import scene

LEARNING_RATE = 2e-3
WARMUP = 100  # steps
SAVE_MINUTES = 10


class Scenes:
    """Item i: network input, target maps and mask of one training scene."""

    def __init__(self, seed):
        self.seed = seed

    def __getitem__(self, index):
        # Below 2**32: larger seeds repeat the random stream of the test scenes.
        made = scene(int(np.random.SeedSequence((self.seed, index)).generate_state(1)[0]))
        padded = cv2.copyMakeBorder(made.image, 0, SIZE[0] - camera.HEIGHT, 0, 0, cv2.BORDER_CONSTANT)
        maps, mask = encode(
            np.reshape([g.corners for g in made.labels], (-1, 4, 2)),
            np.reshape([g.visible for g in made.labels], (-1, 4)).astype(bool),
            np.reshape([g.center for g in made.labels], (-1, 2)),
        )
        return cv2.dnn.blobFromImage(padded, 1 / 255)[0], maps, mask


def _one_thread(_):
    cv2.setNumThreads(1)


def loader(seed, batch, device):
    """Endless batches, made in spawned processes that leave one or two cores free."""
    cuda = device.type == "cuda"
    return DataLoader(
        Scenes(seed), batch_size=batch, sampler=itertools.count(),
        num_workers=max(1, os.cpu_count() - (1 if cuda else 2)),
        multiprocessing_context="spawn", worker_init_fn=_one_thread, pin_memory=cuda)


def loss(output, maps, mask):
    """Focal loss on the corner heatmaps plus L1 on the offsets and centre vectors."""
    logits, heat = output[:, :4], maps[:, :4]
    p = torch.sigmoid(logits)
    peak = (heat == 1).float()
    focal = -(peak * (1 - p) ** 2 * F.logsigmoid(logits)
              + (1 - peak) * (1 - heat) ** 4 * p**2 * F.logsigmoid(-logits)).sum()
    weight = mask.repeat_interleave(2, 1)
    error = (output[:, 4:] - maps[:, 4:]).abs()
    count = weight.sum().clamp(min=1)
    offsets = (error[:, :8] * weight).sum() / count
    vectors = (error[:, 8:] * weight).sum() / count
    return focal / peak.sum().clamp(min=1) + offsets + vectors


def export(net, path):
    """ONNX opset 12 with a fixed input, as OpenCV reads it; replaces `path` in one step."""
    training = net.training
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, *SIZE, device=next(net.parameters()).device)
    torch.onnx.export(net.eval(), example, f"{path}.tmp", opset_version=12, dynamo=False)
    os.replace(f"{path}.tmp", path)
    net.train(training)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    net = Net().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), LEARNING_RATE, weight_decay=1e-4)

    export(net, args.out)

    losses, shown, start = [], 0, None
    for batch in loader(args.seed, args.batch, device):
        if start is None:
            start = printed = saved = time.monotonic()
        image, maps, mask = (part.to(device, non_blocking=True) for part in batch)
        done = min((time.monotonic() - start) / (60 * args.minutes), 1.0)
        rate = LEARNING_RATE * min(1.0, (len(losses) + 1) / WARMUP) * (1 + math.cos(math.pi * done)) / 2
        for group in optimizer.param_groups:
            group["lr"] = rate
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            output = net(image.to(memory_format=torch.channels_last))
        value = loss(output.float(), maps, mask)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        losses.append(value.item())

        now = time.monotonic()
        if now - printed >= 10:
            print(f"{now - start:.0f} s, step {len(losses)}: loss {np.mean(losses[shown:]):.3f}", flush=True)
            shown, printed = len(losses), now
        if now - start >= 60 * args.minutes:
            break
        if now - saved >= 60 * SAVE_MINUTES:
            export(net, args.out)
            saved = now

    span = max(1, min(20, len(losses) // 4))
    first, last = np.mean(losses[:span]), np.mean(losses[-span:])
    print(f"loss {first:.3f} -> {last:.3f}")

    net.cpu().eval()
    export(net, args.out)
    x = torch.rand(1, 3, *SIZE)
    with torch.no_grad():
        expected = net(x).numpy()
    opencv = Detector(args.out).net
    opencv.setInput(x.numpy())
    difference = np.abs(opencv.forward() - expected).max()
    if difference > 1e-3:
        sys.exit(f"OpenCV and torch differ by {difference}")
    if not last < first:
        print("the loss did not fall", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
