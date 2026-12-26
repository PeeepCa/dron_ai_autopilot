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
from autopilot.vision import real as flights
from autopilot.vision.detector import SIZE, Detector, encode
from autopilot.vision.net import Net
from autopilot.vision.scenes import scene

LEARNING_RATE = 2e-3
WARMUP = 100  # steps
SAVE_MINUTES = 10


def augment(sample, rng):
    """A real frame, mirrored at random, with random colours and brightness."""
    image, corners, visible, centres = sample
    if rng.random() < 0.5:
        image = image[:, ::-1]
        # Mirroring swaps left and right: TL with TR, BR with BL.
        corners = (corners[:, [1, 0, 3, 2]] * (-1, 1) + (camera.WIDTH - 1, 0))
        visible = visible[:, [1, 0, 3, 2]]
        centres = centres * (-1, 1) + (camera.WIDTH - 1, 0)
    # All flights have one gate design and one hall, so the colours change a lot.
    # Turns and scales the two colour axes; the grey value stays.
    angle = rng.uniform(0, 2 * np.pi)
    turn = rng.uniform(0.5, 2.5) * np.array([[np.cos(angle), -np.sin(angle)],
                                             [np.sin(angle), np.cos(angle)]])
    matrix = np.eye(3, 4)
    matrix[1:, 1:3], matrix[1:, 3] = turn, 128 - turn @ (128, 128)
    colours = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2YCrCb)
    image = cv2.cvtColor(cv2.transform(colours, matrix), cv2.COLOR_YCrCb2BGR)
    values = (np.arange(256)[:, None] / 255) ** rng.uniform(0.7, 1.4) * 255
    values = (values - 128) * rng.uniform(0.5, 1.5) + 128 + rng.uniform(-40, 40)
    table = np.clip(values * rng.uniform(0.8, 1.2, 3), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table[None]), corners, visible, centres


class Scenes:
    """Item i: network input, target maps and mask of one training scene.

    With `real`, the first third of each batch is frames of the training flights.
    """

    def __init__(self, seed, batch=1, real=None):
        self.seed, self.batch = seed, batch
        self.real = flights.load(real) if real else None

    def __getitem__(self, index):
        if self.real is not None and index % self.batch < self.batch // 3:
            rng = np.random.default_rng([self.seed, index])
            image, *labels = augment(self.real[rng.integers(len(self.real))], rng)
        else:
            # Below 2**32: larger seeds repeat the random stream of the test scenes.
            made = scene(int(np.random.SeedSequence((self.seed, index)).generate_state(1)[0]))
            image = made.image
            labels = (
                np.reshape([g.corners for g in made.labels], (-1, 4, 2)),
                np.reshape([g.visible for g in made.labels], (-1, 4)).astype(bool),
                np.reshape([g.center for g in made.labels], (-1, 2)),
            )
        padded = cv2.copyMakeBorder(image, 0, SIZE[0] - camera.HEIGHT, 0, 0, cv2.BORDER_CONSTANT)
        maps, mask = encode(*labels)
        return cv2.dnn.blobFromImage(padded, 1 / 255)[0], maps, mask


def _one_thread(_):
    cv2.setNumThreads(1)


def loader(seed, batch, device, real=None):
    """Endless batches, made in spawned processes that leave one or two cores free."""
    cuda = device.type == "cuda"
    return DataLoader(
        Scenes(seed, batch, real), batch_size=batch, sampler=itertools.count(),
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
    target = maps[:, 4:]
    # NaN: the centre of a partly labelled real gate is not known.
    error = torch.where(target.isnan(), 0, output[:, 4:] - target).abs()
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


def resume(net, path, images):
    """Loads an exported model; its batch norms, folded into the convolutions, are set on `images`."""
    model = cv2.dnn.readNetFromONNX(str(path))
    blobs = [blob for name in model.getLayerNames() for blob in model.getLayer(name).blobs]
    weights = [torch.tensor(blob) for blob in blobs[::2]]
    biases = [torch.tensor(blob[:, 0]) for blob in blobs[1::2]]
    layers = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    norms = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    with torch.no_grad():
        for layer, weight in zip(layers, weights, strict=True):
            layer.weight.copy_(weight)
        net.out.bias.copy_(biases[-1])

        def unfold(norm, bias):
            def hook(_, inputs):
                x = inputs[0]
                norm.running_mean.copy_(x.mean((0, 2, 3)))
                norm.running_var.copy_(x.var((0, 2, 3)))
                norm.weight.copy_((norm.running_var + norm.eps).sqrt())
                norm.bias.copy_(norm.running_mean + bias.to(x.device))
            return norm.register_forward_pre_hook(hook)

        hooks = [unfold(*pair) for pair in zip(norms, biases)]
        net.eval()(images)
    for hook in hooks:
        hook.remove()
    net.train()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--real", help="folder made by autopilot.vision.real")
    parser.add_argument("--resume", metavar="MODEL", help="go on from an exported model")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    net = Net().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), LEARNING_RATE, weight_decay=1e-4)

    if not args.resume:  # it may be the same file
        export(net, args.out)

    losses, shown, start = [], 0, None
    for batch in loader(args.seed, args.batch, device, args.real):
        if start is None:
            if args.resume:
                resume(net, args.resume, batch[0].to(device))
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
