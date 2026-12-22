import re

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")

from autopilot.vision import scenes, train
from autopilot.vision.detector import Detector, encode
from autopilot.vision.net import Net


@pytest.fixture(autouse=True)
def two_threads():
    """The cores are shared, and torch crawls when it asks for more than are free."""
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_network_output_shape_and_size():
    torch.manual_seed(0)
    net = Net().eval()
    with torch.no_grad():
        out = net(torch.zeros(1, 3, 384, 640))
    assert out.shape == (1, 20, 96, 160)
    assert 800_000 <= sum(p.numel() for p in net.parameters()) <= 1_000_000


def test_loss_reaches_every_weight_and_falls_on_one_batch():
    torch.manual_seed(0)
    data = train.Scenes(0)
    items = [data[i] for i in range(8)]
    # Two scenes with a gate corner to learn.
    batch = [item for item in items if np.asarray(item[2]).any()][:2]
    image, maps, mask = (torch.as_tensor(np.stack(part)) for part in zip(*batch))
    net = Net()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3)

    losses = []
    for step in range(8):
        optimizer.zero_grad()
        loss = train.loss(net(image), maps, mask)
        loss.backward()
        if step == 0:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            assert any(p.grad.abs().max() > 0 for p in net.parameters())
        optimizer.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all()
    assert losses[-1] < 0.7 * losses[0]


def test_exported_model_matches_torch_in_opencv(tmp_path):
    torch.manual_seed(0)
    net = Net()  # still in training mode, as after a training loop
    x = torch.rand(1, 3, 384, 640)
    path = tmp_path / "net.onnx"

    train.export(net, path)

    with torch.no_grad():
        expected = net.eval()(x).numpy()
    opencv = Detector(path).net
    opencv.setInput(x.numpy())
    assert np.abs(opencv.forward() - expected).max() < 1e-3


@pytest.fixture
def seeds(monkeypatch):
    """Every (seed, test, Scene) the training data asks for."""
    made, real = [], scenes.scene

    def record(seed, test=False):
        made.append((seed, test, real(seed, test)))
        return made[-1][2]

    monkeypatch.setattr(scenes, "scene", record)
    monkeypatch.setattr(train, "scene", record, raising=False)
    return made


def test_training_scenes_use_small_seeds_and_never_test_scenes(seeds):
    for seed in (0, 1, 5000, 2**32 - 1, 2**40):
        data = train.Scenes(seed)
        for index in (0, 1, 10**6, 10**12):
            data[index]
    assert len(seeds) == 20
    assert all(0 <= seed < 2**32 and not test for seed, test, _ in seeds)
    assert len({seed for seed, _, _ in seeds[:8]}) == 8  # fresh scenes, other ones per --seed


def test_training_item_is_the_scene_as_the_detector_feeds_it(seeds):
    image, maps, mask = train.Scenes(0)[0]
    scene = seeds[0][2]

    padded = cv2.copyMakeBorder(scene.image, 0, 24, 0, 0, cv2.BORDER_CONSTANT)
    np.testing.assert_allclose(np.asarray(image), cv2.dnn.blobFromImage(padded, 1 / 255)[0], atol=1e-6)
    labels = scene.labels
    expected = encode(
        np.reshape([g.corners for g in labels], (-1, 4, 2)),
        np.reshape([g.visible for g in labels], (-1, 4)).astype(bool),
        np.reshape([g.center for g in labels], (-1, 2)),
    )
    np.testing.assert_allclose(np.asarray(maps), expected[0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(mask), expected[1], atol=1e-6)


def test_exit_code_1_when_the_loss_did_not_fall(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(train, "loss", lambda output, maps, mask: output.sum() * 0 + 1)
    out = tmp_path / "flat.onnx"

    with pytest.raises(SystemExit) as exit_info:
        train.main(["--minutes", "0.05", "--batch", "2", "--device", "cpu", "--out", str(out)])

    assert exit_info.value.code == 1
    assert re.search(r"loss \S+ -> \S+", capsys.readouterr().out)
