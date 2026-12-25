import re
from pathlib import Path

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


class Stopped(BaseException):
    """Stands in for the run being stopped."""


def run_stopped(monkeypatch, out, steps):
    """Train until step `steps`; the file's content and the network's mode at each step."""
    seen, nets, real = [], [], train.loss

    class Watched(Net):
        def __init__(self):
            super().__init__()
            nets.append(self)

    def loss(output, maps, mask):
        seen.append((out.read_bytes() if out.exists() else None, nets[0].training))
        if len(seen) == steps:
            raise Stopped
        return real(output, maps, mask)

    monkeypatch.setattr(train, "Net", Watched)
    monkeypatch.setattr(train, "loss", loss)
    with pytest.raises(Stopped):
        train.main(["--minutes", "10", "--batch", "2", "--device", "cpu", "--out", str(out)])
    return [content for content, _ in seen], [training for _, training in seen]


def test_run_stopped_at_its_first_step_leaves_a_model_in_a_new_folder(monkeypatch, tmp_path):
    out = tmp_path / "new" / "deeper" / "gates.onnx"

    run_stopped(monkeypatch, out, 1)

    Detector(out)


def test_saves_every_save_minutes_while_training(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "SAVE_MINUTES", 1e-9, raising=False)  # due after every step
    out = tmp_path / "gates.onnx"

    contents, training = run_stopped(monkeypatch, out, 3)

    assert None not in contents and len(set(contents)) == 3  # a newer model at each step
    assert all(training)  # a save leaves the network training
    Detector(out)


def test_no_save_before_save_minutes_have_passed(monkeypatch, tmp_path):
    assert 5 <= getattr(train, "SAVE_MINUTES", 0) <= 15
    monkeypatch.setattr(train, "SAVE_MINUTES", 1000)
    out = tmp_path / "gates.onnx"

    contents, _ = run_stopped(monkeypatch, out, 3)

    assert None not in contents and len(set(contents)) == 1


def test_save_replaces_the_file_instead_of_writing_into_it(tmp_path):
    torch.manual_seed(0)
    path, old = tmp_path / "net.onnx", tmp_path / "old.onnx"
    train.export(Net(), path)
    saved = path.read_bytes()
    old.hardlink_to(path)  # sees any write into the existing file

    train.export(Net(), path)

    assert old.read_bytes() == saved
    assert path.read_bytes() != saved
    Detector(path)


def test_interrupted_save_keeps_the_last_model(monkeypatch, tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "net.onnx"
    train.export(Net(), path)
    saved = path.read_bytes()

    def cut_off(model, args, f, *rest, **options):
        if hasattr(f, "write"):
            f.write(b"half a model")
        else:
            with open(f, "wb") as file:
                file.write(b"half a model")
        raise Stopped

    monkeypatch.setattr(torch.onnx, "export", cut_off)
    with pytest.raises(Stopped):
        train.export(Net(), path)

    assert path.read_bytes() == saved


def test_resumed_network_answers_like_the_exported_one(tmp_path):
    torch.manual_seed(0)
    net = Net()
    images = torch.rand(4, 3, 384, 640)
    for _ in range(3):
        net(images)  # moves the batch norms away from their start
    train.export(net, tmp_path / "net.onnx")

    again = Net()
    train.resume(again, tmp_path / "net.onnx", images)

    assert again.training
    with torch.no_grad():
        expected = net.eval()(images)
        assert torch.allclose(again(images), expected, atol=0.02)
        assert torch.allclose(again.eval()(images), expected, atol=0.02)


def test_a_model_can_be_resumed_into_its_own_file(monkeypatch, tmp_path):
    path = tmp_path / "net.onnx"
    train.export(Net(), path)
    before = path.read_bytes()

    def resume(net, model, images):
        assert Path(model).read_bytes() == before
        raise Stopped

    monkeypatch.setattr(train, "resume", resume)
    with pytest.raises(Stopped):
        train.main(["--minutes", "10", "--batch", "2", "--device", "cpu",
                    "--resume", str(path), "--out", str(path)])
