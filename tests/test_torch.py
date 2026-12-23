"""Test model, training, checkpoint, dan CLI PyTorch.

Seluruh modul dilewati bila PyTorch belum terpasang.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nnproject.cli import main  # noqa: E402
from nnproject.config import Config  # noqa: E402
from nnproject.data.pipeline import prepare_data  # noqa: E402
from nnproject.device import get_device  # noqa: E402
from nnproject.models.mlp import MLP  # noqa: E402
from nnproject.models.numpy_mlp import NumpyMLP  # noqa: E402
from nnproject.training.checkpoint import (  # noqa: E402
    build_model, load_checkpoint, load_model,
)
from nnproject.training.trainer import Trainer, predict_proba, set_seed  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture
def npz_path(tmp_path):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 60)
    x = rng.normal(size=(180, 6)) + np.eye(3)[y] @ rng.normal(scale=4, size=(3, 6))
    path = tmp_path / "blobs.npz"
    np.savez(path, X=x.astype(np.float32), y=y)
    return path


def make_trainer(npz_path, out_dir, **overrides):
    values = dict(
        dataset="numpy", data_path=str(npz_path), out_dir=str(out_dir),
        hidden_sizes=[16, 8], batch_size=16, epochs=3, lr=0.01, patience=0,
    )
    config = Config(**{**values, **overrides})
    set_seed(config.seed)
    data = prepare_data(config)
    model = build_model(config, data.input_shape, len(data.class_names))
    return Trainer(model, config, data, CPU)


@pytest.mark.parametrize("activation", ["relu", "gelu", "sigmoid", "softmax"])
def test_forward_backward(activation):
    model = MLP((1, 4, 4), 3, [8, 6], activation, dropout=0.2, batch_norm=True)
    x = torch.randn(5, 1, 4, 4)
    logits = model(x)
    assert logits.shape == (5, 3)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 0, 1])).backward()
    assert all(p.grad is not None for p in model.parameters())
    torch.testing.assert_close(model.predict_proba(x).sum(dim=1), torch.ones(5))
    assert model.training


@pytest.mark.parametrize("activation", ["relu", "gelu", "sigmoid", "softmax"])
def test_numpy_backprop_matches_autograd(activation):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(8, 4)), rng.integers(0, 3, size=8)
    manual = NumpyMLP([4, 6, 5, 3], activation, batch_norm=True)
    model = MLP((4,), 3, [6, 5], activation, batch_norm=True).double()
    linears = [block.linear for block in model.blocks] + [model.output]
    with torch.no_grad():
        for i, linear in enumerate(linears):
            linear.weight.copy_(torch.from_numpy(manual.params[f"W{i}"].T))
            linear.bias.copy_(torch.from_numpy(manual.params[f"b{i}"]))

    loss, grads = manual.loss_and_grads(x, y)
    torch_loss = torch.nn.functional.cross_entropy(
        model(torch.from_numpy(x)), torch.from_numpy(y)
    )
    torch_loss.backward()

    assert torch_loss.item() == pytest.approx(loss)
    for i, linear in enumerate(linears):
        np.testing.assert_allclose(linear.weight.grad.numpy().T, grads[f"W{i}"], atol=1e-8)
        np.testing.assert_allclose(linear.bias.grad.numpy(), grads[f"b{i}"], atol=1e-8)


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
@pytest.mark.parametrize("scheduler", ["none", "step", "plateau", "cosine"])
def test_training_reduces_loss(npz_path, tmp_path, optimizer, scheduler):
    trainer = make_trainer(
        npz_path, tmp_path / "run", optimizer=optimizer, scheduler=scheduler
    )
    history = trainer.fit()
    assert history["train_loss"][-1] < history["train_loss"][0]
    for name in ("last.pth", "best.pth", "model.pth", "history.csv"):
        assert (tmp_path / "run" / name).exists()


def test_save_and_load_model(npz_path, tmp_path):
    trainer = make_trainer(npz_path, tmp_path / "run")
    trainer.fit()
    model, payload = load_model(tmp_path / "run" / "model.pth", CPU)
    expected = predict_proba(trainer.model, trainer.data.x_test, CPU)
    np.testing.assert_allclose(predict_proba(model, trainer.data.x_test, CPU), expected)
    assert payload["class_names"] == ["0", "1", "2"]


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_resume_equals_uninterrupted_training(npz_path, tmp_path, optimizer):
    full = make_trainer(npz_path, tmp_path / "full", epochs=4, optimizer=optimizer)
    full.fit()
    make_trainer(npz_path, tmp_path / "part", epochs=2, optimizer=optimizer).fit()

    resumed = make_trainer(npz_path, tmp_path / "part", epochs=4, optimizer=optimizer)
    resumed.resume(load_checkpoint(tmp_path / "part" / "last.pth"))
    resumed.fit()

    assert len(resumed.history["train_loss"]) == 4
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value)


def test_early_stopping_stops_training(npz_path, tmp_path):
    trainer = make_trainer(npz_path, tmp_path / "run", epochs=20, patience=2, min_delta=100)
    assert len(trainer.fit()["val_loss"]) == 3


def test_cli_end_to_end(npz_path, tmp_path):
    run = tmp_path / "run"
    common = ["--device", "cpu"]
    assert main([
        "train", "--dataset", "numpy", "--data-path", str(npz_path),
        "--hidden-sizes", "16", "8", "--epochs", "2", "--out-dir", str(run), *common,
    ]) == 0
    for name in ("metrics.json", "history.png", "confusion_matrix.png",
                 "predictions.png", "architecture.png"):
        assert (run / name).exists()
    assert main(["train", "--resume", str(run / "last.pth"), "--epochs", "3", *common]) == 0
    assert main([
        "evaluate", "--checkpoint", str(run / "model.pth"),
        "--out-dir", str(tmp_path / "eval"), *common,
    ]) == 0
    sample = tmp_path / "sample.npy"
    np.save(sample, np.zeros(6, dtype=np.float32))
    assert main([
        "predict", "--checkpoint", str(run / "model.pth"), "--input", str(sample), *common,
    ]) == 0


def test_unavailable_device_is_rejected():
    assert get_device("cpu") == CPU
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            get_device("cuda")
