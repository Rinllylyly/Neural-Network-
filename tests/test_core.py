"""Test konfigurasi, early stopping, metrik, dan grafik (tanpa PyTorch)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nnproject.cli import build_parser, load_inputs
from nnproject.config import Config
from nnproject.evaluation.metrics import compute_metrics
from nnproject.training.early_stopping import EarlyStopping
from nnproject.visualization import plots

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_bundled_configs_are_valid(path):
    Config.from_dict(Config.read_file(path))


def test_config_coerces_yaml_strings():
    assert Config(lr="1e-3").lr == 0.001


@pytest.mark.parametrize(
    "values",
    [
        {"activation": "tanh"},
        {"dropout": 1.0},
        {"hidden_sizes": []},
        {"dataset": "csv"},
        {"batch_size": 1},
        {"unknown": 1},
    ],
)
def test_config_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        Config.from_dict(values)


def test_early_stopping():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(1.0)
    assert not stopper.step(1.0)
    assert not stopper.should_stop
    assert not stopper.step(1.5)
    assert stopper.should_stop
    restored = EarlyStopping(patience=2)
    restored.load_state_dict(stopper.state_dict())
    assert restored.should_stop and restored.best == 1.0


def test_metrics_known_values():
    metrics = compute_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ["a", "b"])
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert metrics["recall_macro"] == 0.75


def test_all_plots_are_written(tmp_path):
    history = {k: [1.0, 0.5] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    probabilities = np.eye(3)[[0, 1, 2, 0]]
    labels = np.array([0, 1, 1, 0])
    names = ["a", "b", "c"]
    paths = [
        plots.plot_history(history, tmp_path / "history.png"),
        plots.plot_confusion_matrix(np.eye(3, dtype=int), names, tmp_path / "cm.png"),
        plots.plot_predictions(np.zeros((4, 1, 8, 8)), labels, probabilities, names,
                               tmp_path / "images.png"),
        plots.plot_predictions(np.zeros((4, 3, 8, 8)), labels, probabilities, names,
                               tmp_path / "rgb.png"),
        plots.plot_predictions(np.zeros((4, 5)), labels, probabilities, names,
                               tmp_path / "table.png"),
        plots.plot_architecture(784, [256, 128], 10, "relu", 0.2, True, tmp_path / "arch.png"),
    ]
    assert all(p.stat().st_size > 0 for p in paths)


def test_cli_only_keeps_given_train_arguments():
    args = vars(build_parser().parse_args(["train", "--epochs", "3", "--no-batch-norm"]))
    assert args == {"command": "train", "epochs": 3, "batch_norm": False}


def test_predict_inputs_are_preprocessed(tmp_path):
    payload = {
        "input_shape": [1, 4, 4],
        "preprocessor": {"mean": [0.5], "std": [0.5], "fill": None},
        "feature_names": None,
    }
    np.save(tmp_path / "x.npy", np.full((4, 4), 255, dtype=np.uint8))
    np.testing.assert_allclose(load_inputs(str(tmp_path / "x.npy"), payload), 1.0)
    Image.new("L", (9, 9), 0).save(tmp_path / "x.png")
    np.testing.assert_allclose(load_inputs(str(tmp_path / "x.png"), payload), -1.0)

    table = {
        "input_shape": [2],
        "preprocessor": {"mean": [0.0, 0.0], "std": [1.0, 1.0], "fill": [9.0, 9.0]},
        "feature_names": ["a", "b"],
    }
    (tmp_path / "x.csv").write_text("b,label,a\n2,0,\n")
    assert load_inputs(str(tmp_path / "x.csv"), table).tolist() == [[9.0, 2.0]]
