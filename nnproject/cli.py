"""Antarmuka command line: ``train``, ``evaluate``, dan ``predict``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nnproject.config import ACTIVATION_NAMES, DATASETS, OPTIMIZERS, SCHEDULERS, Config
from nnproject.data.custom import (
    IMAGE_EXTENSIONS, load_image, read_feature_table, to_float,
)
from nnproject.data.pipeline import DataBundle, prepare_data
from nnproject.data.preprocessing import Preprocessor
from nnproject.evaluation.metrics import compute_metrics
from nnproject.visualization import plots

# Pengaturan yang boleh diubah saat resume tanpa merusak checkpoint.
RESUMABLE = {"epochs", "device", "data_dir", "data_path", "out_dir"}


def build_parser() -> argparse.ArgumentParser:
    """Definisikan argumen command line."""
    parser = argparse.ArgumentParser(prog="nnproject", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    # SUPPRESS: hanya argumen yang benar-benar diberikan yang menimpa config.
    train = commands.add_parser("train", argument_default=argparse.SUPPRESS)
    train.add_argument("--config", help="file YAML/JSON")
    train.add_argument("--resume", help="checkpoint .pth (misal last.pth)")
    train.add_argument("--dataset", choices=DATASETS)
    train.add_argument("--data-dir")
    train.add_argument("--data-path")
    train.add_argument("--label-column")
    train.add_argument("--hidden-sizes", type=int, nargs="+")
    train.add_argument("--activation", choices=ACTIVATION_NAMES)
    train.add_argument("--dropout", type=float)
    train.add_argument("--batch-norm", action=argparse.BooleanOptionalAction)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--lr", type=float)
    train.add_argument("--epochs", type=int)
    train.add_argument("--optimizer", choices=OPTIMIZERS)
    train.add_argument("--scheduler", choices=SCHEDULERS)
    train.add_argument("--patience", type=int)
    train.add_argument("--limit-train", type=int)
    train.add_argument("--seed", type=int)
    train.add_argument("--device")
    train.add_argument("--out-dir")

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data-dir")
    evaluate.add_argument("--data-path")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--out-dir", default="runs/eval")

    predict = commands.add_parser("predict")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--input", required=True, help="gambar, .csv, atau .npy")
    predict.add_argument("--device", default="auto")
    return parser


def write_report(model: Any, config: Config, data: DataBundle, device: Any, out_dir: Path) -> dict:
    """Evaluasi pada test set lalu tulis metrik dan grafik."""
    from nnproject.training.trainer import predict_proba

    probabilities = predict_proba(model, data.x_test, device)
    metrics = compute_metrics(data.y_test, probabilities.argmax(axis=1), data.class_names)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plots.plot_confusion_matrix(
        metrics["confusion_matrix"], data.class_names, out_dir / "confusion_matrix.png"
    )
    sample = data.x_test[:16]
    if sample.ndim == 4:
        sample = data.preprocessor.inverse_transform(sample)
    plots.plot_predictions(
        sample, data.y_test[:16], probabilities[:16], data.class_names,
        out_dir / "predictions.png",
    )
    plots.plot_architecture(
        int(np.prod(data.input_shape)), config.hidden_sizes, len(data.class_names),
        config.activation, config.dropout, config.batch_norm,
        out_dir / "architecture.png",
    )
    for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        print(f"test {name}: {metrics[name]:.4f}")
    return metrics


def run_train(args: dict[str, Any]) -> None:
    """Jalankan training baru atau lanjutkan dari checkpoint."""
    from nnproject.device import get_device
    from nnproject.training.checkpoint import build_model, load_checkpoint
    from nnproject.training.trainer import Trainer, set_seed

    config_file = args.pop("config", None)
    resume_path = args.pop("resume", None)
    checkpoint = None
    preprocessor, class_names = None, None
    if resume_path:
        blocked = set(args) - RESUMABLE
        if config_file or blocked:
            raise ValueError(f"Saat resume hanya boleh mengubah: {sorted(RESUMABLE)}")
        checkpoint = load_checkpoint(resume_path)
        config = Config.from_dict({**checkpoint["config"], **args})
        preprocessor = Preprocessor(**checkpoint["preprocessor"])
        class_names = checkpoint["class_names"]
    else:
        values = Config.read_file(config_file) if config_file else {}
        config = Config.from_dict({**values, **args})

    device = get_device(config.device)
    set_seed(config.seed)
    data = prepare_data(config, preprocessor, class_names)
    model = build_model(config, data.input_shape, len(data.class_names))
    parameters = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"device={device} parameter={parameters:,} train={len(data.y_train)} "
          f"val={len(data.y_val)} test={len(data.y_test)}")

    trainer = Trainer(model, config, data, device)
    if checkpoint is not None:
        trainer.resume(checkpoint)
    history = trainer.fit()

    out_dir = Path(config.out_dir)
    plots.plot_history(history, out_dir / "history.png")
    write_report(trainer.model, config, data, device, out_dir)
    print(f"total waktu training: {sum(history['epoch_time']):.1f}s")
    print(f"hasil tersimpan di {out_dir}")


def run_evaluate(args: argparse.Namespace) -> None:
    """Evaluasi model tersimpan pada test set."""
    from nnproject.device import get_device
    from nnproject.training.checkpoint import load_model

    device = get_device(args.device)
    model, payload = load_model(args.checkpoint, device)
    values = dict(payload["config"])
    for key in ("data_dir", "data_path"):
        if getattr(args, key):
            values[key] = getattr(args, key)
    config = Config.from_dict(values)
    data = prepare_data(config, Preprocessor(**payload["preprocessor"]), payload["class_names"])
    write_report(model, config, data, device, Path(args.out_dir))


def load_inputs(path: str, payload: dict[str, Any]) -> np.ndarray:
    """Baca input prediksi dan terapkan preprocessing yang sama dengan training."""
    shape = tuple(payload["input_shape"])
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        if len(shape) != 3 or shape[1] != shape[2] or shape[0] not in (1, 3):
            raise ValueError("Model ini tidak menerima input gambar")
        x = load_image(path, shape[1], grayscale=shape[0] == 1)[None]
    elif suffix == ".csv":
        frame = pd.read_csv(path)
        names = payload["feature_names"]
        if names is None:
            raise ValueError("Model ini tidak dilatih dari CSV")
        missing = [n for n in names if n not in frame.columns]
        if missing:
            raise ValueError(f"Kolom fitur hilang: {missing}")
        x = read_feature_table(frame[names])
    elif suffix == ".npy":
        x = to_float(np.load(path, allow_pickle=False))
        if len(shape) == 3 and shape[0] == 1 and x.shape[-2:] == shape[1:] and x.ndim < 4:
            x = x.reshape(-1, *shape)
        elif x.shape == shape:
            x = x[None]
    else:
        raise ValueError("Input harus berupa gambar, .csv, atau .npy")
    if x.shape[1:] != shape:
        raise ValueError(f"Bentuk input {x.shape[1:]} tidak cocok dengan model {shape}")
    return Preprocessor(**payload["preprocessor"]).transform(x)


def run_predict(args: argparse.Namespace) -> None:
    """Cetak kelas dan confidence untuk tiap input."""
    from nnproject.device import get_device
    from nnproject.training.checkpoint import load_model
    from nnproject.training.trainer import predict_proba

    device = get_device(args.device)
    model, payload = load_model(args.checkpoint, device)
    probabilities = predict_proba(model, load_inputs(args.input, payload), device)
    for i, row in enumerate(probabilities):
        best = int(row.argmax())
        print(f"{i}: {payload['class_names'][best]} ({row[best]:.2%})")


def main(argv: list[str] | None = None) -> int:
    """Titik masuk CLI; kembalikan exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            values = vars(args)
            values.pop("command")
            run_train(values)
        elif args.command == "evaluate":
            run_evaluate(args)
        else:
            run_predict(args)
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        print("PyTorch belum terpasang: pip install -r requirements.txt", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
