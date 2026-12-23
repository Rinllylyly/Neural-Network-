"""Konfigurasi eksperimen."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DATASETS = ("mnist", "cifar10", "csv", "numpy", "image_folder")
ACTIVATION_NAMES = ("relu", "gelu", "sigmoid", "softmax")
OPTIMIZERS = ("adam", "sgd")
SCHEDULERS = ("none", "step", "plateau", "cosine")

_INT_FIELDS = (
    "image_size", "batch_size", "epochs", "patience", "seed",
    "scheduler_step_size", "scheduler_patience",
)
_FLOAT_FIELDS = (
    "val_fraction", "test_fraction", "dropout", "lr", "momentum",
    "weight_decay", "scheduler_gamma", "min_delta",
)


@dataclass
class Config:
    """Seluruh pengaturan dataset, model, dan training."""

    # Data
    dataset: str = "mnist"
    data_dir: str = "data"
    data_path: str | None = None
    label_column: str = "label"
    image_size: int = 28
    grayscale: bool = True
    val_fraction: float = 0.1
    test_fraction: float = 0.2
    limit_train: int | None = None
    # Model
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 128])
    activation: str = "relu"
    dropout: float = 0.2
    batch_norm: bool = True
    # Training
    batch_size: int = 128
    lr: float = 1e-3
    epochs: int = 10
    optimizer: str = "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0
    scheduler: str = "plateau"
    scheduler_step_size: int = 5
    scheduler_gamma: float = 0.5
    scheduler_patience: int = 2
    patience: int = 5
    min_delta: float = 0.0
    seed: int = 42
    device: str = "auto"
    out_dir: str = "runs/default"

    def __post_init__(self) -> None:
        # YAML membaca "1e-3" sebagai string, jadi tipe angka dipaksa di sini.
        for name in _INT_FIELDS:
            setattr(self, name, int(getattr(self, name)))
        for name in _FLOAT_FIELDS:
            setattr(self, name, float(getattr(self, name)))
        self.hidden_sizes = [int(size) for size in self.hidden_sizes]
        if self.limit_train is not None:
            self.limit_train = int(self.limit_train)
        self.validate()

    def validate(self) -> None:
        """Periksa nilai konfigurasi; lempar ``ValueError`` bila tidak valid."""
        choices = {
            "dataset": DATASETS,
            "activation": ACTIVATION_NAMES,
            "optimizer": OPTIMIZERS,
            "scheduler": SCHEDULERS,
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} harus salah satu dari {allowed}")
        for name in ("batch_norm", "grayscale"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} harus true atau false")
        if not self.hidden_sizes or min(self.hidden_sizes) < 1:
            raise ValueError("hidden_sizes harus berisi bilangan positif")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout harus di rentang [0, 1)")
        if self.batch_size < 1 or self.epochs < 1 or self.lr <= 0:
            raise ValueError("batch_size, epochs, dan lr harus positif")
        if self.batch_norm and self.batch_size < 2:
            raise ValueError("batch_norm membutuhkan batch_size minimal 2")
        if not 0.0 < self.val_fraction < 1.0 or not 0.0 < self.test_fraction < 1.0:
            raise ValueError("val_fraction dan test_fraction harus di antara 0 dan 1")
        if self.val_fraction + self.test_fraction >= 1.0:
            raise ValueError("val_fraction + test_fraction harus kurang dari 1")
        if not 0.0 < self.scheduler_gamma < 1.0:
            raise ValueError("scheduler_gamma harus di antara 0 dan 1")
        if self.scheduler_step_size < 1 or self.image_size < 1:
            raise ValueError("scheduler_step_size dan image_size harus positif")
        if self.limit_train is not None and self.limit_train < 2:
            raise ValueError("limit_train minimal 2")
        if self.dataset in ("csv", "numpy", "image_folder") and not self.data_path:
            raise ValueError(f"dataset '{self.dataset}' membutuhkan data_path")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Config":
        """Buat ``Config`` dari dictionary dan tolak kunci yang tidak dikenal."""
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Kunci konfigurasi tidak dikenal: {sorted(unknown)}")
        return cls(**values)

    @staticmethod
    def read_file(path: str | Path) -> dict[str, Any]:
        """Baca file YAML atau JSON menjadi dictionary."""
        with open(path, encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def to_dict(self) -> dict[str, Any]:
        """Kembalikan konfigurasi sebagai dictionary biasa."""
        return asdict(self)
