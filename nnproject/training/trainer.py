"""Training loop dengan validation, scheduler, early stopping, dan resume."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnproject.config import Config
from nnproject.data.pipeline import DataBundle
from nnproject.models.mlp import MLP
from nnproject.training.checkpoint import save_checkpoint
from nnproject.training.early_stopping import EarlyStopping

HISTORY_KEYS = ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time")


def set_seed(seed: int) -> None:
    """Set seed untuk Python, NumPy, dan PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    """Buat optimizer Adam atau SGD."""
    if config.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )


def build_scheduler(optimizer: torch.optim.Optimizer, config: Config) -> Any:
    """Buat learning rate scheduler, atau ``None``."""
    schedulers = torch.optim.lr_scheduler
    if config.scheduler == "step":
        return schedulers.StepLR(
            optimizer, step_size=config.scheduler_step_size, gamma=config.scheduler_gamma
        )
    if config.scheduler == "plateau":
        return schedulers.ReduceLROnPlateau(
            optimizer, factor=config.scheduler_gamma, patience=config.scheduler_patience
        )
    if config.scheduler == "cosine":
        return schedulers.CosineAnnealingLR(optimizer, T_max=config.epochs)
    return None


def _to_dataset(x: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    )


class Trainer:
    """Kelola training satu model dan file keluarannya di ``config.out_dir``.

    File yang ditulis: ``last.pth`` (untuk resume), ``best.pth`` (validation
    loss terbaik), ``model.pth`` (model akhir), dan ``history.csv``.
    """

    def __init__(
        self, model: MLP, config: Config, data: DataBundle, device: torch.device
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.data = data
        self.device = device
        self.out_dir = Path(config.out_dir)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = build_scheduler(self.optimizer, config)
        self.early_stopping = EarlyStopping(config.patience, config.min_delta)
        self.history: dict[str, list[float]] = {key: [] for key in HISTORY_KEYS}
        self.epoch = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def run_epoch(self, loader: DataLoader, training: bool) -> tuple[float, float]:
        """Satu epoch; kembalikan ``(loss, accuracy)``."""
        self.model.train(training)
        total_loss, correct, count = 0.0, 0, 0
        with torch.set_grad_enabled(training):
            for inputs, targets in loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                logits = self.model(inputs)  # forward propagation
                loss = self.criterion(logits, targets)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()  # backpropagation via Autograd
                    self.optimizer.step()
                total_loss += loss.item() * len(targets)
                correct += (logits.argmax(dim=1) == targets).sum().item()
                count += len(targets)
        return total_loss / count, correct / count

    def fit(self) -> dict[str, list[float]]:
        """Latih sampai ``config.epochs`` atau early stopping."""
        config = self.config
        train_set = _to_dataset(self.data.x_train, self.data.y_train)
        generator = torch.Generator()
        # BatchNorm gagal pada batch berisi 1 sampel.
        drop_last = config.batch_norm and len(train_set) % config.batch_size == 1
        train_loader = DataLoader(
            train_set,
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=drop_last,
        )
        val_loader = DataLoader(
            _to_dataset(self.data.x_val, self.data.y_val), batch_size=config.batch_size
        )

        while self.epoch < config.epochs and not self.early_stopping.should_stop:
            start = time.perf_counter()
            # Urutan batch hanya bergantung pada seed dan epoch, sehingga aman di-resume.
            generator.manual_seed(config.seed + self.epoch)
            train_loss, train_acc = self.run_epoch(train_loader, training=True)
            val_loss, val_acc = self.run_epoch(val_loader, training=False)
            lr = self.optimizer.param_groups[0]["lr"]
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif self.scheduler is not None:
                self.scheduler.step()
            elapsed = time.perf_counter() - start

            values = (train_loss, train_acc, val_loss, val_acc, lr, elapsed)
            for key, value in zip(HISTORY_KEYS, values):
                self.history[key].append(float(value))
            self.epoch += 1

            if self.early_stopping.step(val_loss):
                self.best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
                save_checkpoint(self.out_dir / "best.pth", self.checkpoint())
            save_checkpoint(self.out_dir / "last.pth", self.checkpoint())
            print(
                f"epoch {self.epoch}/{config.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"lr={lr:.2e} waktu={elapsed:.1f}s",
                flush=True,
            )

        if self.early_stopping.should_stop:
            print(f"Early stopping di epoch {self.epoch}")
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(self.out_dir / "model.pth", self.model_payload())
        pd.DataFrame(self.history).to_csv(self.out_dir / "history.csv", index_label="epoch")
        return self.history

    def model_payload(self) -> dict[str, Any]:
        """Isi minimum untuk memakai model: bobot dan metadata."""
        return {
            "model_state": self.model.state_dict(),
            "config": self.config.to_dict(),
            "preprocessor": self.data.preprocessor.state_dict(),
            "class_names": list(self.data.class_names),
            "feature_names": self.data.feature_names,
            "input_shape": list(self.data.input_shape),
        }

    def checkpoint(self) -> dict[str, Any]:
        """Isi lengkap untuk melanjutkan training."""
        return {
            **self.model_payload(),
            "epoch": self.epoch,
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": None if self.scheduler is None else self.scheduler.state_dict(),
            "early_stopping": self.early_stopping.state_dict(),
            "history": self.history,
            "best_state": self.best_state,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
        }

    def resume(self, checkpoint: dict[str, Any]) -> None:
        """Pulihkan model, optimizer, scheduler, riwayat, dan RNG."""
        if "optimizer_state" not in checkpoint:
            raise ValueError("Gunakan last.pth atau best.pth untuk resume, bukan model.pth")
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])
            if self.config.scheduler == "cosine":
                self.scheduler.T_max = self.config.epochs
        self.early_stopping.load_state_dict(checkpoint["early_stopping"])
        self.history = {key: list(checkpoint["history"][key]) for key in HISTORY_KEYS}
        self.epoch = int(checkpoint["epoch"])
        self.best_state = checkpoint["best_state"]
        torch.set_rng_state(checkpoint["rng_state"])
        cuda_states = checkpoint["cuda_rng_state"]
        if torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


@torch.no_grad()
def predict_proba(
    model: MLP, x: np.ndarray, device: torch.device, batch_size: int = 512
) -> np.ndarray:
    """Probabilitas kelas untuk array yang sudah dipreprocessing."""
    batches = torch.tensor(x, dtype=torch.float32).split(batch_size)
    return np.concatenate(
        [model.predict_proba(batch.to(device)).cpu().numpy() for batch in batches]
    )
