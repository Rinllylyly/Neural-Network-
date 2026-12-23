"""Simpan dan muat file ``.pth``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from nnproject.config import Config
from nnproject.models.mlp import MLP


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Tulis file secara atomik agar tidak rusak bila proses terputus."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Muat ke CPU dengan ``weights_only=True`` (tanpa menjalankan pickle bebas)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def build_model(config: Config, input_shape: tuple[int, ...], num_classes: int) -> MLP:
    """Bangun model dari konfigurasi."""
    return MLP(
        input_shape,
        num_classes,
        config.hidden_sizes,
        config.activation,
        config.dropout,
        config.batch_norm,
    )


def load_model(path: str | Path, device: torch.device) -> tuple[MLP, dict[str, Any]]:
    """Muat model dari ``model.pth``, ``best.pth``, atau ``last.pth``.

    Returns:
        Model dalam mode evaluasi dan seluruh isi file.
    """
    payload = load_checkpoint(path)
    config = Config.from_dict(payload["config"])
    model = build_model(config, tuple(payload["input_shape"]), len(payload["class_names"]))
    model.load_state_dict(payload["model_state"])
    return model.to(device).eval(), payload
