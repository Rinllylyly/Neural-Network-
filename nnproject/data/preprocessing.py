"""Normalisasi, imputasi, encoding label, dan pembagian data."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


class Preprocessor:
    """Standardisasi per fitur (tabular) atau per channel (gambar).

    Nilai kosong pada data tabular diisi median. Statistik hanya dihitung dari
    data training agar tidak terjadi kebocoran data.
    """

    def __init__(
        self,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        fill: list[float] | None = None,
    ) -> None:
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)
        self.fill = None if fill is None else np.asarray(fill, dtype=np.float32)

    def fit(self, x: np.ndarray) -> "Preprocessor":
        """Hitung statistik dari data training."""
        if x.ndim == 2:
            # Kolom yang seluruhnya kosong diisi 0.
            empty = np.isnan(x).all(axis=0)
            self.fill = np.nanmedian(np.where(empty, 0.0, x), axis=0).astype(np.float32)
            x = np.where(np.isnan(x), self.fill, x)
            axes: int | tuple[int, ...] = 0
        else:
            self.fill = None
            axes = (0, 2, 3)
        self.mean = x.mean(axis=axes, dtype=np.float64).astype(np.float32)
        std = x.std(axis=axes, dtype=np.float64).astype(np.float32)
        self.std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        return self

    def _stats(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mean is None or self.std is None:
            raise ValueError("Preprocessor belum di-fit")
        if x.ndim not in (2, 4) or x.shape[1] != len(self.mean):
            raise ValueError(f"Bentuk data {x.shape} tidak cocok dengan preprocessor")
        shape = (1, -1) if x.ndim == 2 else (1, -1, 1, 1)
        return self.mean.reshape(shape), self.std.reshape(shape)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Terapkan imputasi dan standardisasi."""
        mean, std = self._stats(x)
        fill = self.fill if x.ndim == 2 and self.fill is not None else 0.0
        x = np.where(np.isnan(x), fill, x)
        return ((x - mean) / std).astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Balikkan standardisasi (dipakai untuk menampilkan gambar)."""
        mean, std = self._stats(x)
        return x * std + mean

    def state_dict(self) -> dict[str, Any]:
        """Statistik dalam tipe Python biasa agar aman disimpan di ``.pth``."""
        if self.mean is None or self.std is None:
            raise ValueError("Preprocessor belum di-fit")
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "fill": None if self.fill is None else self.fill.tolist(),
        }


def encode_labels(
    labels: np.ndarray, class_names: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Petakan label apa pun menjadi indeks ``0..K-1``."""
    if class_names is None:
        class_names = [str(value) for value in np.unique(labels)]
    index = {name: i for i, name in enumerate(class_names)}
    try:
        encoded = np.array([index[str(value)] for value in labels], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"Label tidak dikenal: {error}") from None
    return encoded, class_names


def stratified_split(
    indices: np.ndarray, labels: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bagi indeks menjadi ``(sisa, bagian)``; stratified bila memungkinkan."""
    try:
        rest, part = train_test_split(
            indices, test_size=fraction, random_state=seed, stratify=labels[indices]
        )
    except ValueError:
        rest, part = train_test_split(indices, test_size=fraction, random_state=seed)
    return rest, part
