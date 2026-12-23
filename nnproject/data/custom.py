"""Loader untuk dataset sendiri: CSV, NumPy, dan folder gambar."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


def to_float(x: np.ndarray) -> np.ndarray:
    """Ubah ke float32; data uint8 (piksel) diskalakan ke ``[0, 1]``."""
    if x.dtype == np.uint8:
        return x.astype(np.float32) / 255.0
    return x.astype(np.float32)


def read_feature_table(frame: pd.DataFrame) -> np.ndarray:
    """Ubah DataFrame fitur numerik menjadi array float32 (NaN dipertahankan)."""
    non_numeric = frame.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    if non_numeric:
        raise ValueError(
            f"Kolom fitur harus numerik, encode dulu kolom berikut: {non_numeric}"
        )
    return frame.to_numpy(dtype=np.float32, na_value=np.nan)


def load_csv(path: str | Path, label_column: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Muat CSV berheader.

    Returns:
        ``(X, y, nama_fitur)``.
    """
    frame = pd.read_csv(path)
    if label_column not in frame.columns:
        raise ValueError(f"Kolom label '{label_column}' tidak ada di {path}")
    if frame[label_column].isna().any():
        raise ValueError("Kolom label memiliki nilai kosong")
    labels = frame.pop(label_column)
    return read_feature_table(frame), labels.to_numpy(), [str(c) for c in frame.columns]


def load_numpy(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Muat file ``.npz`` (kunci ``X`` dan ``y``) atau folder ``X.npy`` + ``y.npy``.

    Gambar harus berformat ``(N, H, W)`` atau ``(N, C, H, W)``.
    """
    path = Path(path)
    if path.is_dir():
        x = np.load(path / "X.npy", allow_pickle=False)
        y = np.load(path / "y.npy", allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            x, y = archive["X"], archive["y"]
    if x.ndim not in (2, 3, 4):
        raise ValueError("X harus 2D (tabular), 3D, atau 4D (gambar)")
    if y.ndim != 1 or len(x) != len(y):
        raise ValueError("y harus 1D dengan panjang sama dengan X")
    if x.ndim == 3:
        x = x[:, None]
    return to_float(x), y


def load_image(path: str | Path, image_size: int, grayscale: bool) -> np.ndarray:
    """Muat satu gambar menjadi array ``(C, H, W)`` dalam rentang ``[0, 1]``."""
    with Image.open(path) as source:
        image = source.convert("L" if grayscale else "RGB")
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array[None] if grayscale else array.transpose(2, 0, 1)


def load_image_folder(
    root: str | Path, image_size: int, grayscale: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Muat dataset berstruktur ``root/<nama_kelas>/<gambar>``."""
    images, labels = [], []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for file in sorted(folder.iterdir()):
            if file.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(load_image(file, image_size, grayscale))
                labels.append(folder.name)
    if not images:
        raise ValueError(f"Tidak ada gambar di subfolder {root}")
    return np.stack(images), np.array(labels)
