"""Unduh dan baca MNIST serta CIFAR-10 tanpa torchvision."""

from __future__ import annotations

import gzip
import hashlib
import pickle
import shutil
import struct
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
MNIST_FILES = {
    "x_train": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "y_train": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "x_test": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "y_test": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(urls: list[str], destination: Path, md5: str) -> Path:
    """Unduh file (mencoba tiap URL) dan verifikasi checksum MD5.

    File yang sudah ada dengan checksum benar tidak diunduh ulang.
    """
    if destination.exists() and _md5(destination) == md5:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    errors = []
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(partial, "wb") as handle:
                    shutil.copyfileobj(response, handle)
            if _md5(partial) != md5:
                raise OSError("checksum tidak cocok")
            partial.replace(destination)
            return destination
        except OSError as error:
            errors.append(f"{url}: {error}")
    partial.unlink(missing_ok=True)
    raise RuntimeError(
        f"Gagal mengunduh {destination.name}. Letakkan file tersebut secara manual "
        f"di {destination.parent}. Detail: {errors}"
    )


def read_idx(path: str | Path) -> np.ndarray:
    """Baca file IDX (unsigned byte), boleh terkompresi gzip."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        data = handle.read()
    zeros, dtype_code, ndim = struct.unpack(">HBB", data[:4])
    if zeros != 0 or dtype_code != 0x08:
        raise ValueError(f"{path} bukan file IDX unsigned byte")
    shape = struct.unpack(f">{ndim}I", data[4 : 4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_mnist(root: str | Path) -> Arrays:
    """Muat MNIST: gambar berbentuk ``(N, 1, 28, 28)`` bertipe uint8."""
    folder = Path(root) / "mnist"
    arrays = {}
    for key, (name, md5) in MNIST_FILES.items():
        path = download([base + name for base in MNIST_MIRRORS], folder / name, md5)
        arrays[key] = read_idx(path)
    return (
        arrays["x_train"][:, None],
        arrays["y_train"].astype(np.int64),
        arrays["x_test"][:, None],
        arrays["y_test"].astype(np.int64),
    )


def read_cifar_archive(path: str | Path) -> Arrays:
    """Baca arsip ``cifar-10-python.tar.gz`` tanpa mengekstraknya ke disk.

    Arsip berisi pickle, jadi hanya berikan file tepercaya
    (``load_cifar10`` memverifikasi checksum lebih dulu).
    """
    batches: dict[str, dict] = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if name.startswith("data_batch_") or name == "test_batch":
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError(f"{member.name} bukan file biasa")
                batches[name] = pickle.load(handle, encoding="bytes")

    def stack(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        images = np.concatenate([batches[n][b"data"] for n in names])
        labels = np.concatenate([batches[n][b"labels"] for n in names])
        return images.reshape(-1, 3, 32, 32), labels.astype(np.int64)

    train_names = sorted(n for n in batches if n.startswith("data_batch_"))
    if not train_names or "test_batch" not in batches:
        raise ValueError(f"Isi arsip CIFAR-10 tidak lengkap: {path}")
    return (*stack(train_names), *stack(["test_batch"]))


def load_cifar10(root: str | Path) -> Arrays:
    """Muat CIFAR-10: gambar berbentuk ``(N, 3, 32, 32)`` bertipe uint8."""
    path = download([CIFAR_URL], Path(root) / "cifar-10-python.tar.gz", CIFAR_MD5)
    return read_cifar_archive(path)
