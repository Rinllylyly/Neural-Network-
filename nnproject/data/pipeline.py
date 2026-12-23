"""Gabungkan pemuatan, pembagian, dan preprocessing data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nnproject.config import Config
from nnproject.data import benchmarks, custom
from nnproject.data.preprocessing import Preprocessor, encode_labels, stratified_split


@dataclass
class DataBundle:
    """Data siap pakai beserta metadata yang perlu disimpan bersama model."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    preprocessor: Preprocessor
    feature_names: list[str] | None = None

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Bentuk satu sampel."""
        return tuple(self.x_train.shape[1:])


def prepare_data(
    config: Config,
    preprocessor: Preprocessor | None = None,
    class_names: list[str] | None = None,
) -> DataBundle:
    """Siapkan split train/validation/test sesuai konfigurasi.

    Args:
        config: konfigurasi eksperimen.
        preprocessor: statistik dari training sebelumnya (saat resume/evaluasi).
        class_names: urutan kelas dari training sebelumnya.
    """
    feature_names = None
    if config.dataset in ("mnist", "cifar10"):
        loader = benchmarks.load_mnist if config.dataset == "mnist" else benchmarks.load_cifar10
        x, y, x_test, y_test = loader(config.data_dir)
        x, x_test = custom.to_float(x), custom.to_float(x_test)
        class_names = (
            [str(i) for i in range(10)]
            if config.dataset == "mnist"
            else list(benchmarks.CIFAR_CLASSES)
        )
        train_idx, val_idx = stratified_split(
            np.arange(len(y)), y, config.val_fraction, config.seed
        )
    else:
        if config.data_path is None:
            raise ValueError("data_path wajib diisi")
        if config.dataset == "csv":
            x, labels, feature_names = custom.load_csv(config.data_path, config.label_column)
        elif config.dataset == "numpy":
            x, labels = custom.load_numpy(config.data_path)
        else:
            x, labels = custom.load_image_folder(
                config.data_path, config.image_size, config.grayscale
            )
        y, class_names = encode_labels(labels, class_names)
        rest, test_idx = stratified_split(
            np.arange(len(y)), y, config.test_fraction, config.seed
        )
        # val_fraction dihitung terhadap seluruh data.
        relative_val = config.val_fraction / (1.0 - config.test_fraction)
        train_idx, val_idx = stratified_split(rest, y, relative_val, config.seed)
        x_test, y_test = x[test_idx], y[test_idx]

    if len(class_names) < 2:
        raise ValueError("Dataset harus memiliki minimal 2 kelas")
    if config.limit_train is not None:
        train_idx = train_idx[: config.limit_train]

    x_train = x[train_idx]
    if preprocessor is None:
        preprocessor = Preprocessor().fit(x_train)

    return DataBundle(
        x_train=preprocessor.transform(x_train),
        y_train=y[train_idx],
        x_val=preprocessor.transform(x[val_idx]),
        y_val=y[val_idx],
        x_test=preprocessor.transform(x_test),
        y_test=y_test,
        class_names=class_names,
        preprocessor=preprocessor,
        feature_names=feature_names,
    )
