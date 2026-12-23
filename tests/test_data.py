"""Test loader, preprocessing, dan pipeline data (tanpa PyTorch)."""

import gzip
import io
import pickle
import struct
import tarfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from nnproject.config import Config
from nnproject.data import benchmarks, custom
from nnproject.data.pipeline import prepare_data
from nnproject.data.preprocessing import Preprocessor, encode_labels


def test_read_idx(tmp_path):
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    path = tmp_path / "images.gz"
    with gzip.open(path, "wb") as handle:
        handle.write(struct.pack(">HBBIII", 0, 8, 3, 2, 3, 4) + images.tobytes())
    np.testing.assert_array_equal(benchmarks.read_idx(path), images)


def test_read_cifar_archive(tmp_path):
    path = tmp_path / "cifar.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ("data_batch_1", "data_batch_2", "test_batch"):
            blob = pickle.dumps(
                {b"data": np.zeros((2, 3072), dtype=np.uint8), b"labels": [1, 2]}
            )
            info = tarfile.TarInfo(f"cifar-10-batches-py/{name}")
            info.size = len(blob)
            archive.addfile(info, io.BytesIO(blob))
    x_train, y_train, x_test, y_test = benchmarks.read_cifar_archive(path)
    assert x_train.shape == (4, 3, 32, 32)
    assert x_test.shape == (2, 3, 32, 32)
    assert y_train.tolist() == [1, 2, 1, 2]
    assert y_test.tolist() == [1, 2]


def test_csv_loader_and_pipeline(tmp_path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    frame.loc[0, "a"] = np.nan
    frame["label"] = ["kucing", "anjing"] * 30
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)

    config = Config(dataset="csv", data_path=str(path), val_fraction=0.2, test_fraction=0.2)
    data = prepare_data(config)
    assert data.class_names == ["anjing", "kucing"]
    assert data.feature_names == ["a", "b", "c"]
    assert (len(data.y_train), len(data.y_val), len(data.y_test)) == (36, 12, 12)
    assert not np.isnan(np.concatenate([data.x_train, data.x_val, data.x_test])).any()
    np.testing.assert_allclose(data.x_train.mean(axis=0), 0.0, atol=1e-5)


def test_csv_rejects_text_features(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": ["x", "y"], "label": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="numerik"):
        custom.load_csv(path, "label")


def test_numpy_loader_scales_uint8_images(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, X=np.full((4, 5, 5), 255, dtype=np.uint8), y=np.arange(4))
    x, y = custom.load_numpy(path)
    assert x.shape == (4, 1, 5, 5) and x.max() == 1.0 and len(y) == 4


def test_image_folder(tmp_path):
    for name, shade in (("hitam", 0), ("putih", 255)):
        (tmp_path / name).mkdir()
        for i in range(10):
            Image.new("L", (12, 12), shade).save(tmp_path / name / f"{i}.png")
    config = Config(
        dataset="image_folder", data_path=str(tmp_path), image_size=8,
        val_fraction=0.2, test_fraction=0.2,
    )
    data = prepare_data(config)
    assert data.input_shape == (1, 8, 8)
    assert data.class_names == ["hitam", "putih"]
    rgb = custom.load_image(tmp_path / "putih" / "0.png", 8, grayscale=False)
    assert rgb.shape == (3, 8, 8)


def test_preprocessor_roundtrip_per_channel():
    x = np.random.default_rng(0).random((8, 3, 4, 4)).astype(np.float32)
    fitted = Preprocessor().fit(x)
    restored = Preprocessor(**fitted.state_dict())
    z = restored.transform(x)
    np.testing.assert_allclose(z.mean(axis=(0, 2, 3)), 0.0, atol=1e-5)
    np.testing.assert_allclose(restored.inverse_transform(z), x, atol=1e-5)


def test_labels_keep_numeric_order():
    encoded, names = encode_labels(np.array([10, 2, 9]))
    assert names == ["2", "9", "10"]
    assert encoded.tolist() == [2, 0, 1]
    with pytest.raises(ValueError):
        encode_labels(np.array([3]), names)
