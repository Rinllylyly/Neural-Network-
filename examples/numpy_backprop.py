"""Demo backpropagation manual pada dataset digits 8x8 bawaan scikit-learn.

Jalankan: ``python -m examples.numpy_backprop``. Ini bukan MNIST dan tidak
memakai PyTorch.
"""

from __future__ import annotations

import time

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from nnproject.data.preprocessing import Preprocessor
from nnproject.models.numpy_mlp import NumpyMLP


def main() -> float:
    """Latih ``NumpyMLP`` dan kembalikan akurasi test."""
    x, y = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x.astype("float32"), y, test_size=0.2, random_state=42, stratify=y
    )
    preprocessor = Preprocessor().fit(x_train)
    model = NumpyMLP([64, 64, 32, 10], dropout=0.1, batch_norm=True, seed=42)

    start = time.perf_counter()
    losses = model.fit(preprocessor.transform(x_train), y_train, epochs=20, lr=0.05)
    elapsed = time.perf_counter() - start

    accuracy = float((model.predict(preprocessor.transform(x_test)) == y_test).mean())
    print(f"loss epoch pertama={losses[0]:.4f} terakhir={losses[-1]:.4f}")
    print(f"test accuracy={accuracy:.4f} waktu={elapsed:.1f}s")
    return accuracy


if __name__ == "__main__":
    main()
