"""Grafik training, confusion matrix, prediksi, dan arsitektur.

Memakai ``matplotlib.figure.Figure`` langsung sehingga jalan tanpa layar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch


def _save(figure: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_history(history: dict[str, list[float]], path: str | Path) -> Path:
    """Grafik loss dan accuracy untuk training dan validation."""
    figure = Figure(figsize=(10, 4))
    axes = figure.subplots(1, 2)
    epochs = range(1, len(history["train_loss"]) + 1)
    for axis, key, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        axis.plot(epochs, history[f"train_{key}"], marker="o", label="train")
        axis.plot(epochs, history[f"val_{key}"], marker="o", label="validation")
        axis.set(title=title, xlabel="epoch")
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.legend()
    return _save(figure, path)


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]], class_names: list[str], path: str | Path
) -> Path:
    """Heatmap confusion matrix (angka ditampilkan bila kelas <= 20)."""
    counts = np.asarray(matrix)
    size = max(5.0, 0.5 * len(class_names))
    figure = Figure(figsize=(size + 1, size))
    axis = figure.subplots()
    image = axis.imshow(counts, cmap="Blues")
    figure.colorbar(image, ax=axis)
    ticks = range(len(class_names))
    axis.set_xticks(ticks, class_names, rotation=45, ha="right")
    axis.set_yticks(ticks, class_names)
    axis.set(xlabel="Prediksi", ylabel="Sebenarnya", title="Confusion matrix")
    if len(class_names) <= 20:
        threshold = counts.max() / 2
        for (row, col), value in np.ndenumerate(counts):
            axis.text(
                col, row, str(value), ha="center", va="center", fontsize=8,
                color="white" if value > threshold else "black",
            )
    return _save(figure, path)


def plot_predictions(
    x: np.ndarray,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    path: str | Path,
    count: int = 16,
) -> Path:
    """Contoh hasil prediksi.

    Data gambar ``(N, C, H, W)`` dalam rentang ``[0, 1]`` ditampilkan sebagai
    grid; data tabular ditampilkan sebagai grafik confidence.
    """
    count = min(count, len(y_true))
    predictions = probabilities[:count].argmax(axis=1)
    confidence = probabilities[:count].max(axis=1)
    correct = predictions == y_true[:count]
    if x.ndim == 4 and x.shape[1] in (1, 3):
        columns = min(4, count)
        rows = int(np.ceil(count / columns))
        figure = Figure(figsize=(2.5 * columns, 2.8 * rows))
        axes = np.atleast_1d(figure.subplots(rows, columns, squeeze=False)).ravel()
        for axis in axes:
            axis.axis("off")
        for i in range(count):
            image = np.clip(x[i].transpose(1, 2, 0), 0.0, 1.0)
            if image.shape[2] == 1:
                axes[i].imshow(image[:, :, 0], cmap="gray", vmin=0, vmax=1)
            else:
                axes[i].imshow(image)
            axes[i].set_title(
                f"pred {class_names[predictions[i]]} ({confidence[i]:.0%})\n"
                f"asli {class_names[y_true[i]]}",
                color="green" if correct[i] else "red",
                fontsize=9,
            )
    else:
        figure = Figure(figsize=(8, 0.4 * count + 1))
        axis = figure.subplots()
        colors = ["tab:green" if ok else "tab:red" for ok in correct]
        axis.barh(range(count), confidence, color=colors)
        labels = [
            f"asli {class_names[y_true[i]]} / pred {class_names[predictions[i]]}"
            for i in range(count)
        ]
        axis.set_yticks(range(count), labels)
        axis.invert_yaxis()
        axis.set(xlim=(0, 1), xlabel="confidence", title="Hasil prediksi")
    return _save(figure, path)


def plot_architecture(
    input_size: int,
    hidden_sizes: Sequence[int],
    num_classes: int,
    activation: str,
    dropout: float,
    batch_norm: bool,
    path: str | Path,
) -> Path:
    """Diagram arsitektur berbentuk tumpukan blok."""
    hidden = ["Linear"]
    if batch_norm:
        hidden.append("BatchNorm")
    hidden.append(activation)
    if dropout > 0:
        hidden.append(f"Dropout {dropout:g}")
    blocks = [f"Input: {input_size}"]
    blocks += [f"Hidden {i}: {n}\n{' > '.join(hidden)}" for i, n in enumerate(hidden_sizes, 1)]
    blocks.append(f"Output: {num_classes}\nLinear > softmax")

    figure = Figure(figsize=(6, 1.1 * len(blocks)))
    axis = figure.subplots()
    axis.axis("off")
    axis.set(xlim=(0, 1), ylim=(0, len(blocks)))
    for i, text in enumerate(blocks):
        y = len(blocks) - i - 1
        axis.add_patch(
            FancyBboxPatch(
                (0.08, y + 0.2), 0.84, 0.6, boxstyle="round,pad=0.02",
                facecolor="#dbe9f6", edgecolor="#2b5d8a",
            )
        )
        axis.text(0.5, y + 0.5, text, ha="center", va="center", fontsize=9)
        if i < len(blocks) - 1:
            axis.annotate(
                "", xy=(0.5, y - 0.18), xytext=(0.5, y + 0.18),
                arrowprops={"arrowstyle": "->"},
            )
    return _save(figure, path)
