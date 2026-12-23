"""MLP dengan forward dan backpropagation manual memakai NumPy.

Tujuannya memperlihatkan apa yang dikerjakan Autograd. Untuk training serius
gunakan ``nnproject.models.mlp``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.special import erf

EPS = 1e-5


def softmax(z: np.ndarray) -> np.ndarray:
    """Softmax per baris yang stabil secara numerik."""
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def activate(name: str, z: np.ndarray) -> np.ndarray:
    """Fungsi aktivasi ReLU, GELU, Sigmoid, atau Softmax."""
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "gelu":
        return 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-z))
    if name == "softmax":
        return softmax(z)
    raise ValueError(f"Aktivasi tidak dikenal: {name}")


def activation_backward(name: str, z: np.ndarray, out: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """Aturan rantai melewati fungsi aktivasi."""
    if name == "relu":
        return grad * (z > 0)
    if name == "gelu":
        cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
        pdf = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
        return grad * (cdf + z * pdf)
    if name == "sigmoid":
        return grad * out * (1.0 - out)
    return out * (grad - (grad * out).sum(axis=1, keepdims=True))


class NumpyMLP:
    """MLP dengan Dropout, Batch Normalization, dan SGD."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
        seed: int = 0,
    ) -> None:
        self.activation = activation
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.num_layers = len(layer_sizes) - 1
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self.running: dict[str, np.ndarray] = {}
        for i, (a, b) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            self.params[f"W{i}"] = self.rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
            self.params[f"b{i}"] = np.zeros(b)
            if batch_norm and i < self.num_layers - 1:
                self.params[f"gamma{i}"] = np.ones(b)
                self.params[f"beta{i}"] = np.zeros(b)
                self.running[f"mean{i}"] = np.zeros(b)
                self.running[f"var{i}"] = np.ones(b)

    def forward(
        self, x: np.ndarray, training: bool = False
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Forward propagation.

        Returns:
            Probabilitas kelas dan cache untuk backpropagation.
        """
        caches: list[dict[str, Any]] = []
        p = self.params
        for i in range(self.num_layers - 1):
            cache: dict[str, Any] = {"x": x}
            z = x @ p[f"W{i}"] + p[f"b{i}"]
            if self.batch_norm:
                if training:
                    mean, var = z.mean(axis=0), z.var(axis=0)
                    for key, value in ((f"mean{i}", mean), (f"var{i}", var)):
                        self.running[key] = 0.9 * self.running[key] + 0.1 * value
                else:
                    mean, var = self.running[f"mean{i}"], self.running[f"var{i}"]
                std = np.sqrt(var + EPS)
                z_hat = (z - mean) / std
                cache.update(z_hat=z_hat, std=std)
                z = p[f"gamma{i}"] * z_hat + p[f"beta{i}"]
            out = activate(self.activation, z)
            cache.update(z=z, out=out)
            if training and self.dropout > 0:
                mask = (self.rng.random(out.shape) >= self.dropout) / (1.0 - self.dropout)
                cache["mask"] = mask
                out = out * mask
            caches.append(cache)
            x = out
        last = self.num_layers - 1
        caches.append({"x": x})
        return softmax(x @ p[f"W{last}"] + p[f"b{last}"]), caches

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """Cross-entropy dan gradiennya lewat backpropagation."""
        probs, caches = self.forward(x, training=True)
        n = len(y)
        loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())

        grad = probs.copy()
        grad[np.arange(n), y] -= 1.0
        grad /= n

        grads: dict[str, np.ndarray] = {}
        for i in reversed(range(self.num_layers)):
            cache = caches[i]
            if i < self.num_layers - 1:
                if "mask" in cache:
                    grad = grad * cache["mask"]
                grad = activation_backward(self.activation, cache["z"], cache["out"], grad)
                if self.batch_norm:
                    z_hat = cache["z_hat"]
                    grads[f"gamma{i}"] = (grad * z_hat).sum(axis=0)
                    grads[f"beta{i}"] = grad.sum(axis=0)
                    d_hat = grad * self.params[f"gamma{i}"]
                    grad = (
                        n * d_hat - d_hat.sum(axis=0) - z_hat * (d_hat * z_hat).sum(axis=0)
                    ) / (n * cache["std"])
            grads[f"W{i}"] = cache["x"].T @ grad
            grads[f"b{i}"] = grad.sum(axis=0)
            grad = grad @ self.params[f"W{i}"].T
        return loss, grads

    def step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        """Satu langkah SGD."""
        for name, grad in grads.items():
            self.params[name] -= lr * grad

    def fit(
        self, x: np.ndarray, y: np.ndarray,
        epochs: int = 10, batch_size: int = 32, lr: float = 0.1,
    ) -> list[float]:
        """Latih model dan kembalikan loss rata-rata tiap epoch."""
        history = []
        for _ in range(epochs):
            order = self.rng.permutation(len(y))
            total, seen = 0.0, 0
            for start in range(0, len(y), batch_size):
                batch = order[start : start + batch_size]
                if self.batch_norm and len(batch) < 2:
                    continue
                loss, grads = self.loss_and_grads(x[batch], y[batch])
                self.step(grads, lr)
                total += loss * len(batch)
                seen += len(batch)
            history.append(total / seen)
        return history

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Indeks kelas dengan probabilitas tertinggi."""
        return self.forward(x)[0].argmax(axis=1)
