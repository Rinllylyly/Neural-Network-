"""Multi-layer perceptron modular dengan PyTorch (backward lewat Autograd)."""

from __future__ import annotations

from functools import partial
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
    "softmax": partial(nn.Softmax, dim=1),
}


class HiddenBlock(nn.Module):
    """Linear -> BatchNorm (opsional) -> aktivasi -> Dropout."""

    def __init__(
        self, in_features: int, out_features: int,
        activation: str, dropout: float, batch_norm: bool,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.BatchNorm1d(out_features) if batch_norm else nn.Identity()
        self.activation = ACTIVATIONS[activation]()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward propagation satu blok."""
        return self.dropout(self.activation(self.norm(self.linear(x))))


class MLP(nn.Module):
    """Jaringan klasifikasi dengan jumlah hidden layer bebas.

    ``forward`` mengembalikan logits karena ``CrossEntropyLoss`` sudah
    menerapkan softmax. Gunakan ``predict_proba`` untuk probabilitas.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        num_classes: int,
        hidden_sizes: Sequence[int],
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        sizes = [int(np.prod(input_shape)), *hidden_sizes]
        self.flatten = nn.Flatten()
        self.blocks = nn.ModuleList(
            HiddenBlock(a, b, activation, dropout, batch_norm)
            for a, b in zip(sizes[:-1], sizes[1:])
        )
        self.output = nn.Linear(sizes[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Hitung logits berukuran ``(batch, num_classes)``."""
        x = self.flatten(x)
        for block in self.blocks:
            x = block(x)
        return self.output(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Probabilitas softmax dalam mode evaluasi."""
        was_training = self.training
        self.eval()
        probabilities = torch.softmax(self(x), dim=1)
        self.train(was_training)
        return probabilities
