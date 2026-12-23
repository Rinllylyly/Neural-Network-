"""Pemilihan perangkat komputasi (CUDA, Apple MPS, atau CPU)."""

from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Pilih perangkat.

    Args:
        preference: ``auto``, ``cpu``, ``cuda``, ``cuda:N``, atau ``mps``.

    Raises:
        ValueError: bila perangkat yang diminta tidak tersedia.
    """
    mps = getattr(torch.backends, "mps", None)
    has_mps = mps is not None and mps.is_available()
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if has_mps else "cpu")
    if preference.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA tidak tersedia di mesin ini")
    if preference == "mps" and not has_mps:
        raise ValueError("Apple MPS tidak tersedia di mesin ini")
    return torch.device(preference)
