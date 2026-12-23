"""Early stopping berdasarkan validation loss."""

from __future__ import annotations


class EarlyStopping:
    """Hentikan training bila metrik tidak membaik selama ``patience`` epoch.

    ``patience=0`` menonaktifkan penghentian.
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0

    def step(self, value: float) -> bool:
        """Catat nilai baru; kembalikan ``True`` bila membaik."""
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            return True
        self.counter += 1
        return False

    @property
    def should_stop(self) -> bool:
        """Apakah training harus dihentikan."""
        return self.patience > 0 and self.counter >= self.patience

    def state_dict(self) -> dict[str, float | int]:
        """State untuk checkpoint."""
        return {"best": self.best, "counter": self.counter}

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        """Pulihkan state dari checkpoint."""
        self.best = float(state["best"])
        self.counter = int(state["counter"])
