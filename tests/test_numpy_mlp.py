"""Verifikasi backpropagation manual dengan gradient check numerik."""

import numpy as np
import pytest

from examples.numpy_backprop import main as digits_demo
from nnproject.models.numpy_mlp import NumpyMLP


@pytest.mark.parametrize("activation", ["relu", "gelu", "sigmoid", "softmax"])
@pytest.mark.parametrize("batch_norm,dropout", [(False, 0.0), (True, 0.0), (True, 0.3)])
def test_gradients_match_finite_differences(activation, batch_norm, dropout):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(6, 4)), rng.integers(0, 3, size=6)
    model = NumpyMLP([4, 5, 4, 3], activation, dropout, batch_norm, seed=0)

    def loss_and_grads():
        model.rng = np.random.default_rng(7)  # mask dropout yang sama
        return model.loss_and_grads(x, y)

    _, grads = loss_and_grads()
    assert set(grads) == set(model.params)
    step = 1e-6
    for name, param in model.params.items():
        numeric = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + step
            plus = loss_and_grads()[0]
            param[index] = original - step
            minus = loss_and_grads()[0]
            param[index] = original
            numeric[index] = (plus - minus) / (2 * step)
        np.testing.assert_allclose(grads[name], numeric, atol=1e-5, err_msg=name)


def test_inference_is_deterministic_and_normalised():
    model = NumpyMLP([4, 8, 3], dropout=0.5, batch_norm=True)
    x = np.random.default_rng(0).normal(size=(5, 4))
    first, _ = model.forward(x)
    second, _ = model.forward(x)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first.sum(axis=1), 1.0)


def test_learns_digits():
    assert digits_demo() > 0.9
