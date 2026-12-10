import torch

from hqc.baseline import ClassicalNet, count_params, matched_bottleneck
from hqc.data import load_binary_digits
from hqc.hybrid import HybridNet, train_hybrid


def test_output_shape():
    assert HybridNet(64, 4, 2)(torch.randn(5, 64)).shape == (5, 2)


def test_param_count_formula():
    m = HybridNet(64, 4, 2)
    assert m.quantum_param_count() == 2 * 4 * 3
    assert count_params(m) == (64 * 4 + 4) + 2 * 4 * 3 + (4 * 2 + 2)


def test_gradients_reach_quantum_weights():
    m = HybridNet(64, 3, 1)
    m(torch.randn(4, 64)).sum().backward()
    g = m.quantum.weights.grad
    assert g is not None and torch.count_nonzero(g) > 0


def test_same_seed_same_result():
    s = load_binary_digits(seed=0)
    a = train_hybrid(s, n_qubits=2, n_layers=1, epochs=5, seed=1)
    b = train_hybrid(s, n_qubits=2, n_layers=1, epochs=5, seed=1)
    assert a["loss_history"] == b["loss_history"]


def test_loss_decreases():
    s = load_binary_digits(seed=0)
    r = train_hybrid(s, n_qubits=2, n_layers=1, epochs=15, seed=0)
    assert r["loss_history"][-1] < r["loss_history"][0]


def test_matched_bottleneck_is_closest():
    target = count_params(HybridNet(64, 4, 2))
    b = matched_bottleneck(target)
    gap = abs(count_params(ClassicalNet(64, b)) - target)
    assert all(abs(count_params(ClassicalNet(64, k)) - target) >= gap for k in range(1, 65))


def test_amplitude_encoding_shape_params_and_grads():
    m = HybridNet(64, 3, 1, encoding="amplitude")
    out = m(torch.randn(4, 64))
    assert out.shape == (4, 2)
    assert count_params(m) == (64 * 8 + 8) + 1 * 3 * 3 + (3 * 2 + 2)
    out.sum().backward()
    assert torch.count_nonzero(m.quantum.weights.grad) > 0


def test_bad_encoding_rejected():
    import pytest
    with pytest.raises(ValueError):
        HybridNet(64, 2, 1, encoding="nope")
