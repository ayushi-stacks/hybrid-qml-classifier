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


def test_noise_zero_path_matches_manual_layer_loop_without_noise():
    # the per-layer loop used for noisy models must be the same circuit as the template when the channel is a no-op
    import pennylane as qml
    n, L = 4, 3
    w = torch.randn(L, n, 3, dtype=torch.float64)
    x = torch.rand(n, dtype=torch.float64)

    def make(manual, dev_name):
        dev = qml.device(dev_name, wires=n)

        @qml.qnode(dev, interface="torch")
        def c():
            qml.AngleEmbedding(x, wires=range(n), rotation="Y")
            if manual:
                for l in range(L):
                    qml.StronglyEntanglingLayers(w[l : l + 1], wires=range(n), ranges=[(l % (n - 1)) + 1])
                    for q in range(n):
                        qml.DepolarizingChannel(0.0, wires=q)
            else:
                qml.StronglyEntanglingLayers(w, wires=range(n))
            return [qml.expval(qml.PauliZ(q)) for q in range(n)]

        return torch.stack(c())

    assert torch.allclose(make(True, "default.mixed"), make(False, "default.qubit"), atol=1e-8)


def test_noisy_model_shapes_and_grads_and_noise_shrinks_expectations():
    clean, noisy = HybridNet(64, 3, 2, noise=0.0), HybridNet(64, 3, 2, noise=0.3)
    noisy.load_state_dict(clean.state_dict())
    x = torch.randn(6, 64)
    out = noisy(x)
    assert out.shape == (6, 2)
    out.sum().backward()
    assert torch.count_nonzero(noisy.quantum.weights.grad) > 0
    z_clean, z_noisy = clean.quantum(torch.tanh(clean.compress(x)) * 3.14159), noisy.quantum(torch.tanh(noisy.compress(x)) * 3.14159)
    assert z_noisy.abs().mean() < z_clean.abs().mean()
