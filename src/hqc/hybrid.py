from __future__ import annotations

import numpy as np
import pennylane as qml
import torch
from torch import nn

from .baseline import count_params, matched_bottleneck, train_model
from .data import Split


class HybridNet(nn.Module):
    """64 -> compress -> encoding -> StronglyEntanglingLayers -> <Z> per qubit -> 2 logits.

    angle: compress to n_qubits values (tanh, scaled to angles), one rotation per qubit.
    amplitude: compress to 2**n_qubits values, normalised into the state's amplitudes.
    """

    def __init__(self, in_features=64, n_qubits=4, n_layers=2, encoding="angle", noise=0.0):
        super().__init__()
        if encoding not in ("angle", "amplitude"):
            raise ValueError("encoding must be 'angle' or 'amplitude'")
        self.n_qubits, self.n_layers, self.encoding, self.noise = n_qubits, n_layers, encoding, noise
        dev = qml.device("default.mixed" if noise > 0 else "default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            if encoding == "angle":
                qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            else:
                qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            if noise > 0:
                # depolarizing channel on every qubit after each layer; ranges reproduce the template's per-layer CNOT pattern
                for l in range(n_layers):
                    r = (l % (n_qubits - 1)) + 1 if n_qubits > 1 else 1
                    qml.StronglyEntanglingLayers(weights[l : l + 1], wires=range(n_qubits), ranges=[r])
                    for w in range(n_qubits):
                        qml.DepolarizingChannel(noise, wires=w)
            else:
                qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        shapes = {"weights": qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)}
        self.compress = nn.Linear(in_features, n_qubits if encoding == "angle" else 2**n_qubits)
        self.quantum = qml.qnn.TorchLayer(circuit, shapes)
        self.head = nn.Linear(n_qubits, 2)

    def forward(self, x):
        z = self.compress(x)
        z = torch.tanh(z) * np.pi if self.encoding == "angle" else z + 1e-6
        return self.head(self.quantum(z).float())

    def quantum_param_count(self) -> int:
        return self.quantum.weights.numel()


def train_hybrid(split: Split, n_qubits=4, n_layers=2, epochs=60, lr=0.05, seed=0, encoding="angle", noise=0.0) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HybridNet(split.x_train.shape[1], n_qubits, n_layers, encoding, noise)
    out = train_model(model, split, epochs, lr, seed)
    out.update(n_qubits=n_qubits, n_layers=n_layers, encoding=encoding, noise=noise, matched_classical_bottleneck=matched_bottleneck(out["params"]))
    return out
