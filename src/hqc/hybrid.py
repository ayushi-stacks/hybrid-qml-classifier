from __future__ import annotations

import numpy as np
import pennylane as qml
import torch
from torch import nn

from .baseline import count_params, matched_bottleneck, train_model
from .data import Split


class HybridNet(nn.Module):
    """64 -> n_qubits (tanh, scaled to angles) -> angle encoding -> StronglyEntanglingLayers -> <Z> per qubit -> 2 logits."""

    def __init__(self, in_features=64, n_qubits=4, n_layers=2):
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        shapes = {"weights": qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)}
        self.compress = nn.Linear(in_features, n_qubits)
        self.quantum = qml.qnn.TorchLayer(circuit, shapes)
        self.head = nn.Linear(n_qubits, 2)

    def forward(self, x):
        angles = torch.tanh(self.compress(x)) * np.pi
        return self.head(self.quantum(angles).float())

    def quantum_param_count(self) -> int:
        return self.quantum.weights.numel()


def train_hybrid(split: Split, n_qubits=4, n_layers=2, epochs=60, lr=0.05, seed=0) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HybridNet(split.x_train.shape[1], n_qubits, n_layers)
    out = train_model(model, split, epochs, lr, seed)
    out.update(n_qubits=n_qubits, n_layers=n_layers, matched_classical_bottleneck=matched_bottleneck(out["params"]))
    return out
