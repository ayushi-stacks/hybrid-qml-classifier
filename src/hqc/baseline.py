from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import Split


class ClassicalNet(nn.Module):
    """64 inputs -> `bottleneck` features -> 2 logits. The bottleneck matches the quantum model's qubit count later."""

    def __init__(self, in_features=64, bottleneck=4):
        super().__init__()
        self.compress = nn.Sequential(nn.Linear(in_features, bottleneck), nn.Tanh())
        self.head = nn.Linear(bottleneck, 2)

    def forward(self, x):
        return self.head(self.compress(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model: nn.Module, split: Split, epochs=60, lr=0.05, seed=0) -> dict:
    """Shared by the classical and hybrid models so both get the same optimiser, epochs and data."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    x_tr, y_tr = torch.from_numpy(split.x_train), torch.from_numpy(split.y_train)
    x_te, y_te = torch.from_numpy(split.x_test), torch.from_numpy(split.y_test)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x_tr), y_tr)
        loss.backward()
        opt.step()
        history.append(loss.item())
    with torch.no_grad():
        train_acc = (model(x_tr).argmax(1) == y_tr).float().mean().item()
        test_acc = (model(x_te).argmax(1) == y_te).float().mean().item()
    return {
        "params": count_params(model),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "loss_history": history,
        "seed": seed,
    }


def train_baseline(split: Split, bottleneck=4, epochs=60, lr=0.05, seed=0) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ClassicalNet(split.x_train.shape[1], bottleneck)
    return train_model(model, split, epochs, lr, seed)


def matched_bottleneck(target_params: int, in_features=64) -> int:
    """Classical bottleneck whose parameter count is closest to `target_params`."""
    return min(range(1, 65), key=lambda b: abs(count_params(ClassicalNet(in_features, b)) - target_params))
