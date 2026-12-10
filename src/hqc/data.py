from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    classes: tuple[int, int]
    scaler: StandardScaler | None = None


def load_binary_digits(classes=(3, 6), test_size=0.25, seed=0) -> Split:
    """8x8 handwritten digits (bundled with scikit-learn, no download), two classes, flattened to 64 features."""
    if len(set(classes)) != 2:
        raise ValueError("need two distinct classes")
    digits = load_digits()
    mask = np.isin(digits.target, classes)
    x = digits.data[mask] / 16.0
    y = (digits.target[mask] == classes[1]).astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=test_size, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(x_tr)
    return Split(
        scaler.transform(x_tr).astype(np.float32),
        y_tr,
        scaler.transform(x_te).astype(np.float32),
        y_te,
        tuple(classes),
        scaler,
    )
