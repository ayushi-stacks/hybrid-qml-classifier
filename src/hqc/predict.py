"""Pure helpers behind the demo: train both models once, turn a drawing into model input, predict with both."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .baseline import ClassicalNet, matched_bottleneck, train_model
from .data import Split, load_binary_digits
from .hybrid import HybridNet

N_QUBITS, N_LAYERS, SEED = 4, 3, 0


@dataclass
class Models:
    split: Split
    hybrid: HybridNet
    classical: ClassicalNet
    hybrid_test_acc: float
    classical_test_acc: float

    def label(self, idx: int) -> int:
        return self.split.classes[idx]


def train_models(epochs=60, seed=SEED) -> Models:
    split = load_binary_digits(seed=seed)
    torch.manual_seed(seed)
    hybrid = HybridNet(64, N_QUBITS, N_LAYERS, "angle")
    h = train_model(hybrid, split, epochs=epochs, seed=seed)
    torch.manual_seed(seed)
    classical = ClassicalNet(64, matched_bottleneck(h["params"]))
    c = train_model(classical, split, epochs=epochs, seed=seed)
    return Models(split, hybrid.eval(), classical.eval(), h["test_accuracy"], c["test_accuracy"])


def preprocess_drawing(img, scaler) -> np.ndarray | None:
    """Canvas drawing (dark ink on light, or an editor dict) -> standardised 64-vector, or None if blank."""
    if isinstance(img, dict):
        img = img.get("composite")
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            alpha = arr[..., 3:4] / 255.0
            arr = arr[..., :3] * alpha + 255 * (1 - alpha)
        arr = arr[..., :3].mean(axis=2)
    ink = 255.0 - arr.astype(float)
    if ink.max() < 20:
        return None
    ys, xs = np.where(ink > 0.2 * ink.max())
    ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    side = max(ink.shape)
    pad_y, pad_x = (side - ink.shape[0]) // 2, (side - ink.shape[1]) // 2
    square = np.zeros((side, side))
    square[pad_y : pad_y + ink.shape[0], pad_x : pad_x + ink.shape[1]] = ink
    margin = max(1, side // 6)
    square = np.pad(square, margin)
    small = np.asarray(Image.fromarray(square.astype(np.float32)).resize((8, 8), Image.BOX), dtype=float)
    x = (small / small.max()).reshape(1, 64)
    return scaler.transform(x).astype(np.float32)


def predict_both(models: Models, x: np.ndarray) -> dict:
    """x: (1, 64) standardised. Returns, per model, the predicted digit and the probability of each class."""
    out = {}
    with torch.no_grad():
        for name, net in (("hybrid", models.hybrid), ("classical", models.classical)):
            p = torch.softmax(net(torch.from_numpy(x)), dim=1)[0].tolist()
            out[name] = {"prediction": models.label(int(np.argmax(p))), "probs": {str(models.label(i)): p[i] for i in range(2)}}
    return out
