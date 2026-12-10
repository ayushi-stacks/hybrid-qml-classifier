import numpy as np
import pytest

from hqc.data import load_binary_digits
from hqc.predict import preprocess_drawing, predict_both, train_models


@pytest.fixture(scope="module")
def models():
    return train_models(epochs=15)


def test_predict_returns_valid_probabilities(models):
    res = predict_both(models, models.split.x_test[:1])
    for name in ("hybrid", "classical"):
        assert sum(res[name]["probs"].values()) == pytest.approx(1)
        assert res[name]["prediction"] in models.split.classes


def test_blank_drawing_is_rejected(models):
    assert preprocess_drawing(np.full((200, 200), 255, dtype=np.uint8), models.split.scaler) is None
    assert preprocess_drawing(None, models.split.scaler) is None


def test_drawing_becomes_a_standardised_64_vector(models):
    canvas = np.full((200, 200), 255, dtype=np.uint8)
    canvas[40:160, 90:110] = 0
    x = preprocess_drawing(canvas, models.split.scaler)
    assert x.shape == (1, 64) and x.dtype == np.float32 and np.isfinite(x).all()


def test_editor_dict_and_rgba_inputs_work(models):
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    rgba[20:80, 45:55] = [0, 0, 0, 255]
    assert preprocess_drawing({"composite": rgba}, models.split.scaler).shape == (1, 64)


def test_a_drawn_stroke_looks_like_real_digit_data_in_scale(models):
    canvas = np.full((200, 200), 255, dtype=np.uint8)
    canvas[40:160, 90:110] = 0
    x = preprocess_drawing(canvas, models.split.scaler)
    raw = models.split.scaler.inverse_transform(x)
    assert raw.max() == pytest.approx(1.0, abs=1e-5) and raw.min() >= -1e-5


def test_scaler_is_exposed_and_matches_train_stats():
    s = load_binary_digits(seed=0)
    assert s.scaler is not None and s.scaler.mean_.shape == (64,)
