import numpy as np
import pytest

from hqc.baseline import ClassicalNet, count_params, train_baseline
from hqc.data import load_binary_digits


def test_split_is_stratified_binary_and_scaled():
    s = load_binary_digits(seed=1)
    assert s.x_train.shape[1] == 64
    assert set(np.unique(s.y_train)) == {0, 1}
    assert abs(s.y_train.mean() - s.y_test.mean()) < 0.05
    assert abs(float(s.x_train.mean())) < 0.05


def test_no_test_leakage_in_scaling():
    s = load_binary_digits(seed=2)
    assert not np.allclose(s.x_test.mean(axis=0), 0, atol=1e-6)


def test_same_seed_same_split():
    a, b = load_binary_digits(seed=3), load_binary_digits(seed=3)
    assert np.array_equal(a.x_test, b.x_test)


def test_bad_classes_rejected():
    with pytest.raises(ValueError):
        load_binary_digits(classes=(3, 3))


def test_param_count_formula():
    assert count_params(ClassicalNet(64, 4)) == 64 * 4 + 4 + 4 * 2 + 2


def test_baseline_learns_and_is_reproducible():
    s = load_binary_digits(seed=0)
    r1 = train_baseline(s, seed=0)
    r2 = train_baseline(s, seed=0)
    assert r1["test_accuracy"] > 0.9
    assert r1["loss_history"][-1] < r1["loss_history"][0]
    assert r1["test_accuracy"] == r2["test_accuracy"]
