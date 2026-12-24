import numpy as np
import pandas as pd
import pytest

from foodprices.models import METHODS, fit, fit_all, row_weights


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"])
    return X, (X["a"] * 0.2).to_numpy(), np.arange(600) / 10


def test_same_price_predicts_no_change(data):
    assert (fit("same_price", *data).predict(data[0]) == 0).all()


def test_model_learns_something(data):
    X, y, _ = data
    error = np.abs(fit("lgbm", *data).predict(X) - y).mean()
    assert error < 0.5 * np.abs(y).mean()


def test_half_model_is_half_the_full_model(data):
    full, half = (fit(m, *data).predict(data[0]) for m in ("lgbm", "lgbm_half"))
    np.testing.assert_allclose(half, full / 2)
    assert np.abs(full).max() > 0


def test_same_seed_gives_same_forecast(data):
    a, b = (fit("lgbm", *data).predict(data[0]) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_fit_all_matches_fitting_one_at_a_time(data):
    together = fit_all(METHODS, *data)
    for m in METHODS:
        np.testing.assert_array_equal(together[m].predict(data[0]), fit(m, *data).predict(data[0]))


def test_unknown_method_raises_value_error(data):
    with pytest.raises(ValueError, match="magic"):
        fit("magic", *data)


def test_old_rows_count_less():
    assert row_weights([0, 48, 96]).tolist() == [1, 0.5, 0.25]
