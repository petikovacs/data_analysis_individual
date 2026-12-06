import math

import numpy as np
import pandas as pd
import pytest

from so_survey import models


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)
    n = 2_000
    X = pd.DataFrame({
        "const": 1.0,
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
    })
    noise = rng.normal(scale=1 + np.abs(X["x1"]), size=n)
    y = 1.0 + 0.5 * X["x1"] - 0.3 * X["x2"] + noise
    return X, pd.Series(y)


def test_ols_matches_lstsq(regression_data):
    X, y = regression_data
    result = models.ols(y, X)
    expected, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)
    np.testing.assert_allclose(result.params, expected, rtol=1e-10)


def test_ols_hc1_matches_sandwich_formula(regression_data):
    X, y = regression_data
    result = models.ols(y, X)
    Xv, yv = X.to_numpy(), y.to_numpy()
    n, k = Xv.shape
    resid = yv - Xv @ result.params
    bread = np.linalg.inv(Xv.T @ Xv)
    cov = bread @ (Xv.T @ np.diag(resid ** 2) @ Xv) @ bread * n / (n - k)
    np.testing.assert_allclose(result.se, np.sqrt(np.diag(cov)), rtol=1e-10)


def test_ols_r2(regression_data):
    X, y = regression_data
    result = models.ols(y, X)
    fitted = X.to_numpy() @ result.params
    expected = np.corrcoef(fitted, y)[0, 1] ** 2
    assert math.isclose(result.fit["r2"], expected, rel_tol=1e-10)


def test_logit_recovers_simulated_coefficients():
    rng = np.random.default_rng(7)
    n = 50_000
    X = pd.DataFrame({"const": 1.0, "x": rng.normal(size=n)})
    true = np.array([0.5, -1.0])
    p = 1 / (1 + np.exp(-(X.to_numpy() @ true)))
    y = pd.Series((rng.uniform(size=n) < p).astype(float))
    result = models.logit(y, X)
    np.testing.assert_allclose(result.params, true, atol=4 * result.se.max())
    assert 0 < result.fit["pseudo_r2"] < 1
    assert result.fit["auc"] > 0.6


def test_auc_known_values():
    assert models.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert models.auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert models.auc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_design_matrix_drops_reference_and_empty_levels():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["a", "b", "a"]})
    X = models.design_matrix(df, ["x"], ["c"], {"c": "a"})
    assert list(X.columns) == ["const", "x", "c[b]"]
    X = models.design_matrix(df.iloc[[0, 2]], ["x"], ["c"], {"c": "a"})
    assert list(X.columns) == ["const", "x"]


def test_experience_profile_peak():
    result = models.RegressionResult(
        "ols", ["work_exp", "work_exp_sq"], np.array([0.06, -0.001]), np.ones(2), 10, {}
    )
    profile = models.experience_profile(result, [0, 30])
    assert math.isclose(profile["peak_years"], 30)
    assert math.isclose(profile["marginal_pct_per_year"]["30"], 0, abs_tol=1e-12)
