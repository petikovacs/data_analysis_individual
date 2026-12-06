"""OLS with heteroskedasticity-robust standard errors and logistic regression, in NumPy."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

Z_95 = 1.959963984540054


def design_matrix(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    references: dict[str, str],
) -> pd.DataFrame:
    """Build a regression design matrix with an intercept and treatment-coded dummies.

    Each categorical variable gets one dummy per level except its reference level.
    Dummies without any observation in ``df`` are dropped.
    """
    parts = [pd.Series(1.0, index=df.index, name="const"), df[numeric].astype(float)]
    for column in categorical:
        values = df[column].astype(str)
        reference = references[column]
        levels = [level for level in sorted(values.unique()) if level != reference]
        dummies = pd.DataFrame(
            {f"{column}[{level}]": (values == level).astype(float) for level in levels},
            index=df.index,
        )
        parts.append(dummies)
    X = pd.concat(parts, axis=1)
    return X.loc[:, (X != 0).any()]


def _p_values(stat: np.ndarray) -> np.ndarray:
    return np.array([math.erfc(abs(z) / math.sqrt(2)) for z in stat])


@dataclass
class RegressionResult:
    """Coefficients, standard errors and fit statistics of a fitted model."""

    kind: str
    terms: list[str]
    params: np.ndarray
    se: np.ndarray
    n: int
    fit: dict

    @property
    def stat(self) -> np.ndarray:
        return self.params / self.se

    @property
    def p(self) -> np.ndarray:
        return _p_values(self.stat)

    def coef(self, term: str) -> float:
        """Coefficient of ``term``."""
        return float(self.params[self.terms.index(term)])

    def table(self) -> pd.DataFrame:
        """Coefficient table with 95% confidence intervals and the effect on the original scale.

        For OLS on log salary, ``effect`` is the percentage change exp(b) - 1;
        for logit it is the odds ratio exp(b).
        """
        low = self.params - Z_95 * self.se
        high = self.params + Z_95 * self.se
        out = pd.DataFrame({
            "term": self.terms,
            "coef": self.params,
            "se": self.se,
            "stat": self.stat,
            "p": self.p,
            "ci_low": low,
            "ci_high": high,
        })
        if self.kind == "ols":
            out["effect_pct"] = 100 * np.expm1(self.params)
            out["effect_ci_low"] = 100 * np.expm1(low)
            out["effect_ci_high"] = 100 * np.expm1(high)
        else:
            out["odds_ratio"] = np.exp(self.params)
            out["or_ci_low"] = np.exp(low)
            out["or_ci_high"] = np.exp(high)
        return out

    def row(self, term: str) -> dict:
        """Table row of ``term`` as a dict of floats."""
        row = self.table().set_index("term").loc[term]
        return {key: float(value) for key, value in row.items()}


def ols(y: pd.Series, X: pd.DataFrame) -> RegressionResult:
    """Ordinary least squares with HC1 heteroskedasticity-robust standard errors."""
    Xv = X.to_numpy(float)
    yv = y.to_numpy(float)
    n, k = Xv.shape
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    params = xtx_inv @ Xv.T @ yv
    resid = yv - Xv @ params
    meat = (Xv * resid[:, None] ** 2).T @ Xv
    cov = n / (n - k) * xtx_inv @ meat @ xtx_inv
    tss = float(((yv - yv.mean()) ** 2).sum())
    rss = float((resid ** 2).sum())
    r2 = 1 - rss / tss
    fit = {"r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k), "k": k}
    return RegressionResult("ols", list(X.columns), params, np.sqrt(np.diag(cov)), n, fit)


def _log_likelihood(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(y: pd.Series, X: pd.DataFrame, tol: float = 1e-10, max_iter: int = 100) -> RegressionResult:
    """Logistic regression fitted by iteratively reweighted least squares (Newton-Raphson)."""
    Xv = X.to_numpy(float)
    yv = y.to_numpy(float)
    params = np.zeros(Xv.shape[1])
    for iteration in range(1, max_iter + 1):
        p = 1 / (1 + np.exp(-(Xv @ params)))
        hessian = (Xv * (p * (1 - p))[:, None]).T @ Xv
        step = np.linalg.solve(hessian, Xv.T @ (yv - p))
        params += step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError(f"logit did not converge in {max_iter} iterations")

    p = 1 / (1 + np.exp(-(Xv @ params)))
    hessian = (Xv * (p * (1 - p))[:, None]).T @ Xv
    se = np.sqrt(np.diag(np.linalg.inv(hessian)))
    llf = _log_likelihood(yv, p)
    ll0 = _log_likelihood(yv, np.full_like(yv, yv.mean()))
    fit = {
        "llf": llf,
        "ll_null": ll0,
        "pseudo_r2": 1 - llf / ll0,
        "auc": auc(yv, p),
        "iterations": iteration,
        "k": Xv.shape[1],
    }
    return RegressionResult("logit", list(X.columns), params, se, len(yv), fit)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney rank statistic (ties averaged)."""
    y = np.asarray(y, float)
    ranks = pd.Series(score).rank(method="average").to_numpy()
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def experience_profile(result: RegressionResult, years: list[int]) -> dict:
    """Marginal return to one more year of experience and the peak of the profile.

    With ln(salary) = ... + b1*exp + b2*exp^2, the marginal effect at ``x`` years is
    b1 + 2*b2*x (log points), reported as a percentage; the peak is at -b1 / (2*b2).
    """
    b1 = result.coef("work_exp")
    b2 = result.coef("work_exp_sq")
    marginal = {str(x): 100 * math.expm1(b1 + 2 * b2 * x) for x in years}
    return {"marginal_pct_per_year": marginal, "peak_years": -b1 / (2 * b2)}
