"""Model specifications for the research questions and the numbers that test each hypothesis."""

import math

import pandas as pd

from so_survey import config
from so_survey.models import RegressionResult, design_matrix, experience_profile, logit, ols

SALARY_NUMERIC = ["work_exp", "work_exp_sq", "manager"]
SALARY_CATEGORICAL = ["dev_type", "remote", "org_size", "education", "country"]
AI_NUMERIC = ["work_exp"]
AI_CATEGORICAL = ["dev_type", "remote", "org_size", "education", "country"]

USA = config.REFERENCE_LEVELS["country"]


def _without(items: list[str], *drop: str) -> list[str]:
    return [item for item in items if item not in drop]


def fit_salary(
    df: pd.DataFrame,
    numeric: list[str] = SALARY_NUMERIC,
    categorical: list[str] = SALARY_CATEGORICAL,
    references: dict[str, str] = config.REFERENCE_LEVELS,
) -> RegressionResult:
    """OLS of log salary on the given regressors."""
    df = df.assign(work_exp_sq=df["work_exp"] ** 2)
    return ols(df["log_salary"], design_matrix(df, numeric, categorical, references))


def fit_ai(df: pd.DataFrame) -> RegressionResult:
    """Logit of AI-tool use on experience, role, work arrangement, firm size, education and country."""
    X = design_matrix(df, AI_NUMERIC, AI_CATEGORICAL, config.REFERENCE_LEVELS)
    return logit(df["ai_use"], X)


def salary_models(salary_model: pd.DataFrame) -> dict[str, RegressionResult]:
    """Fit the main salary model, its variants for H2 and H4, the RQ3 model and robustness checks."""
    with_ai = salary_model.dropna(subset=["ai_use"])
    usa = salary_model[salary_model["country"] == USA]
    europe = salary_model[salary_model["country"].isin(config.EUROPEAN_COUNTRIES)]
    europe_refs = {**config.REFERENCE_LEVELS, "country": config.EUROPE_REFERENCE_COUNTRY}
    return {
        "salary_full": fit_salary(salary_model),
        "salary_no_roles": fit_salary(salary_model, categorical=_without(SALARY_CATEGORICAL, "dev_type")),
        "salary_country_only": fit_salary(salary_model, numeric=[], categorical=["country"]),
        "salary_no_country": fit_salary(salary_model, categorical=_without(SALARY_CATEGORICAL, "country")),
        "salary_with_ai": fit_salary(with_ai, numeric=SALARY_NUMERIC + ["ai_use"]),
        "salary_usa": fit_salary(usa, categorical=_without(SALARY_CATEGORICAL, "country")),
        "salary_europe": fit_salary(europe, references=europe_refs),
    }


def _effect(result: RegressionResult, term: str) -> dict:
    row = result.row(term)
    keys = ("effect_pct", "effect_ci_low", "effect_ci_high", "p") if result.kind == "ols" else (
        "odds_ratio", "or_ci_low", "or_ci_high", "p")
    return {key: row[key] for key in keys}


def _term(variable: str, level: str) -> str:
    return f"{variable}[{level}]"


def _level_effects(result: RegressionResult, variable: str) -> dict:
    prefix = _term(variable, "")[:-1]
    return {term[len(prefix):-1]: _effect(result, term) for term in result.terms if term.startswith(prefix)}


def _fit_summary(result: RegressionResult) -> dict:
    return {"n": result.n, **{key: float(value) for key, value in result.fit.items()}}


def summarize(models: dict[str, RegressionResult], ai_model: RegressionResult) -> dict:
    """Collect the headline numbers for hypotheses H1-H6 and RQ3."""
    full = models["salary_full"]
    step = config.AI_EXPERIENCE_STEP_YEARS
    exp_row = ai_model.row("work_exp")
    remote = _term("remote", "Remote")
    return {
        "fit": {name: _fit_summary(result) for name, result in models.items()},
        "H1_experience": experience_profile(full, config.EXPERIENCE_EVALUATION_YEARS),
        "H2_manager": {
            "with_roles": _effect(full, "manager"),
            "without_roles": _effect(models["salary_no_roles"], "manager"),
            "engineering_manager_role": _effect(full, "dev_type[Engineering manager]"),
            "senior_executive_role": _effect(full, "dev_type[Senior executive (C-suite, VP, etc.)]"),
        },
        "H3_remote": {
            **_level_effects(full, "remote"),
            "remote_usa_only": _effect(models["salary_usa"], remote),
            "remote_europe_only": _effect(models["salary_europe"], remote),
        },
        "H4_country": {
            "r2_full": full.fit["r2"],
            "r2_country_only": models["salary_country_only"].fit["r2"],
            "r2_without_country": models["salary_no_country"].fit["r2"],
            "hungary_vs_usa": _effect(full, "country[Hungary]"),
            "germany_vs_usa": _effect(full, "country[Germany]"),
            "india_vs_usa": _effect(full, "country[India]"),
        },
        "other_salary_effects": {
            "org_size_10000_plus": _effect(full, "org_size[10,000+]"),
            "masters_degree": _effect(full, "education[Master's]"),
        },
        "H5_ai_experience": {
            "odds_ratio_per_year": exp_row["odds_ratio"],
            f"odds_ratio_per_{step}_years": math.exp(step * exp_row["coef"]),
            "p": exp_row["p"],
        },
        "H6_ai_roles_and_controls": {
            variable: _level_effects(ai_model, variable)
            for variable in ("dev_type", "remote", "org_size", "education")
        },
        "ai_model_fit": _fit_summary(ai_model),
        "RQ3_ai_salary_premium": _effect(models["salary_with_ai"], "ai_use"),
    }
