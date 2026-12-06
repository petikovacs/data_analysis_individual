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


ALPHA = 0.05


def _significant(result: RegressionResult, term: str) -> bool:
    return result.row(term)["p"] < ALPHA


def format_p(p: float) -> str:
    """Readable p-value: ``p < 0.001`` or ``p = 0.74``."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def _verdict(ok: bool) -> str:
    return "Supported" if ok else "Not supported"


def _manager_verdict(with_roles: dict, without_roles: dict) -> str:
    if with_roles["effect_pct"] > 0 and with_roles["p"] < ALPHA:
        return "Supported"
    if without_roles["effect_pct"] > 0 and without_roles["p"] < ALPHA:
        return "Partly supported"
    return "Not supported"


def _association(effect: dict) -> str:
    if effect["effect_ci_low"] > 0:
        return "Positive association"
    if effect["effect_ci_high"] < 0:
        return "Negative association"
    return "No clear association"


def hypotheses(models: dict[str, RegressionResult], ai_model: RegressionResult) -> pd.DataFrame:
    """Verdict on each hypothesis, derived from the estimates at the 5% level."""
    full = models["salary_full"]
    b1, b2 = full.coef("work_exp"), full.coef("work_exp_sq")
    h1 = b1 > 0 and b2 < 0 and _significant(full, "work_exp") and _significant(full, "work_exp_sq")

    with_roles = full.row("manager")
    without_roles = models["salary_no_roles"].row("manager")

    remote_terms = [t for t in full.terms if t.startswith("remote[")]
    h3 = all(full.row(t)["effect_pct"] > 0 and full.row(t)["p"] < ALPHA for t in remote_terms)

    r2_country = models["salary_country_only"].fit["r2"]
    r2_rest = models["salary_no_country"].fit["r2"]

    exp = ai_model.row("work_exp")
    h5 = exp["odds_ratio"] < 1 and exp["p"] < ALPHA

    role_terms = [t for t in ai_model.terms if t.startswith("dev_type[")]
    significant_roles = sum(_significant(ai_model, t) for t in role_terms)

    ai = models["salary_with_ai"].row("ai_use")

    rows = [
        ("H1", "Experience raises salary with diminishing returns",
         f"+{100 * math.expm1(b1):.1f}% in year one, peak after {-b1 / (2 * b2):.0f} years", _verdict(h1)),
        ("H2", "Managers earn more",
         f"{with_roles['effect_pct']:+.1f}% ({format_p(with_roles['p'])}) next to roles; "
         f"{without_roles['effect_pct']:+.1f}% ({format_p(without_roles['p'])}) without roles",
         _manager_verdict(with_roles, without_roles)),
        ("H3", "Remote and hybrid workers earn more",
         f"Fully remote {full.row('remote[Remote]')['effect_pct']:+.1f}%; all {len(remote_terms)} levels positive",
         _verdict(h3)),
        ("H4", "Country explains the most",
         f"R² country only {r2_country:.3f} vs all other factors {r2_rest:.3f}", _verdict(r2_country > r2_rest)),
        ("H5", "Less experienced developers use AI more",
         f"Odds × {math.exp(config.AI_EXPERIENCE_STEP_YEARS * exp['coef']):.2f} per "
         f"{config.AI_EXPERIENCE_STEP_YEARS} years ({format_p(exp['p'])})", _verdict(h5)),
        ("H6", "AI use differs by role",
         f"{significant_roles} of {len(role_terms)} roles differ from back-end developers", _verdict(significant_roles > 0)),
        ("RQ3", "AI users earn more, all else equal",
         f"{ai['effect_pct']:+.1f}% (95% CI {ai['effect_ci_low']:+.1f}% to {ai['effect_ci_high']:+.1f}%)",
         _association(ai)),
    ]
    return pd.DataFrame(rows, columns=["id", "hypothesis", "evidence", "verdict"])
