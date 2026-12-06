"""Tidy data behind every figure, shared by the static figures and the dashboard."""

import re

import numpy as np
import pandas as pd

from so_survey import cleaning, config, eda
from so_survey.models import RegressionResult

SHORT_NAMES = {
    "United States of America": "USA",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Senior executive (C-suite, VP, etc.)": "Senior executive",
    "Architect, software or solutions": "Software architect",
    "DevOps engineer or professional": "DevOps engineer",
    "Founder, technology or otherwise": "Founder",
    "Developer, embedded applications or devices": "Embedded developer",
    "Developer, desktop or enterprise applications": "Desktop/enterprise developer",
    "Developer, game or graphics": "Game/graphics developer",
    "Developer, QA or test": "QA/test developer",
}

VARIABLE_GROUPS = {
    "manager": "Manages people",
    "dev_type": "Role (vs back-end developer)",
    "remote": "Work arrangement (vs in-person)",
    "org_size": "Company size (vs 20-99 employees)",
    "education": "Education (vs bachelor's)",
}

_TERM = re.compile(r"^(?P<variable>\w+)\[(?P<level>.*)\]$")


def short_name(name: str) -> str:
    """Readable label for a country or role."""
    if name in SHORT_NAMES:
        return SHORT_NAMES[name]
    if name.startswith("Developer, "):
        return name.removeprefix("Developer, ").capitalize() + " developer"
    return name


def _split_term(term: str) -> tuple[str, str]:
    match = _TERM.match(term)
    return (match["variable"], match["level"]) if match else (term, term)


def country_medians(salary: pd.DataFrame, model: RegressionResult | None = None) -> pd.DataFrame:
    """Median salary per named country (``Other`` excluded), highest first.

    With ``model`` given, adds the salary difference versus the USA with all other
    factors held equal (``effect_vs_usa_pct``; 0 for the USA itself).
    """
    table = eda.salary_by(salary, "country")
    table = table[table["country"] != config.OTHER].copy()
    table["label"] = table["country"].map(short_name)
    columns = ["country", "label", "n", "median", "p25", "p75", "rank"]
    if model is not None:
        effects = model.table().set_index("term")["effect_pct"]
        table["effect_vs_usa_pct"] = [
            float(effects.get(f"country[{c}]", 0.0)) for c in table["country"]
        ]
        columns.append("effect_vs_usa_pct")
    return table[columns].reset_index(drop=True)


def experience_curve(model: RegressionResult, max_years: int = 35) -> pd.DataFrame:
    """Predicted salary relative to a developer with no experience, all else equal."""
    years = np.arange(0, max_years + 1)
    b1, b2 = model.coef("work_exp"), model.coef("work_exp_sq")
    return pd.DataFrame({"years": years, "salary_vs_start_pct": 100 * np.expm1(b1 * years + b2 * years**2)})


def salary_effects(model: RegressionResult) -> pd.DataFrame:
    """Percentage salary effects of every non-country regressor with 95% CI, grouped by variable."""
    table = model.table()
    rows = []
    for _, row in table.iterrows():
        variable, level = _split_term(row["term"])
        if variable not in VARIABLE_GROUPS:
            continue
        rows.append({
            "group": VARIABLE_GROUPS[variable],
            "label": "Manages people" if variable == "manager" else short_name(level),
            "effect_pct": row["effect_pct"],
            "ci_low": row["effect_ci_low"],
            "ci_high": row["effect_ci_high"],
            "p": row["p"],
        })
    out = pd.DataFrame(rows)
    order = {group: i for i, group in enumerate(VARIABLE_GROUPS.values())}
    out["_group"] = out["group"].map(order)
    out = out.sort_values(["_group", "effect_pct"], ascending=[True, False])
    return out.drop(columns="_group").reset_index(drop=True)


def remote_robustness(models: dict[str, RegressionResult]) -> pd.DataFrame:
    """Fully remote salary premium in the pooled, USA-only and Europe-only models."""
    samples = {
        "salary_full": "All 32 countries",
        "salary_europe": "Europe only",
        "salary_usa": "USA only",
    }
    rows = []
    for name, label in samples.items():
        row = models[name].row("remote[Remote]")
        rows.append({
            "sample": label,
            "n": models[name].n,
            "effect_pct": row["effect_pct"],
            "ci_low": row["effect_ci_low"],
            "ci_high": row["effect_ci_high"],
        })
    return pd.DataFrame(rows)


def explained_variance(models: dict[str, RegressionResult]) -> pd.DataFrame:
    """R² of the full model, country alone and everything except country."""
    return pd.DataFrame({
        "model": ["Country only", "Everything except country", "Full model"],
        "r2": [
            models["salary_country_only"].fit["r2"],
            models["salary_no_country"].fit["r2"],
            models["salary_full"].fit["r2"],
        ],
    })


def ai_frequency(ai: pd.DataFrame) -> pd.DataFrame:
    """Share of developers per AI-use frequency, in survey order."""
    table = eda.ai_frequency_distribution(ai)
    table["ai_frequency"] = pd.Categorical(table["ai_frequency"], cleaning.AI_FREQUENCY_LEVELS, ordered=True)
    return table.sort_values("ai_frequency").reset_index(drop=True)


def ai_by_experience(ai: pd.DataFrame) -> pd.DataFrame:
    """AI-use rate per experience band."""
    table = eda.ai_use_by(eda.with_experience_band(ai), "experience_band")
    table["experience_band"] = table["experience_band"].astype(str)
    return table


def ai_odds_by_role(model: RegressionResult) -> pd.DataFrame:
    """Odds ratios of AI use per role versus back-end developers, highest first."""
    table = model.table()
    table = table[table["term"].str.startswith("dev_type[")].copy()
    table["label"] = table["term"].map(lambda t: short_name(_split_term(t)[1]))
    table = table.drop(columns=["ci_low", "ci_high"]).rename(columns={"or_ci_low": "ci_low", "or_ci_high": "ci_high"})
    table = table.sort_values("odds_ratio", ascending=False)
    return table[["label", "odds_ratio", "ci_low", "ci_high", "p"]].reset_index(drop=True)


def build(cleaned, models: dict[str, RegressionResult], ai_model: RegressionResult) -> dict:
    """Prepare the data for every figure from the cleaned samples and fitted models."""
    full = models["salary_full"]
    b1, b2 = full.coef("work_exp"), full.coef("work_exp_sq")
    return {
        "country_medians": country_medians(cleaned.salary, full),
        "experience_curve": experience_curve(full),
        "peak_years": -b1 / (2 * b2),
        "salary_effects": salary_effects(full),
        "remote_robustness": remote_robustness(models),
        "explained_variance": explained_variance(models),
        "ai_frequency": ai_frequency(cleaned.ai),
        "ai_by_experience": ai_by_experience(cleaned.ai),
        "ai_odds_by_role": ai_odds_by_role(ai_model),
        "ai_model_n": ai_model.n,
        "ai_salary_premium": ai_salary_premium(models["salary_with_ai"]),
        "salary_sample_n": len(cleaned.salary),
        "median_salary": float(cleaned.salary["salary"].median()),
        "ai_sample_n": len(cleaned.ai),
        "ai_use_pct": float(100 * cleaned.ai["ai_use"].mean()),
    }


def ai_salary_premium(model: RegressionResult) -> dict:
    """Salary difference of AI users versus non-users, all else equal, with 95% CI."""
    row = model.row("ai_use")
    return {
        "effect_pct": row["effect_pct"],
        "ci_low": row["effect_ci_low"],
        "ci_high": row["effect_ci_high"],
        "n": model.n,
    }
