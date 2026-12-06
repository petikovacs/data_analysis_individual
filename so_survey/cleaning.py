"""Recoding, filtering and missing-value handling for the survey data.

Every filter is recorded in a :class:`CleaningLog`, so the path from the raw
file to each analysis sample can be reproduced and reported row by row.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from so_survey import config

REMOTE_LEVELS = [
    "In-person", "Hybrid, mostly in-person", "Hybrid, mostly flexible", "Your choice", "Remote",
]
ORG_SIZE_LEVELS = [
    "<20", "20-99", "100-499", "500-999", "1,000-4,999", "5,000-9,999", "10,000+",
]
EDUCATION_LEVELS = ["Below bachelor's", "Bachelor's", "Master's", "Doctoral/professional"]
AI_FREQUENCY_LEVELS = ["Daily", "Weekly", "Monthly or less", "Plans to", "Does not plan to"]

_REMOTE_MAP = {
    "In-person": "In-person",
    "Hybrid (some remote, leans heavy to in-person)": "Hybrid, mostly in-person",
    "Hybrid (some in-person, leans heavy to flexibility)": "Hybrid, mostly flexible",
    "Your choice (very flexible, you can come in when you want or just as needed)": "Your choice",
    "Remote": "Remote",
}
_ORG_SIZE_MAP = {
    "Less than 20 employees": "<20",
    "20 to 99 employees": "20-99",
    "100 to 499 employees": "100-499",
    "500 to 999 employees": "500-999",
    "1,000 to 4,999 employees": "1,000-4,999",
    "5,000 to 9,999 employees": "5,000-9,999",
    "10,000 or more employees": "10,000+",
}
_AI_ANSWERS = [
    "Yes, I use AI tools daily",
    "Yes, I use AI tools weekly",
    "Yes, I use AI tools monthly or infrequently",
    "No, but I plan to soon",
    "No, and I don't plan to",
]
_AI_FREQUENCY_MAP = dict(zip(_AI_ANSWERS, AI_FREQUENCY_LEVELS))
_AI_USERS = set(AI_FREQUENCY_LEVELS[:3])

DERIVED_COLUMNS = [
    "salary", "log_salary", "work_exp", "dev_type", "manager", "remote",
    "org_size", "education", "country", "ai_use", "ai_frequency",
    "main_branch", "employment",
]


@dataclass
class CleaningLog:
    """Ordered record of how many rows remain after each cleaning step."""

    entries: list[dict] = field(default_factory=list)

    def record(self, sample: str, step: str, df: pd.DataFrame, note: str = "") -> pd.DataFrame:
        """Log the row count of ``df`` and return ``df`` unchanged."""
        self.entries.append({"sample": sample, "step": step, "rows": len(df), "note": note})
        return df

    def to_frame(self) -> pd.DataFrame:
        """Return the log as a DataFrame."""
        return pd.DataFrame(self.entries, columns=["sample", "step", "rows", "note"])


@dataclass
class CleanedData:
    """All analysis samples produced by :func:`clean`."""

    salary: pd.DataFrame
    salary_model: pd.DataFrame
    ai: pd.DataFrame
    ai_model: pd.DataFrame
    log: CleaningLog
    missing: pd.DataFrame


def _categorical(values: pd.Series, levels: list[str]) -> pd.Series:
    return pd.Categorical(values, categories=levels, ordered=True)


def recode_remote(raw: pd.Series) -> pd.Series:
    """Shorten the five ``RemoteWork`` answers, ordered from in-person to remote."""
    return pd.Series(_categorical(raw.map(_REMOTE_MAP), REMOTE_LEVELS), index=raw.index)


def recode_org_size(raw: pd.Series) -> pd.Series:
    """Shorten ``OrgSize`` labels; "Just me" and "I don't know" become missing."""
    return pd.Series(_categorical(raw.map(_ORG_SIZE_MAP), ORG_SIZE_LEVELS), index=raw.index)


def recode_education(raw: pd.Series) -> pd.Series:
    """Group ``EdLevel`` into four levels; "Other (please specify)" becomes missing."""
    text = raw.astype("string")
    out = pd.Series("Below bachelor's", index=raw.index, dtype="string")
    out[text.str.startswith("Bachelor", na=False)] = "Bachelor's"
    out[text.str.startswith("Master", na=False)] = "Master's"
    out[text.str.startswith("Professional", na=False)] = "Doctoral/professional"
    out[text.isna() | text.str.startswith("Other", na=False)] = pd.NA
    return pd.Series(_categorical(out, EDUCATION_LEVELS), index=raw.index)


def recode_work_exp(raw: pd.Series, max_years: int = config.MAX_WORK_EXP_YEARS) -> pd.Series:
    """Years of professional experience; implausible values above ``max_years`` become missing."""
    years = pd.to_numeric(raw, errors="coerce")
    return years.where(years <= max_years)


def recode_manager(raw: pd.Series) -> pd.Series:
    """1 for people managers, 0 for individual contributors, missing otherwise."""
    return raw.map({"People manager": 1.0, "Individual contributor": 0.0})


def recode_ai(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return AI-use frequency and a 0/1 AI-use indicator from ``AISelect``.

    Daily, weekly and monthly users count as users; respondents who do not use
    AI tools count as non-users whether or not they plan to start.
    """
    frequency = raw.map(_AI_FREQUENCY_MAP)
    use = frequency.map(lambda v: float(v in _AI_USERS), na_action="ignore")
    return pd.Series(_categorical(frequency, AI_FREQUENCY_LEVELS), index=raw.index), use


def recode_dev_type(raw: pd.Series) -> pd.Series:
    """Merge the free-text "Other (please specify):" answer into ``OTHER``."""
    return raw.where(~raw.astype("string").str.startswith("Other", na=False), config.OTHER)


def recode(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the analysis variables from the raw survey columns."""
    ai_frequency, ai_use = recode_ai(df["AISelect"])
    salary = df["ConvertedCompYearly"]
    out = pd.DataFrame(
        {
            "salary": salary,
            "log_salary": np.log(salary.where(salary > 0)),
            "work_exp": recode_work_exp(df["WorkExp"]),
            "dev_type": recode_dev_type(df["DevType"]),
            "manager": recode_manager(df["ICorPM"]),
            "remote": recode_remote(df["RemoteWork"]),
            "org_size": recode_org_size(df["OrgSize"]),
            "education": recode_education(df["EdLevel"]),
            "country": df["Country"],
            "ai_use": ai_use,
            "ai_frequency": ai_frequency,
            "main_branch": df["MainBranch"],
            "employment": df["Employment"],
        },
        index=df.index,
    )
    return out[DERIVED_COLUMNS]


def frequent_levels(values: pd.Series, min_count: int) -> list[str]:
    """Categories with at least ``min_count`` observations."""
    counts = values.value_counts()
    return sorted(counts.index[counts >= min_count])


def lump_to(values: pd.Series, keep: list[str], other: str = config.OTHER) -> pd.Series:
    """Replace every category not in ``keep`` by ``other``; missing values stay missing."""
    return values.where(values.isin(keep) | values.isna(), other)


def lump_rare(values: pd.Series, min_count: int, other: str = config.OTHER) -> pd.Series:
    """Replace categories with fewer than ``min_count`` observations by ``other``."""
    return lump_to(values, frequent_levels(values, min_count), other)


def category_levels(salary: pd.DataFrame) -> dict[str, list[str]]:
    """Countries and roles frequent enough in the salary sample to keep as separate levels.

    The same lists are applied to both samples, so the salary and AI models share
    the same country and role categories.
    """
    return {
        "country": frequent_levels(salary["country"], config.MIN_COUNTRY_RESPONSES),
        "dev_type": frequent_levels(salary["dev_type"], config.MIN_DEV_TYPE_RESPONSES),
    }


def _apply_levels(df: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    return df.assign(**{column: lump_to(df[column], keep) for column, keep in levels.items()})


def _complete_cases(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df.dropna(subset=columns)


def salary_sample(
    data: pd.DataFrame, log: CleaningLog
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Build the salary sample, its complete-case model sample (RQ1, RQ3) and the kept categories."""
    name = "salary"
    df = data[data["main_branch"] == config.PROFESSIONAL_DEVELOPER]
    log.record(name, "Professional developers", df, "MainBranch")

    df = df[(df["employment"] == config.EMPLOYED) & df["salary"].notna()]
    log.record(name, "Employed with reported salary", df, "Employment, ConvertedCompYearly")

    df = df[df["salary"] >= config.MIN_SALARY_USD]
    log.record(name, f"Salary >= ${config.MIN_SALARY_USD:,}", df, "implausibly low salaries")

    lo, hi = df["salary"].quantile(list(config.SALARY_TRIM_QUANTILES))
    df = df[df["salary"].between(lo, hi)]
    log.record(name, "Trim 1st-99th percentile", df, f"${lo:,.0f} - ${hi:,.0f}")

    levels = category_levels(df)
    df = _apply_levels(df, levels)
    model = _complete_cases(df, config.SALARY_MODEL_COLUMNS)
    log.record(name, "Complete cases for salary model", model, ", ".join(config.SALARY_MODEL_COLUMNS))
    return df, model, levels


def ai_sample(
    data: pd.DataFrame, log: CleaningLog, levels: dict[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the AI-use sample and its complete-case model sample (RQ2).

    Countries and roles are merged using the salary-sample ``levels``.
    """
    name = "ai"
    df = data[data["main_branch"] == config.PROFESSIONAL_DEVELOPER]
    log.record(name, "Professional developers", df, "MainBranch")

    df = df[df["ai_use"].notna() & df["work_exp"].notna()]
    log.record(name, "Answered AI question with work experience", df, "AISelect, WorkExp")

    df = _apply_levels(df, levels)
    model = _complete_cases(df, config.AI_MODEL_COLUMNS)
    log.record(name, "Complete cases for AI model", model, ", ".join(config.AI_MODEL_COLUMNS))
    return df, model


_MISSING_RULES = {
    "log_salary": "Rows without salary dropped; salary < $1,000 and outside 1st-99th percentile dropped",
    "work_exp": "Values above 50 years set to missing; complete-case analysis",
    "dev_type": "'Other (please specify)' and roles with < 150 responses in the salary sample merged into 'Other'",
    "manager": "Neither individual contributor nor people manager = missing",
    "remote": "Complete-case analysis",
    "org_size": "'Just me' and 'I don't know' set to missing",
    "education": "'Other (please specify)' set to missing",
    "country": "Countries with < 100 responses in the salary sample merged into 'Other'",
    "ai_use": "Non-respondents dropped from the AI sample",
}


def missing_values_report(salary: pd.DataFrame, ai: pd.DataFrame) -> pd.DataFrame:
    """Missing counts per model variable in each sample, with the handling rule."""
    rows = []
    for column, rule in _MISSING_RULES.items():
        row = {"variable": column}
        for name, df, used in (
            ("salary", salary, config.SALARY_MODEL_COLUMNS),
            ("ai", ai, config.AI_MODEL_COLUMNS),
        ):
            if column in used:
                missing = int(df[column].isna().sum())
                row[f"{name}_missing"] = missing
                row[f"{name}_missing_pct"] = round(100 * missing / len(df), 2)
        row["handling"] = rule
        rows.append(row)
    columns = ["variable", "salary_missing", "salary_missing_pct", "ai_missing", "ai_missing_pct", "handling"]
    report = pd.DataFrame(rows).reindex(columns=columns)
    return report.astype({"salary_missing": "Int64", "ai_missing": "Int64"})


def clean(raw: pd.DataFrame) -> CleanedData:
    """Run the full cleaning pipeline on the raw survey responses."""
    log = CleaningLog()
    log.record("raw", "Raw survey responses", raw, "results.csv")
    data = recode(raw)
    salary, salary_model, levels = salary_sample(data, log)
    ai, ai_model = ai_sample(data, log, levels)
    return CleanedData(
        salary=salary,
        salary_model=salary_model,
        ai=ai,
        ai_model=ai_model,
        log=log,
        missing=missing_values_report(salary, ai),
    )
