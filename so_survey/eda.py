"""Descriptive statistics for the salary and AI-use samples."""

import pandas as pd

from so_survey import config

EXPERIENCE_BINS = [0, 2, 5, 10, 15, 20, 30, config.MAX_WORK_EXP_YEARS]
EXPERIENCE_LABELS = ["0-2", "3-5", "6-10", "11-15", "16-20", "21-30", "31-50"]

SALARY_GROUPS = ["country", "dev_type", "remote", "org_size", "education", "manager", "experience_band"]
AI_GROUPS = ["dev_type", "remote", "org_size", "education", "country", "experience_band"]


def experience_band(work_exp: pd.Series) -> pd.Series:
    """Bin years of experience into the bands in ``EXPERIENCE_LABELS``."""
    return pd.cut(work_exp, bins=EXPERIENCE_BINS, labels=EXPERIENCE_LABELS, include_lowest=True)


def with_experience_band(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with an ``experience_band`` column."""
    return df.assign(experience_band=experience_band(df["work_exp"]))


def numeric_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Count, mean, standard deviation and quantiles for numeric columns."""
    stats = df[columns].describe(percentiles=[0.25, 0.5, 0.75]).T
    stats = stats.rename(columns={"50%": "median", "25%": "p25", "75%": "p75", "std": "sd"})
    return stats.rename_axis("variable").reset_index()


def _is_ordinal(values: pd.Series) -> bool:
    return isinstance(values.dtype, pd.CategoricalDtype) and values.dtype.ordered


def salary_by(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Salary distribution per category of ``group``.

    Ordinal groups keep their natural order, others are sorted by median salary.
    ``rank`` orders the categories by median; the ``Other`` group is not ranked.
    """
    table = (
        df.groupby(group, observed=True)["salary"]
        .agg(n="size", median="median", mean="mean",
             p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
    )
    table.insert(1, "share_pct", 100 * table["n"] / table["n"].sum())
    named = table.loc[table.index.astype(str) != config.OTHER, "median"]
    table["rank"] = named.rank(ascending=False, method="min").astype("Int64")
    if not _is_ordinal(df[group]):
        table = table.sort_values("median", ascending=False)
    return table.rename_axis(group).reset_index()


def ai_use_by(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Share of AI users per category of ``group``.

    Ordinal groups keep their natural order, others are sorted by usage rate.
    """
    table = (
        df.groupby(group, observed=True)["ai_use"]
        .agg(n="size", ai_use_pct="mean")
        .assign(ai_use_pct=lambda t: 100 * t["ai_use_pct"])
    )
    if not _is_ordinal(df[group]):
        table = table.sort_values("ai_use_pct", ascending=False)
    return table.rename_axis(group).reset_index()


def ai_frequency_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and percentages of each AI-use frequency answer."""
    counts = df["ai_frequency"].value_counts(sort=False)
    return pd.DataFrame({
        "ai_frequency": counts.index.astype(str),
        "n": counts.to_numpy(),
        "pct": 100 * counts.to_numpy() / counts.sum(),
    })


def salary_by_ai_frequency(salary: pd.DataFrame) -> pd.DataFrame:
    """Salary distribution by AI-use frequency within the salary sample."""
    return salary_by(salary.dropna(subset=["ai_frequency"]), "ai_frequency").drop(columns="rank")


def describe(salary: pd.DataFrame, ai: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    """Compute all descriptive tables and the headline numbers.

    Returns a mapping of table name to DataFrame and a JSON-serialisable summary.
    """
    salary = with_experience_band(salary)
    ai = with_experience_band(ai)

    tables = {"salary_numeric_summary": numeric_summary(salary, ["salary", "work_exp"])}
    for group in SALARY_GROUPS:
        tables[f"salary_by_{group}"] = salary_by(salary, group)
    tables["ai_frequency"] = ai_frequency_distribution(ai)
    for group in AI_GROUPS:
        tables[f"ai_use_by_{group}"] = ai_use_by(ai, group)
    tables["salary_by_ai_frequency"] = salary_by_ai_frequency(salary)

    by_country = tables["salary_by_country"].set_index("country")
    named_countries = int(by_country["rank"].notna().sum())
    highlighted = {}
    for name in ("United States of America", "Germany", "Hungary", "India"):
        row = by_country.loc[name]
        highlighted[name] = {
            "median_salary": float(row["median"]),
            "n": int(row["n"]),
            "rank": int(row["rank"]),
        }

    frequency = tables["ai_frequency"].set_index("ai_frequency")["pct"]
    summary = {
        "salary_sample_n": len(salary),
        "median_salary": float(salary["salary"].median()),
        "mean_salary": float(salary["salary"].mean()),
        "median_work_exp": float(salary["work_exp"].median()),
        "ranked_countries": named_countries,
        "countries": highlighted,
        "ai_sample_n": len(ai),
        "ai_use_pct": float(100 * ai["ai_use"].mean()),
        "ai_daily_pct": float(frequency["Daily"]),
    }
    return tables, summary
