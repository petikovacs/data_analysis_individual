"""The analysis pipeline as separate steps, shared by the command-line scripts and the notebook."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from so_survey import config, dashboard, figure_data, figures
from so_survey.analysis import fit_ai, hypotheses, salary_models, summarize
from so_survey.cleaning import CleanedData, clean
from so_survey.data import download_raw_data, load_survey
from so_survey.eda import describe
from so_survey.models import RegressionResult
from so_survey.reporting import save_table, update_results


@dataclass
class Models:
    """All fitted models: salary models by name and the AI-use logit."""

    salary: dict[str, RegressionResult]
    ai: RegressionResult


def step_clean(raw: pd.DataFrame) -> CleanedData:
    """Clean the raw data and write the cleaning log, missing-value report and samples."""
    cleaned = clean(raw)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log = cleaned.log.to_frame()
    log.to_csv(config.CLEANING_LOG_CSV, index=False)
    cleaned.missing.to_csv(config.MISSING_VALUES_CSV, index=False)
    for name in ("salary", "salary_model", "ai", "ai_model"):
        getattr(cleaned, name).to_csv(config.PROCESSED_DIR / f"{name}.csv")
    update_results("cleaning", {
        f"{row.sample}: {row.step}": int(row.rows) for row in log.itertuples()
    })
    return cleaned


def step_eda(cleaned: CleanedData) -> dict:
    """Write the descriptive tables and the ``eda`` section of the results JSON."""
    tables, summary = describe(cleaned.salary, cleaned.ai)
    for name, table in tables.items():
        save_table(table, name)
    update_results("eda", summary)
    return summary


def step_models(cleaned: CleanedData) -> Models:
    """Fit all models, write coefficient tables and the ``models`` section of the results JSON."""
    models = Models(salary=salary_models(cleaned.salary_model), ai=fit_ai(cleaned.ai_model))
    for name, result in models.salary.items():
        save_table(result.table(), f"coef_{name}", decimals=4)
    save_table(models.ai.table(), "coef_ai_logit", decimals=4)
    save_table(hypotheses(models.salary, models.ai), "hypotheses")
    update_results("models", summarize(models.salary, models.ai))
    return models


def step_figures(cleaned: CleanedData, models: Models, offline: bool = False) -> list[Path]:
    """Render the static figures and the interactive dashboard."""
    data = figure_data.build(cleaned, models.salary, models.ai)
    return [*figures.make_all(data), dashboard.render(data, offline=offline)]


def run(download: bool = True, offline_dashboard: bool = False, log=print) -> None:
    """Run every step from the raw download to the dashboard."""
    if download:
        log("Downloading and verifying raw data ...")
        download_raw_data()
    log("Loading survey ...")
    raw = load_survey()
    log("Cleaning ...")
    cleaned = step_clean(raw)
    log("Descriptive statistics ...")
    step_eda(cleaned)
    log("Fitting models ...")
    models = step_models(cleaned)
    log("Rendering figures and dashboard ...")
    step_figures(cleaned, models, offline=offline_dashboard)
    log(f"Done. Results in {config.RESULTS_DIR}")
