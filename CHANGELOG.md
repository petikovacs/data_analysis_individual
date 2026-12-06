# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.7.0] - 2026-12-06 – Reproducibility and code quality

### Added
- `scripts/run_analysis.py` runs the whole pipeline in one command
  (`--skip-download`, `--offline`); `so_survey.pipeline` holds the steps, shared
  by all scripts and the notebook.
- `notebooks/walkthrough.ipynb`: the analysis step by step with explanations,
  committed without outputs.
- `so_survey.analysis.hypotheses` derives the verdict on each hypothesis from
  the estimates at the 5% level; written to `results/tables/hypotheses.csv`.
- `cleaning` section in `results/results.json` with the row count of every step.
- Docstring-coverage test for every module and public function or class.
- GitHub Actions workflow running the test suite on Python 3.11 and 3.13.

### Changed
- README rewritten around the findings: quick start, hypothesis table,
  pipeline overview and reproducibility notes.
- The step scripts (`clean_data.py`, `run_eda.py`, `run_models.py`,
  `make_figures.py`) call the shared pipeline steps instead of duplicating them.
- `jupyter` added to the requirements.

### Removed
- Unused `report/` directory and `REPORT_DIR` setting; no written report is
  part of the deliverables.

### Verified
- A fresh copy of the repository, with the data downloaded again, reproduces
  all 36 result files byte for byte.

## [0.6.0] - 2026-12-06 – Figures and interactive dashboard

### Added
- `so_survey.figure_data` prepares the data behind every chart from the cleaned
  samples and fitted models, so the report figures and the dashboard show the
  same numbers.
- `so_survey.figures`: seven report figures in `results/figures/` – median
  salary by country (Hungary highlighted), experience profile, salary effects
  by factor with 95% CI, remote premium within the USA and Europe, AI-use
  frequency, AI use by experience, AI odds ratios by role.
- `so_survey.dashboard`: single-file interactive dashboard
  `results/dashboard.html` for a non-specialist audience – headline numbers,
  plain-English takeaways, hover tooltips, country picker with a profile card,
  factor tabs, a "Show data" table under every chart, light and dark theme.
- `so_survey.theme`: shared colour tokens, checked for colour-vision deficiency
  and contrast in light and dark mode.
- `scripts/make_figures.py` renders both; `--offline` embeds plotly.js so the
  dashboard works without internet.
- Tests for labels, effect grouping, experience curve, odds-ratio table,
  ordinal numbers and HTML table escaping.

## [0.5.0] - 2026-12-06 – Regression models

### Added
- `so_survey.models`: OLS with HC1 heteroskedasticity-robust standard errors and
  logistic regression fitted by IRLS, both in NumPy; treatment-coded design
  matrices; AUC via the Mann-Whitney statistic; experience profile (marginal
  return per year and peak of the quadratic).
- `so_survey.analysis` specifies the models and collects the numbers for each
  hypothesis:
  - RQ1 salary model (n = 15,486, R² = 0.585) with variants without roles (H2),
    country only and without country (H4).
  - Robustness checks: the salary model for the USA only and for European
    countries only (Germany as reference).
  - RQ2 AI-use logit (n = 20,450, AUC = 0.66, McFadden pseudo-R² = 0.052).
  - RQ3 salary model with the AI-use indicator (+4.2%, 95% CI +2.0% to +6.5%).
- `scripts/run_models.py` writes a coefficient table per model to
  `results/tables/coef_*.csv` and the `models` section of `results/results.json`.
- Tests: OLS against `numpy.linalg.lstsq`, HC1 against the sandwich formula,
  R², logit on simulated data, AUC, design matrix, experience peak.

### Changed
- Work arrangement keeps all five survey answers (in-person, two hybrid
  variants, "your choice", remote) instead of three merged levels.
- Rare countries and roles are determined once in the salary sample and the same
  lists are applied to the AI sample, so both models share the same categories.
- EDA tables regenerated accordingly.

## [0.4.0] - 2026-12-05 – Exploratory data analysis

### Added
- `so_survey.eda` computes descriptive statistics for both samples:
  numeric summary of salary and experience; salary distribution (n, share,
  median, mean, quartiles, rank by median) by country, role, work arrangement,
  organisation size, education, manager status and experience band; AI-use
  frequency distribution; AI-use rate by role, work arrangement, organisation
  size, education, country and experience band; salary by AI-use frequency.
- Ordinal groups keep their natural order; the "Other" group is not ranked.
- `so_survey.reporting` writes tables to `results/tables/*.csv` (rounded to two
  decimals) and keeps `results/results.json` as the single source of headline
  numbers, one section per analysis step.
- `scripts/run_eda.py` produces 16 tables and the `eda` section of
  `results/results.json` (median salary $81,210; Hungary $45,688, 26th of 32
  countries; 80.8% use AI tools, 50.7% daily).
- Tests for experience bands, group tables, ordering and results merging.

## [0.3.0] - 2026-12-05 – Data cleaning

### Added
- `so_survey.cleaning` recodes the raw answers into analysis variables:
  log salary, work experience (> 50 years set to missing), developer role,
  people-manager flag, work arrangement (In-person / Hybrid / Remote),
  organisation size ("Just me" and "I don't know" set to missing),
  education in four levels ("Other" set to missing), AI-use frequency and a
  0/1 AI-use indicator (non-users who plan to use AI count as non-users).
- Salary sample: professional developers, employed, salary >= $1,000, trimmed
  to the 1st-99th percentile ($2,107 - $449,575): 16,228 rows; 15,486 complete
  cases for the salary model.
- AI sample: professional developers who answered the AI question and reported
  work experience: 25,358 rows; 20,450 complete cases for the AI model.
- Rare categories merged into "Other": countries with < 100 and roles with
  < 150 responses, counted within each sample.
- `CleaningLog` records the row count after every filter;
  `results/cleaning_log.csv` and `results/missing_values.csv` (missing counts
  per model variable and the rule applied) are generated by
  `scripts/clean_data.py`, which also writes the samples to `data/processed/`.
- Tests for every recoding rule, rare-category merging and the cleaning log.

## [0.2.0] - 2026-12-05 – Data ingestion

### Added
- `scripts/download_data.py` downloads `results.csv` and `schema.csv` from the
  Stack Overflow survey archive, pinned to commit `6ae2209`.
- SHA-256 verification of every downloaded file; a file that fails verification
  is never saved, and a verified existing file is not downloaded again.
- `so_survey.data.load_survey()` loads the responses indexed by `ResponseId`
  (UTF-8 BOM handled, duplicate IDs rejected); `load_schema()` loads the codebook.
- Offline tests for hashing, download, checksum rejection and loading.
- README section on obtaining the data.

## [0.1.0] - 2026-12-05 – Project structure

### Added
- Directory layout: `so_survey/`, `scripts/`, `tests/`, `notebooks/`, `data/`,
  `results/`, `report/`.
- `requirements.txt` (numpy, pandas, matplotlib, plotly, pytest) and
  `pyproject.toml` with pytest settings.
- `.gitignore` excluding raw and processed data, virtual environments and caches;
  `.gitattributes` enforcing LF line endings.
- `so_survey.config` with project paths.
- README with the research questions, repository layout and setup steps.
