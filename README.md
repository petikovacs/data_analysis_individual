# What factors influence software developers' salaries and their use of AI tools?

Individual project for **Data Analysis (GKNM_MSTA025)**, Széchenyi István University, autumn 2026/27.
Author: Péter Kovács.

The analysis uses the [Stack Overflow Developer Survey 2025](https://github.com/StackExchange/Survey/tree/main/packages/archive/2025) public dataset.

## Research questions

1. **RQ1** – Which factors explain developers' annual salary? (OLS on log salary)
2. **RQ2** – Who uses AI tools in their development work? (logistic regression)
3. **RQ3** – Is AI tool use associated with higher salary after controlling for the RQ1 factors?

## Repository layout

```
so_survey/    Python package: configuration, loading, cleaning, analysis, figures
scripts/      Command-line entry points (data download, full pipeline)
notebooks/    Step-by-step walkthrough of the pipeline
tests/        pytest test suite
data/raw/     Raw survey data (downloaded, not committed)
data/processed/  Intermediate data (generated, not committed)
results/      Generated tables, figures and summary statistics
report/       Written report
```

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Data

The raw survey file (141 MB) is larger than GitHub's 100 MB file limit, so it is not committed.
Download it with:

```bash
python scripts/download_data.py
```

The script fetches `results.csv` (49,191 responses × 172 columns) and `schema.csv` (codebook)
from the Stack Overflow survey archive, pinned to commit
[`6ae2209`](https://github.com/StackExchange/Survey/tree/6ae2209cd35a55e92739ba82f7887fb86807a069/packages/archive/2025),
and verifies each file against its SHA-256 hash. A file that fails verification is never saved.

| File | SHA-256 |
|---|---|
| `results.csv` | `2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa` |
| `schema.csv` | `1d24951e04eab46c6f9fecef6ce8e6b32a0a14a3f0eecdcf62f70833a74b3ff8` |

All loading and transformation steps are done in Python; no manual spreadsheet editing is involved.

## Cleaning

```bash
python scripts/clean_data.py
```

| Step | Rows |
|---|---:|
| Raw survey responses | 49,191 |
| Professional developers | 37,467 |
| **Salary sample** – employed with reported salary | 16,891 |
| Salary >= $1,000 | 16,559 |
| Trimmed to 1st-99th percentile ($2,107 - $449,575) | 16,228 |
| Complete cases for the salary model | 15,486 |
| **AI sample** – professional developers who answered the AI question and reported work experience | 25,358 |
| Complete cases for the AI model | 20,450 |

The full log is written to `results/cleaning_log.csv`; missing values per variable and the
rule applied to each are in `results/missing_values.csv`.

## Exploratory analysis

```bash
python scripts/run_eda.py
```

Descriptive tables are written to `results/tables/` (salary by country, role, work arrangement,
organisation size, education, manager status and experience; AI-use rates by the same groups).
Headline numbers are collected in `results/results.json`, which is the single source for the
figures quoted in the report.

## Models

```bash
python scripts/run_models.py
```

| Model | Method | n | Fit |
|---|---|---:|---|
| RQ1 – log salary | OLS, HC1 robust SE | 15,486 | R² = 0.585 |
| RQ2 – AI-tool use | Logit (IRLS) | 20,450 | AUC = 0.66, pseudo-R² = 0.052 |
| RQ3 – log salary + AI use | OLS, HC1 robust SE | 15,131 | R² = 0.586 |

Reference categories: United States, back-end developer, in-person work, 20–99 employees,
bachelor's degree. The salary model is also estimated for the USA only and for European
countries only as a robustness check. Both regressions are implemented in NumPy
(`so_survey/models.py`) and tested against `numpy.linalg.lstsq`, the HC1 sandwich formula and
simulated data. Coefficient tables are written to `results/tables/coef_*.csv`.

## Figures and dashboard

```bash
python scripts/make_figures.py            # add --offline to embed plotly.js
```

- `results/figures/fig1…fig7_*.png` – static figures for the report.
- `results/dashboard.html` – interactive dashboard: open it in a browser. It tells the story
  for a non-specialist audience, with hover details, a country picker, a data table under
  every chart and a light/dark theme. Without `--offline` it loads plotly.js from the CDN.
