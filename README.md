# What factors influence software developers' salaries and their use of AI tools?

[![tests](https://github.com/petikovacs/data_analysis_individual/actions/workflows/tests.yml/badge.svg)](https://github.com/petikovacs/data_analysis_individual/actions/workflows/tests.yml)

Individual project for **Data Analysis (GKNM_MSTA025)**, Széchenyi István University, autumn 2026/27.
Author: Péter Kovács.

The analysis uses the public [Stack Overflow Developer Survey 2025](https://github.com/StackExchange/Survey/tree/main/packages/archive/2025)
(49,191 responses from 177 countries, collected 29 May – 23 June 2025).

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\Activate.ps1         # Windows (PowerShell)
pip install -r requirements.txt
python scripts/run_analysis.py     # download, clean, analyse, plot (about 10 seconds)
pytest                             # 51 tests, no data download needed
```

Then open **`results/dashboard.html`** in a browser, or follow the analysis step by step in
**`notebooks/walkthrough.ipynb`**.

## Research questions and findings

| | Hypothesis | Evidence | Verdict |
|---|---|---|---|
| **RQ1** | *Which factors explain developers' salaries?* | OLS on log salary, n = 15,486, R² = 0.585 | |
| H1 | Experience raises salary with diminishing returns | +7.3% in year one, +4.2% at 10 years, peak after 24 years | Supported |
| H2 | Managers earn more | +0.6% (p = 0.74) next to roles; +6.9% (p < 0.001) without roles | Partly supported |
| H3 | Remote and hybrid workers earn more | Fully remote +29.6%; all four non-office arrangements positive | Supported |
| H4 | Country explains the most | R² country alone 0.464 vs all other factors 0.254 | Supported |
| **RQ2** | *Who uses AI tools?* | Logit, n = 20,450, AUC = 0.66 | |
| H5 | Less experienced developers use AI more | Odds × 0.81 per 10 years of experience (p < 0.001) | Supported |
| H6 | AI use differs by role | 11 of 14 roles differ from back-end developers | Supported |
| **RQ3** | *Do AI users earn more, all else equal?* | +4.2% (95% CI +2.0% to +6.5%) | Positive association |

- **Where you work matters most.** Median salary is $150,000 in the USA, $83,531 in Germany and
  $45,688 in Hungary (26th of 32 countries). With the same profile, a developer in Hungary earns
  71% less than in the USA.
- **Management roles, not managing people, carry the premium.** Engineering managers earn +16.6% and
  senior executives +25.1% more than back-end developers; a people-manager flag adds nothing once the
  role is known.
- **The remote premium is partly a country effect.** It falls from +29.6% across all countries to
  +22.3% within Europe and +18.8% within the USA, but does not disappear.
- **Four in five developers use AI tools, half of them daily.** Use falls with experience; AI/ML engineers
  (2.5× the odds) and engineering managers (2.1×) use them most, embedded (0.5×) and desktop
  developers (0.56×) least.
- **AI users earn about 4% more** than comparable non-users. This is an association in cross-sectional
  data, not a causal effect.

The verdicts are computed from the estimates at the 5% level (`so_survey.analysis.hypotheses`,
`results/tables/hypotheses.csv`); all numbers are in `results/results.json`.

**Limitations.** Self-selected online sample; self-reported salaries converted at a single exchange
rate; cross-sectional data; unobserved skills may drive remote work, AI use and pay at the same time.

## Repository layout

```
so_survey/        Python package
  config.py       paths, data source, thresholds, reference categories
  data.py         download with SHA-256 verification, loading
  cleaning.py     recoding, filters, missing values, cleaning log
  eda.py          descriptive statistics
  models.py       OLS with HC1 robust SE and logit (IRLS), in NumPy
  analysis.py     model specifications and hypothesis verdicts
  figure_data.py  data behind every chart
  figures.py      static figures (matplotlib)
  dashboard.py    interactive HTML dashboard (Plotly)
  pipeline.py     the pipeline as steps, shared by scripts and notebook
scripts/          command-line entry points
notebooks/        walkthrough.ipynb – the analysis step by step
tests/            pytest suite
data/raw/         raw survey data (downloaded, not committed)
data/processed/   cleaned samples (generated, not committed)
results/          tables, figures, dashboard and results.json (generated, committed)
```

## Pipeline

`python scripts/run_analysis.py` runs every step. Each step can also be run on its own:

| Step | Script | Output |
|---|---|---|
| Download | `download_data.py` | `data/raw/results.csv`, `schema.csv` (SHA-256 verified) |
| Cleaning | `clean_data.py` | `results/cleaning_log.csv`, `results/missing_values.csv`, `data/processed/*.csv` |
| Descriptive statistics | `run_eda.py` | `results/tables/salary_by_*.csv`, `ai_use_by_*.csv` |
| Models | `run_models.py` | `results/tables/coef_*.csv`, `hypotheses.csv` |
| Figures and dashboard | `make_figures.py` | `results/figures/*.png`, `results/dashboard.html` |

All steps write their headline numbers to `results/results.json`. Options of `run_analysis.py`:
`--skip-download` uses the files already in `data/raw/`; `--offline` embeds plotly.js in the
dashboard (about 4.7 MB) so it works without internet.

### Data

The raw survey file (141 MB) is larger than GitHub's 100 MB file limit, so it is not committed. The
download is pinned to commit
[`6ae2209`](https://github.com/StackExchange/Survey/tree/6ae2209cd35a55e92739ba82f7887fb86807a069/packages/archive/2025)
of the Stack Overflow survey archive, and each file is verified against its hash; a file that fails
verification is never saved.

| File | SHA-256 |
|---|---|
| `results.csv` | `2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa` |
| `schema.csv` | `1d24951e04eab46c6f9fecef6ce8e6b32a0a14a3f0eecdcf62f70833a74b3ff8` |

All loading and transformation steps are done in Python; no manual spreadsheet editing is involved.

### Cleaning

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

Missing values are handled in code: experience above 50 years, "Just me" / "I don't know" company
sizes and "Other" education are set to missing, and models use complete cases. Countries with fewer
than 100 and roles with fewer than 150 salary responses are merged into "Other" in both samples.

### Models

| Model | Method | n | Fit |
|---|---|---:|---|
| RQ1 – log salary | OLS, HC1 robust SE | 15,486 | R² = 0.585 |
| RQ2 – AI-tool use | Logit (IRLS) | 20,450 | AUC = 0.66, pseudo-R² = 0.052 |
| RQ3 – log salary + AI use | OLS, HC1 robust SE | 15,131 | R² = 0.586 |

Reference categories: United States, back-end developer, in-person work, 20–99 employees,
bachelor's degree. Robustness checks re-estimate the salary model for the USA only and for European
countries only. Both regressions are implemented in NumPy and tested against `numpy.linalg.lstsq`,
the HC1 sandwich formula and simulated data.

## Reproducibility

- Pinned data source with hash verification; no random numbers anywhere in the pipeline.
- Running the pipeline twice, or from a fresh clone, produces byte-identical files in `results/`.
- The test suite (unit tests for every recoding rule, the regression implementations, chart data and
  docstring coverage) runs on GitHub Actions for Python 3.11 and 3.13 on every push.
- The notebook is committed without outputs; it calls the same pipeline steps as the scripts.

Changes are documented in [CHANGELOG.md](CHANGELOG.md).
