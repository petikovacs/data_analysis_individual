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

The raw survey file is larger than GitHub's 100 MB file limit, so it is not committed.
All loading and transformation steps are done in Python; no manual spreadsheet editing is involved.
