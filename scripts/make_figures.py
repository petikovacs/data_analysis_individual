"""Render the report figures (results/figures/*.png) and the interactive dashboard (results/dashboard.html)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey import dashboard, figure_data, figures
from so_survey.analysis import fit_ai, salary_models
from so_survey.cleaning import clean
from so_survey.data import load_survey


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="embed plotly.js in the dashboard so it works without internet")
    args = parser.parse_args()

    cleaned = clean(load_survey())
    models = salary_models(cleaned.salary_model)
    data = figure_data.build(cleaned, models, fit_ai(cleaned.ai_model))

    for path in [*figures.make_all(data), dashboard.render(data, offline=args.offline)]:
        print(path)


if __name__ == "__main__":
    main()
