"""Fit the salary and AI-use models and write coefficient tables and results/results.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey.analysis import fit_ai, salary_models, summarize
from so_survey.cleaning import clean
from so_survey.data import load_survey
from so_survey.reporting import save_table, update_results


def main() -> None:
    cleaned = clean(load_survey())
    models = salary_models(cleaned.salary_model)
    ai_model = fit_ai(cleaned.ai_model)

    for name, result in models.items():
        save_table(result.table(), f"coef_{name}", decimals=4)
    save_table(ai_model.table(), "coef_ai_logit", decimals=4)

    summary = summarize(models, ai_model)
    update_results("models", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "H6_ai_roles_and_controls"}, indent=2))


if __name__ == "__main__":
    main()
