"""Fit the salary and AI-use models and write coefficient tables and results/results.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey import config
from so_survey.cleaning import clean
from so_survey.data import load_survey
from so_survey.pipeline import step_models


def main() -> None:
    step_models(clean(load_survey()))
    results = json.loads(config.RESULTS_JSON.read_text(encoding="utf-8"))["models"]
    print(json.dumps({k: v for k, v in results.items() if k != "H6_ai_roles_and_controls"}, indent=2))


if __name__ == "__main__":
    main()
