"""Compute descriptive statistics and write them to results/tables/ and results/results.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey.cleaning import clean
from so_survey.data import load_survey
from so_survey.pipeline import step_eda


def main() -> None:
    print(json.dumps(step_eda(clean(load_survey())), indent=2))


if __name__ == "__main__":
    main()
