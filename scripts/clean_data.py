"""Clean the raw survey data and write the cleaning log, missing-value report and samples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey import config
from so_survey.cleaning import clean
from so_survey.data import load_survey


def main() -> None:
    cleaned = clean(load_survey())

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.log.to_frame().to_csv(config.CLEANING_LOG_CSV, index=False)
    cleaned.missing.to_csv(config.MISSING_VALUES_CSV, index=False)
    for name in ("salary", "salary_model", "ai", "ai_model"):
        getattr(cleaned, name).to_csv(config.PROCESSED_DIR / f"{name}.csv")

    print(cleaned.log.to_frame().to_string(index=False))


if __name__ == "__main__":
    main()
