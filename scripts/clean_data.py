"""Clean the raw survey data and write the cleaning log, missing-value report and samples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey.data import load_survey
from so_survey.pipeline import step_clean


def main() -> None:
    cleaned = step_clean(load_survey())
    print(cleaned.log.to_frame().to_string(index=False))


if __name__ == "__main__":
    main()
