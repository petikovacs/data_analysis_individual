"""Compute descriptive statistics and write them to results/tables/ and results/results.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey.cleaning import clean
from so_survey.data import load_survey
from so_survey.eda import describe
from so_survey.reporting import save_table, update_results


def main() -> None:
    cleaned = clean(load_survey())
    tables, summary = describe(cleaned.salary, cleaned.ai)
    for name, table in tables.items():
        save_table(table, name)
    update_results("eda", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
