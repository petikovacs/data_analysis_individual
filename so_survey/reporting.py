"""Writing result tables and the machine-readable results summary."""

import json
from pathlib import Path

import pandas as pd

from so_survey import config


def save_table(
    df: pd.DataFrame, name: str, tables_dir: Path = config.TABLES_DIR, decimals: int = 2
) -> Path:
    """Write ``df`` rounded to ``decimals`` to ``tables_dir/<name>.csv`` and return the path."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / f"{name}.csv"
    df.round(decimals).to_csv(path, index=False)
    return path


def update_results(section: str, values: dict, path: Path = config.RESULTS_JSON) -> Path:
    """Store ``values`` under ``section`` in the results JSON, keeping other sections."""
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[section] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
