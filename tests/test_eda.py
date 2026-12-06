import json

import numpy as np
import pandas as pd

from so_survey import eda
from so_survey.reporting import update_results


def test_experience_band_edges():
    bands = eda.experience_band(pd.Series([0, 2, 3, 10, 11, 50]))
    assert bands.astype(str).tolist() == ["0-2", "0-2", "3-5", "6-10", "11-15", "31-50"]


def test_salary_by_sorts_by_median_and_skips_other_in_rank():
    df = pd.DataFrame({
        "country": ["A", "A", "B", "B", "Other", "Other"],
        "salary": [10, 30, 50, 70, 100, 200],
    })
    table = eda.salary_by(df, "country").set_index("country")
    assert table.index.tolist() == ["Other", "B", "A"]
    assert table.loc["B", "median"] == 60
    assert table.loc["B", "rank"] == 1
    assert table.loc["A", "rank"] == 2
    assert pd.isna(table.loc["Other", "rank"])
    assert np.isclose(table["share_pct"].sum(), 100)


def test_ordinal_groups_keep_natural_order():
    levels = ["low", "mid", "high"]
    df = pd.DataFrame({
        "level": pd.Categorical(["low", "mid", "high"], categories=levels, ordered=True),
        "salary": [300, 100, 200],
    })
    table = eda.salary_by(df, "level")
    assert table["level"].astype(str).tolist() == levels
    assert table["rank"].tolist() == [1, 3, 2]


def test_ai_use_by_returns_percentages():
    df = pd.DataFrame({"remote": ["Remote"] * 4 + ["In-person"] * 2, "ai_use": [1, 1, 1, 0, 0, 1]})
    table = eda.ai_use_by(df, "remote").set_index("remote")
    assert table.loc["Remote", "ai_use_pct"] == 75
    assert table.loc["In-person", "n"] == 2


def test_update_results_keeps_other_sections(tmp_path):
    path = tmp_path / "results.json"
    update_results("a", {"x": 1}, path)
    update_results("b", {"y": 2}, path)
    update_results("a", {"x": 3}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": {"x": 3}, "b": {"y": 2}}
