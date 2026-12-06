import numpy as np
import pandas as pd
import pytest

from so_survey import dashboard, figure_data
from so_survey.models import RegressionResult


@pytest.fixture
def ols_result():
    terms = [
        "const", "work_exp", "work_exp_sq", "manager",
        "dev_type[Engineering manager]", "dev_type[Developer, front-end]",
        "remote[Remote]", "country[Hungary]",
    ]
    params = np.array([11.0, 0.07, -0.0015, 0.01, 0.15, -0.08, 0.26, -1.2])
    return RegressionResult("ols", terms, params, np.full(len(terms), 0.02), 1000, {"r2": 0.5})


@pytest.fixture
def logit_result():
    terms = ["const", "work_exp", "dev_type[AI/ML engineer]", "dev_type[Developer, embedded applications or devices]"]
    params = np.array([1.5, -0.02, 0.9, -0.7])
    return RegressionResult("logit", terms, params, np.full(len(terms), 0.1), 1000, {})


@pytest.mark.parametrize("name, expected", [
    ("United States of America", "USA"),
    ("Developer, front-end", "Front-end developer"),
    ("Developer, embedded applications or devices", "Embedded developer"),
    ("Hungary", "Hungary"),
])
def test_short_name(name, expected):
    assert figure_data.short_name(name) == expected


def test_salary_effects_excludes_country_and_groups_terms(ols_result):
    effects = figure_data.salary_effects(ols_result)
    assert "Hungary" not in effects["label"].tolist()
    assert effects["group"].iloc[0] == "Manages people"
    roles = effects[effects["group"].str.startswith("Role")]
    assert roles["label"].tolist() == ["Engineering manager", "Front-end developer"]
    assert np.isclose(roles["effect_pct"].iloc[0], 100 * np.expm1(0.15))


def test_experience_curve_starts_at_zero(ols_result):
    curve = figure_data.experience_curve(ols_result, max_years=10)
    assert curve["salary_vs_start_pct"].iloc[0] == 0
    assert len(curve) == 11


def test_ai_odds_by_role_has_unique_columns(logit_result):
    odds = figure_data.ai_odds_by_role(logit_result)
    assert odds.columns.is_unique
    assert odds["label"].tolist() == ["AI/ML engineer", "Embedded developer"]
    assert np.isclose(odds["odds_ratio"].iloc[0], np.exp(0.9))
    assert (odds["ci_low"] < odds["odds_ratio"]).all()


@pytest.mark.parametrize("n, expected", [(1, "1st"), (2, "2nd"), (3, "3rd"), (11, "11th"), (22, "22nd"), (26, "26th")])
def test_ordinal(n, expected):
    assert dashboard.ordinal(n) == expected


def test_table_escapes_and_formats():
    df = pd.DataFrame({"name": ["<b>A</b>"], "value": [1234.5]})
    html = dashboard._table(df, {"Name": "", "Value": "${:,.0f}"})
    assert "&lt;b&gt;A&lt;/b&gt;" in html
    assert "$1,234" in html or "$1,235" in html
