import numpy as np
import pandas as pd

from so_survey import cleaning


def test_remote_keeps_five_ordered_levels():
    raw = pd.Series([
        "Remote",
        "In-person",
        "Hybrid (some remote, leans heavy to in-person)",
        "Hybrid (some in-person, leans heavy to flexibility)",
        "Your choice (very flexible, you can come in when you want or just as needed)",
        np.nan,
    ])
    out = cleaning.recode_remote(raw)
    assert out.tolist()[:5] == [
        "Remote", "In-person", "Hybrid, mostly in-person", "Hybrid, mostly flexible", "Your choice",
    ]
    assert pd.isna(out.iloc[5])
    assert out.cat.ordered


def test_org_size_drops_freelancers_and_unknown():
    raw = pd.Series([
        "20 to 99 employees",
        "Just me - I am a freelancer, sole proprietor, etc.",
        "I don’t know",
    ])
    out = cleaning.recode_org_size(raw)
    assert out.iloc[0] == "20-99"
    assert out.iloc[1:].isna().all()


def test_education_groups_and_other_missing():
    raw = pd.Series([
        "Bachelor’s degree (B.A., B.S., B.Eng., etc.)",
        "Master’s degree (M.A., M.S., M.Eng., MBA, etc.)",
        "Professional degree (JD, MD, Ph.D, Ed.D, etc.)",
        "Associate degree (A.A., A.S., etc.)",
        "Other (please specify):",
        np.nan,
    ])
    out = cleaning.recode_education(raw)
    assert out.tolist()[:4] == ["Bachelor's", "Master's", "Doctoral/professional", "Below bachelor's"]
    assert out.iloc[4:].isna().all()


def test_work_exp_above_limit_is_missing():
    out = cleaning.recode_work_exp(pd.Series([0, 50, 51, 100]))
    assert out.tolist()[:2] == [0, 50]
    assert out.iloc[2:].isna().all()


def test_ai_use_counts_planners_as_non_users():
    raw = pd.Series([
        "Yes, I use AI tools daily",
        "Yes, I use AI tools monthly or infrequently",
        "No, but I plan to soon",
        "No, and I don't plan to",
        np.nan,
    ])
    frequency, use = cleaning.recode_ai(raw)
    assert use.tolist()[:4] == [1.0, 1.0, 0.0, 0.0]
    assert pd.isna(use.iloc[4])
    assert frequency.iloc[2] == "Plans to"


def test_lump_rare_keeps_missing():
    values = pd.Series(["A"] * 3 + ["B"] + [np.nan])
    out = cleaning.lump_rare(values, min_count=2)
    assert out.tolist()[:4] == ["A", "A", "A", "Other"]
    assert pd.isna(out.iloc[4])


def test_lump_to_uses_given_levels():
    values = pd.Series(["A", "B", "C", np.nan])
    out = cleaning.lump_to(values, ["A", "C"])
    assert out.tolist()[:3] == ["A", "Other", "C"]
    assert pd.isna(out.iloc[3])


def _raw_frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "MainBranch": ["I am a developer by profession"] * (n - 10) + ["I am learning to code"] * 10,
        "Employment": "Employed",
        "ConvertedCompYearly": np.r_[rng.uniform(10_000, 200_000, n - 1), 500],
        "WorkExp": rng.integers(0, 30, n).astype(float),
        "DevType": "Developer, back-end",
        "ICorPM": "Individual contributor",
        "RemoteWork": "Remote",
        "OrgSize": "20 to 99 employees",
        "EdLevel": "Bachelor’s degree (B.A., B.S., B.Eng., etc.)",
        "Country": "Hungary",
        "AISelect": "Yes, I use AI tools daily",
    }, index=pd.RangeIndex(1, n + 1, name="ResponseId"))


def test_clean_logs_every_step_with_decreasing_rows():
    cleaned = cleaning.clean(_raw_frame())
    log = cleaned.log.to_frame()
    salary_rows = log.loc[log["sample"] == "salary", "rows"].tolist()
    assert salary_rows == sorted(salary_rows, reverse=True)
    assert log["rows"].iloc[0] == 200
    assert len(cleaned.salary_model) == salary_rows[-1]
    assert cleaned.salary["salary"].min() >= 1_000
    assert set(cleaned.missing["variable"]) >= {"log_salary", "ai_use", "org_size"}
