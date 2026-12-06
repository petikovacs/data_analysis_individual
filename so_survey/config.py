"""Project-wide paths and data source settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
REPORT_DIR = ROOT / "report"

SOURCE_COMMIT = "6ae2209cd35a55e92739ba82f7887fb86807a069"
SOURCE_BASE_URL = (
    "https://media.githubusercontent.com/media/StackExchange/Survey/"
    f"{SOURCE_COMMIT}/packages/archive/2025"
)

RAW_FILES = {
    "results.csv": "2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa",
    "schema.csv": "1d24951e04eab46c6f9fecef6ce8e6b32a0a14a3f0eecdcf62f70833a74b3ff8",
}

RESULTS_CSV = RAW_DIR / "results.csv"
SCHEMA_CSV = RAW_DIR / "schema.csv"
CSV_ENCODING = "utf-8-sig"

RESULTS_JSON = RESULTS_DIR / "results.json"
CLEANING_LOG_CSV = RESULTS_DIR / "cleaning_log.csv"
MISSING_VALUES_CSV = RESULTS_DIR / "missing_values.csv"

PROFESSIONAL_DEVELOPER = "I am a developer by profession"
EMPLOYED = "Employed"
MIN_SALARY_USD = 1_000
SALARY_TRIM_QUANTILES = (0.01, 0.99)
MAX_WORK_EXP_YEARS = 50
MIN_COUNTRY_RESPONSES = 100
MIN_DEV_TYPE_RESPONSES = 150
OTHER = "Other"

SALARY_MODEL_COLUMNS = [
    "log_salary", "work_exp", "dev_type", "manager",
    "remote", "org_size", "education", "country",
]
AI_MODEL_COLUMNS = [
    "ai_use", "work_exp", "dev_type", "remote", "org_size", "education", "country",
]

REFERENCE_LEVELS = {
    "country": "United States of America",
    "dev_type": "Developer, back-end",
    "remote": "In-person",
    "org_size": "20-99",
    "education": "Bachelor's",
}
EUROPE_REFERENCE_COUNTRY = "Germany"
EUROPEAN_COUNTRIES = [
    "Austria", "Belgium", "Bulgaria", "Czech Republic", "Denmark", "Finland",
    "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Netherlands",
    "Norway", "Poland", "Portugal", "Romania", "Spain", "Sweden", "Switzerland",
    "Ukraine", "United Kingdom of Great Britain and Northern Ireland",
]
EXPERIENCE_EVALUATION_YEARS = [0, 10, 20]
AI_EXPERIENCE_STEP_YEARS = 10
