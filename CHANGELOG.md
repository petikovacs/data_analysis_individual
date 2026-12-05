# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-05 – Data ingestion

### Added
- `scripts/download_data.py` downloads `results.csv` and `schema.csv` from the
  Stack Overflow survey archive, pinned to commit `6ae2209`.
- SHA-256 verification of every downloaded file; a file that fails verification
  is never saved, and a verified existing file is not downloaded again.
- `so_survey.data.load_survey()` loads the responses indexed by `ResponseId`
  (UTF-8 BOM handled, duplicate IDs rejected); `load_schema()` loads the codebook.
- Offline tests for hashing, download, checksum rejection and loading.
- README section on obtaining the data.

## [0.1.0] - 2026-12-05 – Project structure

### Added
- Directory layout: `so_survey/`, `scripts/`, `tests/`, `notebooks/`, `data/`,
  `results/`, `report/`.
- `requirements.txt` (numpy, pandas, matplotlib, plotly, pytest) and
  `pyproject.toml` with pytest settings.
- `.gitignore` excluding raw and processed data, virtual environments and caches;
  `.gitattributes` enforcing LF line endings.
- `so_survey.config` with project paths.
- README with the research questions, repository layout and setup steps.
