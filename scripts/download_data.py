"""Download the Stack Overflow Developer Survey 2025 raw files into data/raw/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey.data import download_raw_data, sha256


def main() -> None:
    for path in download_raw_data():
        print(f"{path.name:<12} {path.stat().st_size:>12,} bytes  sha256 {sha256(path)}")


if __name__ == "__main__":
    main()
