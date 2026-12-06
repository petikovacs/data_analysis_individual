"""Run the full analysis: download, cleaning, descriptive statistics, models, figures and dashboard."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so_survey.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true",
                        help="use the files already in data/raw/ without checking them")
    parser.add_argument("--offline", action="store_true",
                        help="embed plotly.js in the dashboard so it works without internet")
    args = parser.parse_args()
    run(download=not args.skip_download, offline_dashboard=args.offline)


if __name__ == "__main__":
    main()
