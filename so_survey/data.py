"""Downloading, verifying and loading the raw survey files."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from so_survey import config


class ChecksumError(RuntimeError):
    """Raised when a downloaded file does not match its expected SHA-256 hash."""


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str) -> Path:
    """Download ``url`` to ``dest`` and verify its checksum.

    An existing file with the correct hash is kept as is. The download goes to a
    temporary file first, so a failed or corrupted download never leaves a
    partial file at ``dest``.
    """
    dest = Path(dest)
    if dest.exists() and sha256(dest) == expected_sha256:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url) as response, open(tmp, "wb") as fh:
            shutil.copyfileobj(response, fh)
        actual = sha256(tmp)
        if actual != expected_sha256:
            raise ChecksumError(
                f"{dest.name}: expected SHA-256 {expected_sha256}, got {actual}"
            )
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def download_raw_data(raw_dir: Path = config.RAW_DIR) -> list[Path]:
    """Download every file listed in ``config.RAW_FILES`` into ``raw_dir``."""
    return [
        download(f"{config.SOURCE_BASE_URL}/{name}", Path(raw_dir) / name, digest)
        for name, digest in config.RAW_FILES.items()
    ]


def _require(path: Path) -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    return Path(path)


def load_survey(path: Path = config.RESULTS_CSV) -> pd.DataFrame:
    """Load the survey responses as a DataFrame indexed by ``ResponseId``."""
    df = pd.read_csv(_require(path), encoding=config.CSV_ENCODING, low_memory=False)
    df = df.set_index("ResponseId")
    if not df.index.is_unique:
        raise ValueError("ResponseId contains duplicates")
    return df


def load_schema(path: Path = config.SCHEMA_CSV) -> pd.DataFrame:
    """Load the survey codebook (question names and texts)."""
    return pd.read_csv(_require(path), encoding=config.CSV_ENCODING)
