import hashlib

import pytest

from so_survey.data import ChecksumError, download, load_survey, sha256

CONTENT = "﻿ResponseId,Country\n1,Hungary\n2,Germany\n".encode("utf-8")
DIGEST = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.csv"
    path.write_bytes(CONTENT)
    return path


def test_sha256_matches_hashlib(source):
    assert sha256(source) == DIGEST


def test_download_verifies_and_saves(source, tmp_path):
    dest = download(source.as_uri(), tmp_path / "raw" / "results.csv", DIGEST)
    assert dest.read_bytes() == CONTENT


def test_download_rejects_wrong_checksum(source, tmp_path):
    dest = tmp_path / "raw" / "results.csv"
    with pytest.raises(ChecksumError):
        download(source.as_uri(), dest, "0" * 64)
    assert not dest.exists()
    assert not list(dest.parent.glob("*.part"))


def test_load_survey_strips_bom_and_indexes(source):
    df = load_survey(source)
    assert df.index.name == "ResponseId"
    assert list(df.columns) == ["Country"]
