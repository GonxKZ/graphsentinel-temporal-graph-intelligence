"""`doctor` says what is installed, where the data are and what is missing."""

import sqlite3
from importlib import metadata
from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.commands.doctor import wal_is_safe


@pytest.fixture(autouse=True)
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "tables").mkdir()
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path))
    return tmp_path


def test_it_names_what_it_finds(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    told = capsys.readouterr().out
    for package in ("graphsentinel", "numpy", "xgboost-cpu"):
        assert f"{package} {metadata.version(package)}" in told
    assert f"SQLite {sqlite3.sqlite_version}" in told
    assert str(data) in told
    assert "event_boosting" in told
    assert "synthetic_events" in told


def test_it_says_which_folders_have_not_been_made_yet(capsys: pytest.CaptureFixture[str]) -> None:
    main(["doctor"])
    lines = capsys.readouterr().out.splitlines()
    missing = next(line for line in lines if "not made yet" in line)
    assert "releases" in missing
    assert "tables" not in missing


def test_what_is_missing_comes_with_the_way_to_install_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("graphsentinel.provenance.packages", lambda: {"python": "3.12.14"})
    assert main(["doctor"]) == 0
    told = capsys.readouterr().out
    assert "uv sync --inexact --extra service" in told
    assert "uv sync --inexact --extra cpu" in told


@pytest.mark.parametrize(
    ("version", "good"),
    [
        ((3, 44, 5), False),
        ((3, 44, 6), True),
        ((3, 45, 0), False),
        ((3, 50, 6), False),
        ((3, 50, 7), True),
        ((3, 51, 2), False),
        ((3, 51, 3), True),
        ((3, 53, 1), True),
    ],
)
def test_the_versions_of_sqlite_that_can_corrupt_a_database(
    version: tuple[int, int, int], good: bool
) -> None:
    assert wal_is_safe(version) is good


def test_a_sqlite_that_can_corrupt_a_database_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 46, 1))
    assert main(["doctor"]) == 1
    assert "can corrupt a database" in capsys.readouterr().out
