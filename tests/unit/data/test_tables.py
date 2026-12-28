"""Converted tables arrive whole or not at all, and they say which files they come from."""

import json
from pathlib import Path

import polars as pl
import pytest

from graphsentinel.data import DataError, tables

SOURCES = {"invented/operations.csv": "0" * 64}
TABLE = pl.DataFrame({"minute": [1, 2, 3], "laundering": [False, True, False]})


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    folder = tmp_path / "tables" / "invented"
    tables.write(folder, {"operations": TABLE}, sources=SOURCES, counts={"operations": 3})
    return folder


def test_what_is_written_can_be_read_by_columns(folder: Path) -> None:
    assert tables.read(folder, "operations").equals(TABLE)
    assert tables.read(folder, "operations", ["laundering"]).columns == ["laundering"]
    assert tables.manifest(folder).counts == {"operations": 3}
    assert tables.manifest(folder).sources == SOURCES


def test_the_same_rows_give_the_same_files(folder: Path, tmp_path: Path) -> None:
    # A release names its data by the SHA-256 of the manifest, so nothing in it may depend on the day.
    again = pl.concat([TABLE[:1], TABLE[1:]], rechunk=False)
    tables.write(tmp_path / "again", {"operations": again}, sources=SOURCES, counts={"operations": 3})
    for name in ("manifest.json", "operations.parquet"):
        assert (tmp_path / "again" / name).read_bytes() == (folder / name).read_bytes()


def test_a_conversion_that_fails_changes_nothing(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", full)
    with pytest.raises(OSError, match="No space left"):
        tables.write(folder, {"operations": TABLE[:1]}, sources=SOURCES, counts={})
    assert [path.name for path in folder.parent.iterdir()] == ["invented"]
    assert tables.read(folder, "operations").equals(TABLE)


def test_another_conversion_replaces_the_whole_folder(folder: Path) -> None:
    tables.write(folder, {"accounts": TABLE}, sources=SOURCES, counts={})
    assert {path.name for path in folder.iterdir()} == {"accounts.parquet", "manifest.json"}


def test_tables_that_are_not_there_say_how_to_get_them(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="graphsentinel data prepare elliptic"):
        tables.read(tmp_path / "elliptic", "transactions")


@pytest.mark.parametrize("change", [{"version": 2}, {"counts": {"operations": "many"}}, {"other": 1}])
def test_tables_of_another_version_are_not_read(folder: Path, change: dict[str, object]) -> None:
    path = folder / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | change), "utf-8")
    with pytest.raises(DataError, match=r"another version.*graphsentinel data prepare invented"):
        tables.read(folder, "operations")


def test_a_table_that_has_changed_is_deleted_and_named(folder: Path) -> None:
    assert list(tables.altered(folder)) == []
    path = folder / "operations.parquet"
    path.write_bytes(path.read_bytes()[:-1] + b"?")
    assert list(tables.altered(folder)) == [path]
    assert not path.exists()
    with pytest.raises(DataError, match="graphsentinel data prepare invented"):
        tables.read(folder, "operations")
