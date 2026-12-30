"""Converted tables arrive whole or not at all, and they say which files they come from."""

import json
import shutil
import signal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import polars as pl
import pytest

from graphsentinel.data import UNFINISHED, DataError, tables
from graphsentinel.data.downloads import RemoteFile

SOURCES = {"invented/operations.csv": "0" * 64}
TABLE = pl.DataFrame({"minute": [1, 2, 3], "laundering": [False, True, False]})
CONTENT = b"1\n2\n"
ORIGINAL = RemoteFile(
    path="invented/minutes.csv",
    url="https://nobody.invalid/minutes.csv",
    size=4,
    sha256=sha256(CONTENT).hexdigest(),
)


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


def test_the_same_rows_give_the_same_files(tmp_path: Path) -> None:
    # A release names its data by the SHA-256 of the manifest. Nothing in it may depend on the day, nor on
    # the pieces that the table was made of.
    whole = pl.DataFrame({"minute": range(1000)})
    pieces = pl.concat([whole[:1], whole[1:]], rechunk=False)
    for name, frame in (("one", whole), ("other", pieces)):
        tables.write(tmp_path / name, {"operations": frame}, sources=SOURCES, counts={"operations": 1000})
    for name in ("manifest.json", "operations.parquet"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "other" / name).read_bytes()


def test_a_conversion_that_fails_changes_nothing(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", full)
    with pytest.raises(OSError, match="No space left"):
        tables.write(folder, {"operations": TABLE[:1]}, sources=SOURCES, counts={})
    assert [path.name for path in folder.parent.iterdir()] == ["invented"]
    assert tables.read(folder, "operations").equals(TABLE)


def test_a_process_that_is_killed_leaves_a_hidden_folder_and_the_tables_as_they_were(folder: Path) -> None:
    program = """
import os, signal, sys
from pathlib import Path
import polars as pl
from graphsentinel.data import tables
pl.DataFrame.write_parquet = lambda *_: os.kill(os.getpid(), signal.SIGKILL)
tables.write(Path(sys.argv[1]), {"operations": pl.DataFrame({"minute": [9]})}, sources={}, counts={})
"""
    done = subprocess.run([sys.executable, "-c", program, folder], check=False)
    assert done.returncode == -signal.SIGKILL
    (left,) = [path.name for path in folder.parent.iterdir() if path != folder]
    assert left.startswith(UNFINISHED)  # the help of the command says what it is
    assert tables.read(folder, "operations").equals(TABLE)


def test_another_conversion_replaces_the_whole_folder(folder: Path) -> None:
    tables.write(folder, {"accounts": TABLE}, sources=SOURCES, counts={})
    assert {path.name for path in folder.iterdir()} == {"accounts.parquet", "manifest.json"}


def test_tables_that_are_not_there_say_how_to_get_them(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="graphsentinel data prepare elliptic"):
        tables.read(tmp_path / "elliptic", "transactions")


def test_tables_that_cannot_be_read_say_how_to_check_them(folder: Path) -> None:
    told = r"(?s)operations\.parquet cannot be read: .*data verify invented"
    path = folder / "operations.parquet"
    path.write_bytes(path.read_bytes()[:-20])  # this one fails in Polars
    with pytest.raises(DataError, match=told):
        tables.read(folder, "operations")
    (folder / "manifest.json").unlink()
    (folder / "manifest.json").mkdir()  # and this one, in the file system
    with pytest.raises(DataError, match=told):
        tables.read(folder, "operations")


@pytest.mark.parametrize("change", [{"version": 2}, {"counts": {"operations": "many"}}, {"other": 1}])
def test_tables_of_another_version_are_not_read(folder: Path, change: dict[str, object]) -> None:
    path = folder / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | change), "utf-8")
    with pytest.raises(DataError, match=r"another version.*graphsentinel data prepare invented"):
        tables.read(folder, "operations")


@pytest.mark.parametrize("name", ["../secret", "../../secret", "a/../../secret", "/secret", ".secret", ""])
@pytest.mark.parametrize("part", ["tables", "sources"])
def test_a_manifest_that_names_files_of_other_folders_is_not_read(part: str, name: str, folder: Path) -> None:
    # What has changed is deleted. The manifest of a stranger could name any file of this machine.
    path = folder / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | {part: {name: "0" * 64}}), "utf-8")
    with pytest.raises(DataError):
        tables.manifest(folder)


def test_a_file_that_has_changed_is_deleted_and_named(folder: Path) -> None:
    expected = tables.manifest(folder).tables
    assert list(tables.altered(folder, expected)) == []
    path = folder / "operations.parquet"
    path.write_bytes(path.read_bytes()[:-1] + b"?")
    assert list(tables.altered(folder, expected)) == [path]
    assert not path.exists()
    assert list(tables.altered(folder, expected)) == []  # there is nothing left to read by mistake
    with pytest.raises(DataError, match=r"lacks operations\.parquet.*graphsentinel data prepare invented"):
        tables.read(folder, "operations")


def test_an_altered_file_that_cannot_be_deleted_is_told_too(
    folder: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # It stays there, and whoever loads the tables would read it.
    def refuse(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    expected, path = tables.manifest(folder).tables, folder / "operations.parquet"
    path.write_bytes(b"?")
    monkeypatch.setattr(Path, "unlink", refuse)
    with pytest.raises(PermissionError):
        list(tables.altered(folder, expected))
    assert caplog.messages == [f"Deleting {path}: it has changed"]


class Conversion:
    """Counts how many times the original files are converted."""

    def __init__(self, tmp_path: Path) -> None:
        self.downloads, self.folder, self.times = tmp_path / "downloads", tmp_path / "tables" / "invented", 0
        self.original = self.downloads / ORIGINAL.path
        self.original.parent.mkdir(parents=True)
        self.original.write_bytes(CONTENT)

    def __call__(self, minutes: Path) -> tables.Converted:
        self.times += 1
        minutes.read_text(encoding="utf-8")
        frame = pl.read_csv(minutes, has_header=False, new_columns=["minute"], schema={"minute": pl.Int64})
        return {"minutes": frame}, {"minutes": len(frame)}

    def prepare(self, original: RemoteFile = ORIGINAL) -> None:
        tables.prepare(self.folder, self.downloads, [original], self)


def test_original_files_are_converted_once(tmp_path: Path) -> None:
    conversion = Conversion(tmp_path)
    for _ in range(2):
        conversion.prepare()
    assert conversion.times == 1
    assert tables.read(conversion.folder, "minutes")["minute"].to_list() == [1, 2]
    assert tables.manifest(conversion.folder).sources == {ORIGINAL.path: ORIGINAL.sha256}


def test_tables_are_enough_without_their_original_files(tmp_path: Path) -> None:
    conversion = Conversion(tmp_path)
    conversion.prepare()
    conversion.original.unlink()
    conversion.prepare()  # it would have to download them
    assert conversion.times == 1


def test_an_altered_table_is_converted_again_and_told(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    conversion = Conversion(tmp_path)
    conversion.prepare()
    path = conversion.folder / "minutes.parquet"
    path.write_bytes(b"?")
    conversion.prepare()
    assert f"Deleting {path}: it has changed" in caplog.messages
    assert conversion.times == 2
    assert tables.read(conversion.folder, "minutes")["minute"].to_list() == [1, 2]


def test_another_original_file_is_another_conversion(tmp_path: Path) -> None:
    conversion = Conversion(tmp_path)
    conversion.prepare()
    conversion.original.write_bytes(b"3\n4\n")
    conversion.prepare(ORIGINAL.model_copy(update={"sha256": sha256(b"3\n4\n").hexdigest()}))
    assert tables.read(conversion.folder, "minutes")["minute"].to_list() == [3, 4]


def test_the_manifest_names_the_content_of_a_file_that_nobody_had_seen(tmp_path: Path) -> None:
    conversion = Conversion(tmp_path)
    for _ in range(2):
        conversion.prepare(ORIGINAL.model_copy(update={"sha256": None}))
    assert conversion.times == 1
    assert tables.manifest(conversion.folder).sources == {ORIGINAL.path: ORIGINAL.sha256}


@pytest.mark.parametrize("content", [b"1\nx\n", b"\xff\n2\n"], ids=["not a number", "not text"])
def test_a_file_that_cannot_be_converted_leaves_nothing_behind(content: bytes, tmp_path: Path) -> None:
    conversion = Conversion(tmp_path)
    conversion.original.write_bytes(content)
    with pytest.raises(DataError, match="invented cannot be prepared"):
        conversion.prepare(ORIGINAL.model_copy(update={"sha256": None}))
    assert not conversion.folder.exists()


@pytest.mark.parametrize("part", ["downloads", "tables"])
def test_a_folder_that_cannot_be_used_is_told(part: str, tmp_path: Path) -> None:
    conversion = Conversion(tmp_path)
    shutil.rmtree(conversion.downloads)
    (tmp_path / part).write_bytes(b"")  # with a file in its place nobody can write there, not even root
    with pytest.raises(DataError, match=rf"invented cannot be prepared: .*{part}"):
        conversion.prepare()


def test_a_full_disk_is_told_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = pl.DataFrame.write_parquet

    def on_a_full_disk(frame: pl.DataFrame, _: Path) -> None:
        write(frame, "/dev/full")  # whatever is written there answers that there is no space

    monkeypatch.setattr(pl.DataFrame, "write_parquet", on_a_full_disk)
    conversion = Conversion(tmp_path)
    with pytest.raises(DataError, match=r"invented cannot be prepared: .*No space left"):
        conversion.prepare()
    assert list(conversion.folder.parent.iterdir()) == []
