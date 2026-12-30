"""`graphsentinel store backup` and `store verify`: a copy that is known to be whole, and one that is not."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.store.reviews import Decision, Draw, Source, decide, open_case, seals
from graphsentinel.store.schema import Store
from tests.unit.store.samples import (
    AS_ANYBODY,
    NOW,
    WRONG_FOLDERS,
    analysed,
    disk_of,
    stored,
    wrong_folder,
)


@pytest.fixture
def decided(store: Store) -> Store:
    """A store with two operations and three decisions about one of them."""
    with store.writing() as connection:
        analysis = analysed(connection, stored(connection, "t-1", 0, 1, 2), 0.5)
        stored(connection, "t-2", 1, 2, 3)
        open_case(connection, analysis, Draw(Source.SCORE, blind=False, inclusion_probability=1), "1", NOW)
        for version in range(3):
            told = {"expected_version": version, "verdict": "licit", "reason": "They are the same company"}
            decide(connection, 1, "ana", f"key-{version}", Decision.model_validate(told), NOW)
    return store


def test_a_copy_can_be_checked_with_a_seal_that_was_kept(
    decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copies" / "monday.sqlite3"
    assert main(["store", "backup", str(decided.path), str(copy)]) == 0  # its service has it open
    assert main(["store", "verify", str(copy)]) == 0
    with decided.reading() as connection:
        known = seals(connection)
    told = capsys.readouterr().out
    assert "is whole. Operations: 2. Decisions, as they were sealed: 3." in told
    assert told.splitlines()[-1] == f"Last seal: {known[-1]}"
    assert main(["store", "verify", str(copy), "--expect", known[1]]) == 0  # of any decision
    assert main(["store", "verify", str(copy), "--expect", "0" * 64]) == 1
    assert "no decision of" in capsys.readouterr().err


def test_an_edited_decision_is_found(
    decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copy.sqlite3"
    decided.copy(copy)
    with closing(sqlite3.connect(copy)) as connection, connection:
        connection.execute("DROP TRIGGER review_event_no_update")
        connection.execute("UPDATE review_event SET verdict = 'illicit' WHERE event_id = 2")
    assert main(["store", "verify", str(copy)]) == 1
    assert "decision 2 is not the one that was sealed" in capsys.readouterr().err


def test_a_damaged_file_is_found(decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    copy = tmp_path / "copy.sqlite3"
    decided.copy(copy)
    with closing(sqlite3.connect(copy)) as connection:
        size, page = (
            connection.execute(f"PRAGMA {name}").fetchone()[0] for name in ("page_size", "page_count")
        )
        root = connection.execute("SELECT rootpage FROM sqlite_schema WHERE name = 'tx_by_payer'")
        place = root.fetchone()[0]
    assert place <= page
    with copy.open("r+b") as file:  # as if a part of the disk had been lost
        file.seek((place - 1) * size)
        file.write(bytes(size))
    assert main(["store", "verify", str(copy)]) == 1
    assert "is damaged" in capsys.readouterr().err


def test_an_operation_without_its_account_is_found(
    decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copy.sqlite3"
    decided.copy(copy)
    with closing(sqlite3.connect(copy)) as connection, connection:
        connection.execute("DROP TRIGGER account_no_delete")
        connection.execute("DELETE FROM account WHERE account_id = 3")
    assert main(["store", "verify", str(copy)]) == 1
    assert "a row of tx points to nothing" in capsys.readouterr().err


@pytest.mark.parametrize("folder", WRONG_FOLDERS)
def test_a_copy_that_cannot_be_made_is_told_in_one_line(
    folder: str, decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    place = wrong_folder(tmp_path, folder)
    assert main(["store", "backup", str(decided.path), str(place / "monday.sqlite3")]) == 1
    told = capsys.readouterr().err
    assert told.startswith(f"graphsentinel: {place}")
    assert told.count("\n") == 1


def test_a_copy_that_does_not_fit_leaves_nothing_behind(
    decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copies" / "monday.sqlite3"
    with disk_of(3 * 4096):
        assert main(["store", "backup", str(decided.path), str(copy)]) == 1
    told = capsys.readouterr().err
    assert told.startswith(f"graphsentinel: {copy}")
    assert told.count("\n") == 1
    assert list(copy.parent.iterdir()) == []


@AS_ANYBODY
def test_a_whole_copy_in_a_closed_folder_is_not_said_to_be_wrong(
    decided: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copies" / "monday.sqlite3"
    decided.copy(copy)
    copy.parent.chmod(0o500)
    try:
        assert main(["store", "verify", str(copy)]) == 1
    finally:
        copy.parent.chmod(0o700)
    told = capsys.readouterr().err
    assert "not a store" not in told
    assert "is damaged" not in told
    assert "SQLite has to write in it and in its folder" in told
    assert main(["store", "verify", str(copy)]) == 0
