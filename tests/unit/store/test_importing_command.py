"""`graphsentinel store import`: a store with the history that a released model is going to use."""

from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import START, synthetic_events
from graphsentinel.store.operations import last_seq
from graphsentinel.store.schema import Store
from tests.support.releases import released
from tests.unit.store.samples import WRONG_FOLDERS, disk_of, wrong_folder


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return released(synthetic_events(SEED).log, tmp_path_factory.mktemp("release") / "test-1")


def imported(file: Path, release: Path, until: str, data: str = "synthetic_events") -> int:
    order = ["store", "import", str(file), "--release", str(release), "--data", data, "--until", until]
    return main(order)


@pytest.mark.parametrize(
    ("until", "minute"),
    [
        ("2023-11-20", START + 6 * 1440),
        ("2023-11-20T08:30+01:00", START + 6 * 1440 + 450),
    ],
)
def test_it_takes_what_happened_before_an_instant(
    until: str, minute: int, release: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file, log = tmp_path / "store" / "service.sqlite3", synthetic_events(SEED).log
    assert imported(file, release, until) == 0
    count = int((log.time < minute).sum())
    assert f"has a history of {count:,} operations" in capsys.readouterr().out
    store = Store.open(file, log.vocabulary.currencies)  # with the rates of the model
    with store.reading() as connection:
        assert last_seq(connection) == count
        assert connection.execute("SELECT max(minute) FROM tx").fetchone()[0] < minute
    store.close()


def test_it_says_what_it_cannot_do(release: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "service.sqlite3"
    assert imported(file, tmp_path, "2023-11-20") == 1
    assert "manifest.json cannot be read" in capsys.readouterr().err
    assert imported(file, release, "2023-11-20", data="nothing") == 1
    assert "nothing" in capsys.readouterr().err
    assert imported(file, release, "2023-11-20", data="synthetic_transactions") == 1
    assert "does not keep the operations as they were sent" in capsys.readouterr().err
    assert not file.exists()
    assert imported(file, release, "2023-11-15") == 0
    assert imported(file, release, "2023-11-16") == 1
    assert "already has operations" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        imported(file, release, "yesterday")


@pytest.mark.parametrize("folder", WRONG_FOLDERS)
def test_a_store_that_cannot_be_made_is_told_in_one_line(
    folder: str, release: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    place = wrong_folder(tmp_path, folder)
    assert imported(place / "service.sqlite3", release, "2023-11-15") == 1
    told = capsys.readouterr().err
    assert told.startswith(f"graphsentinel: {place}")
    assert told.count("\n") == 1


def test_a_history_that_does_not_fit_leaves_an_empty_store(
    release: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "service.sqlite3"
    with disk_of(256 * 1024):  # the tables fit, and six days of operations do not
        assert imported(file, release, "2023-11-20") == 1
    told = capsys.readouterr().err
    assert told.startswith(f"graphsentinel: {file}: ")
    assert told.count("\n") == 1
    assert imported(file, release, "2023-11-15") == 0
