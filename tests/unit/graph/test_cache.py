"""A history table is computed once for each question, and never read when the question is another."""

import logging
import pickle
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Columns, Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.graph import cache
from graphsentinel.graph.cache import cached_history
from graphsentinel.graph.columns import DAY, WEEK, HistoryColumns
from graphsentinel.graph.history import history_table
from tests.support.worlds import some_targets, tangled_log

LOG, COLUMNS = tangled_log(0), HistoryColumns()
TARGETS = some_targets(LOG, 0, 200)
CUTS = LOG.time[TARGETS]
TABLE = history_table(LOG, TARGETS, COLUMNS, CUTS)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send the tables to an empty folder, and keep also those of small logs."""
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(cache, "LARGE", 1)
    return tmp_path / "data" / "cache"


@pytest.fixture
def computed(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Write down how many rows are computed each time."""
    rows: list[int] = []

    def counted(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> Columns:
        rows.append(len(targets))
        return history_table(log, targets, columns, cut)

    monkeypatch.setattr(cache, "history_table", counted)
    return rows


def test_a_table_is_computed_once_whatever_the_classes_say(folder: Path, computed: list[int]) -> None:
    nobody = LOG.with_labels(LOG.labels.hide(np.ones(len(LOG), dtype=np.bool_)))
    later = LOG.with_labels(LOG.labels.take(np.arange(len(LOG))[::-1]))
    for log in (LOG, LOG, nobody, later):
        np.testing.assert_array_equal(cached_history(log, TARGETS, COLUMNS, CUTS), TABLE)
    assert computed == [200]
    assert len(list(folder.iterdir())) == 1


def changed(name: str) -> EventLog:
    values = getattr(LOG, name).copy()
    values[int(TARGETS.min()) // 2] += 1
    return replace(LOG, **{name: values}, accounts=LOG.accounts + 1)


@pytest.mark.parametrize(
    ("log", "targets", "columns", "cuts"),
    [
        (changed("usd_cents"), TARGETS, COLUMNS, CUTS),
        (changed("payer"), TARGETS, COLUMNS, CUTS),
        (changed("payee"), TARGETS, COLUMNS, CUTS),
        (changed("payment_format"), TARGETS, COLUMNS, CUTS),
        (LOG.before(int(LOG.time[-1])), TARGETS[TARGETS < 2000], COLUMNS, CUTS[TARGETS < 2000]),
        (LOG, TARGETS[::-1], COLUMNS, CUTS[::-1]),
        (LOG, TARGETS, HistoryColumns((DAY, 3 * DAY)), CUTS),
        (LOG, TARGETS, HistoryColumns((WEEK, DAY)), CUTS),
        (LOG, TARGETS, COLUMNS, CUTS + 1),
        (LOG, TARGETS, COLUMNS, CUTS // DAY * DAY),
    ],
    ids=[
        "amount", "payer", "payee", "format", "shorter log", "targets", "windows", "their order", "wait",
        "snapshot",
    ],
)  # fmt: skip
def test_another_question_never_reads_that_table(
    folder: Path, computed: list[int], log: EventLog, targets: Ints, columns: HistoryColumns, cuts: Ints
) -> None:
    cached_history(LOG, TARGETS, COLUMNS, CUTS)
    found = cached_history(log, targets, columns, cuts)
    np.testing.assert_array_equal(found, history_table(log, targets, columns, cuts))
    assert computed == [200, len(targets)]
    assert len(list(folder.iterdir())) == 2


def test_a_table_made_by_other_code_is_not_read(
    folder: Path, computed: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    cached_history(LOG, TARGETS, COLUMNS, CUTS)
    monkeypatch.setattr(cache, "MADE_BY", "a version that counted one minute more")
    cached_history(LOG, TARGETS, COLUMNS, CUTS)
    assert computed == [200, 200]


class Bomb:
    """Leaves a trace if somebody unpickles it."""

    def __init__(self, trace: Path) -> None:
        self.trace = trace

    def __reduce__(self) -> tuple[Callable[..., None], tuple[Path]]:
        return Path.touch, (self.trace,)


def bomb(path: Path) -> Bomb:
    return Bomb(path.parent / "trace")


def shortened(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-1000])


def one_bit(path: Path) -> None:
    """Change one number in the middle, which leaves a file that can still be read."""
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)


def single_array(path: Path) -> None:
    with path.open("wb") as file:
        np.save(file, TABLE)


DAMAGE: dict[str, Callable[[Path], object]] = {
    "empty": lambda path: path.write_bytes(b""),
    "text": lambda path: path.write_bytes(b"not a table"),
    "shortened": shortened,
    "one bit": one_bit,
    "single array": single_array,
    "pickle": lambda path: path.write_bytes(pickle.dumps(bomb(path))),
    "objects": lambda path: np.savez(path, table=np.array([bomb(path)], dtype=object)),
    "another name": lambda path: np.savez(path, other=TABLE),
    "fewer columns": lambda path: np.savez(path, table=TABLE[:, 1:]),
    "another precision": lambda path: np.savez(path, table=TABLE.astype(np.float64)),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_table_is_computed_again(
    folder: Path, computed: list[int], damage: str, caplog: pytest.LogCaptureFixture
) -> None:
    cached_history(LOG, TARGETS, COLUMNS, CUTS)
    (path,) = folder.iterdir()
    DAMAGE[damage](path)
    for _ in range(2):  # and the good one takes its place
        np.testing.assert_array_equal(cached_history(LOG, TARGETS, COLUMNS, CUTS), TABLE)
    assert computed == [200, 200]
    assert list(folder.iterdir()) == [path]  # nobody ran what the pickle carried
    assert path.name in caplog.text


def test_a_table_that_cannot_be_kept_is_still_given(
    folder: Path, computed: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    folder.parent.write_text("a file where the folder should be", encoding="utf-8")
    np.testing.assert_array_equal(cached_history(LOG, TARGETS, COLUMNS, CUTS), TABLE)
    assert computed == [200]
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_a_full_disk_leaves_no_half_table(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(file: BinaryIO, **_: object) -> None:
        file.write(b"half a table")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez", full)
    np.testing.assert_array_equal(cached_history(LOG, TARGETS, COLUMNS, CUTS), TABLE)
    assert list(folder.iterdir()) == []


def test_those_who_ask_at_once_wait_for_the_first(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    computed, together = list[int](), threading.Barrier(4)

    def slow(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> Columns:
        computed.append(len(targets))
        time.sleep(0.5)
        return TABLE

    monkeypatch.setattr(cache, "history_table", slow)

    def ask(_: int) -> Columns:
        together.wait()
        return cached_history(LOG, TARGETS, COLUMNS, CUTS)

    with ThreadPoolExecutor(4) as pool:
        for found in pool.map(ask, range(4)):
            np.testing.assert_array_equal(found, TABLE)
    assert computed == [200]


def test_a_small_log_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path / "data"))
    np.testing.assert_array_equal(cached_history(LOG, TARGETS, COLUMNS, CUTS), TABLE)
    assert list(tmp_path.iterdir()) == []
