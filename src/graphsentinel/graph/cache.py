"""Keeps the history tables of large logs on disk, so that each one is computed only once.

Every seed, every model and every delay of the classes read the same rows. The
folder can be deleted at any time: whatever is missing is computed again.
"""

import fcntl
import hashlib
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Final
from zipfile import BadZipFile

import numpy as np

from graphsentinel.contracts.arrays import Columns, Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table
from graphsentinel.settings import data_root

LARGE: Final = 200_000  # events; the table of a smaller log takes less time than finding it on disk
# Changing how a column is computed changes the name of every table, so an old one is never read.
MADE_BY: Final = np.__version__ + "".join(
    Path(__file__).with_name(name).read_text(encoding="utf-8") for name in ("columns.py", "history.py")
)
_logger = logging.getLogger(__name__)


def cached_history(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> Columns:
    """Return the same as `history_table`, and compute it only if nobody has asked for it before."""
    if len(log) < LARGE or not columns.history:
        return history_table(log, targets, columns, cut)
    folder = data_root() / "cache"
    path = folder / f"{fingerprint(log, targets, columns, cut)}.npz"
    shape = (len(targets), len(columns.names))
    found = _read(path, shape)
    if found is None:
        with _one_at_a_time(folder):
            found = _read(path, shape)  # somebody may have finished while this one waited
            if found is None:
                found = history_table(log, targets, columns, cut)
                _write(path, found)
    return found


def fingerprint(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> str:
    """Name a table by all that decides its numbers. The classes are not part of it, for they decide none."""
    found = hashlib.sha256(repr((MADE_BY, columns)).encode())
    events = (log.time, log.payer, log.payee, log.usd_cents)
    codes = (log.currency_paid, log.currency_received, log.payment_format)
    for values in (*events, *codes, targets, cut):
        found.update(f"{values.dtype.str}{len(values)}".encode())
        found.update(np.ascontiguousarray(values).data)
    return found.hexdigest()


@contextmanager
def _one_at_a_time(folder: Path) -> Generator[None]:
    """Let one in and make the rest wait: together, several tables would not fit in memory."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        lock = os.open(folder, os.O_RDONLY)
    except OSError:
        yield  # nothing can be kept there, and writing will say why
        return
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def _read(path: Path, shape: tuple[int, int]) -> Columns | None:
    """Return the table, or None if it is not there or is not what was written."""
    try:
        with path.open("rb") as file:
            table = np.load(file, allow_pickle=False)["table"]  # and it also checks the sum of the file
        if table.shape != shape or table.dtype != np.float32:
            raise ValueError(f"it holds {table.dtype} {table.shape}")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, LookupError, EOFError, BadZipFile, MemoryError) as error:
        if path.exists():
            _logger.warning("%s is damaged and is computed again: %s", path.name, error)
        return None
    return table


def _write(path: Path, table: Columns) -> None:
    """Write next to it and rename: whoever reads finds the whole table or none."""
    part = path.with_suffix(f".{os.getpid()}.part")
    try:
        with part.open("wb") as file:
            np.savez(file, table=table)
        part.replace(path)
    except OSError as error:
        _logger.warning("the history table cannot be kept: %s", error)
    finally:
        with suppress(OSError):  # after the change of name it is no longer there
            part.unlink()
