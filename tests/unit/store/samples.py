"""Small operations and analyses, for the tests of the store and of the service."""

import os
import resource
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Final

import pytest

from graphsentinel.contracts.events import Currency, Vocabulary
from graphsentinel.contracts.releases import Calibration, ReleaseManifest, ReviewPolicy, TrainedOn
from graphsentinel.contracts.signals import RiskSettings
from graphsentinel.contracts.timing import Timing
from graphsentinel.store.operations import (
    MINUTE,
    Context,
    Detail,
    RawOperation,
    Relation,
    Risk,
    Signals,
    StoredAnalysis,
    StoredOperation,
    insert,
    instant,
    save_analysis,
)

NOW: Final = 1_700_000_000 // 60 * MINUTE
VOCABULARY: Final = Vocabulary(
    currencies=(
        Currency(name="Euro", minor_units=100, usd_cents=1.1),
        Currency(name="Token", minor_units=1, usd_cents=None),
        Currency(name="Dollar", minor_units=100, usd_cents=1),
    ),
    payment_formats=("Wire", "Cash"),
)


def policy(threshold: float = 0.5, audit: float = 0, blind: float = 0) -> ReviewPolicy:
    """Return one that opens a case for each alert. With chances of 0 or 1, nothing depends on the draw."""
    return ReviewPolicy(
        version="toy-policy",
        threshold=threshold,
        audit_probability=audit,
        blind_probability=blind,
        audit_key_id="toy-key",
    )


def manifest(**changes: object) -> ReleaseManifest:
    """Describe a model that learnt nothing. The changes are its fields."""
    values: dict[str, object] = {
        "model_version": "m-1",
        "detector": "toy",
        "timing": Timing(),
        "members": ("member-0",),
        "files": {},
        "vocabulary": VOCABULARY,
        "calibration": Calibration(slope=1, intercept=0, start=0, end=1),
        "policy": policy(),
        "signals": RiskSettings(group_threshold=0.3),
        "trained_on": TrainedOn(dataset="toy", manifest_sha256=None, until=date(2023, 1, 1)),
        "commit": None,
        "packages": {},
        "seeds": (0,),
    }
    return ReleaseManifest.model_validate({**values, **changes})


def account(number: int) -> dict[str, object]:
    return {"bank": 10 + number, "number": f"A-{number}"}


def told(tx_id: str = "t-1", **changes: object) -> dict[str, object]:
    """Return the body that a sender would write."""
    return {
        "tx_id": tx_id,
        "event_time": "2023-11-14T22:13:20Z",
        "payer": account(1),
        "payee": account(2),
        "amount_paid": 1000,
        "currency_paid": "Euro",
        "amount_received": 1000,
        "currency_received": "Euro",
        "payment_format": "Wire",
        **changes,
    }


def raw(tx_id: str = "t-1", **changes: object) -> RawOperation:
    return RawOperation.model_validate(told(tx_id, **changes))


def stored(
    connection: sqlite3.Connection, tx_id: str, minute: int, payer: int, payee: int
) -> StoredOperation:
    """Store an operation of that minute, counted from the one of `NOW`."""
    one = raw(tx_id, payer=account(payer), payee=account(payee))
    moment = NOW + minute * MINUTE
    return insert(connection, one.model_copy(update={"event_time": instant(moment)}), 1100, NOW)


def detail(**changes: object) -> Detail:
    risk = Risk(risk=0.001, interval=(0.0, 0.1), events=0, withheld=0)
    values: dict[str, object] = {
        "alert": True,
        "interval": (0.4, 0.6),
        "logits": (-0.4, 0.4),
        "inputs": {"usd": 2.4, "last_usd": None},
        "warnings": ("no_history",),
        "context": Context(events=0, truncated=False),
        "signals": Signals(
            payer=risk, payee=risk, relation=Relation(risk=0.002, earlier_events=0), group=None
        ),
    }
    return Detail.model_validate({**values, **changes})


def analysed(
    connection: sqlite3.Connection, operation: StoredOperation, score: float, **changes: int
) -> StoredAnalysis:
    values = {"cut": operation.minute, "graph_seq": operation.seq, **changes}
    return save_analysis(connection, operation.seq, "m-1", score, detail(), NOW, **values)


AS_ANYBODY: Final = pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
WRONG_FOLDERS: Final = ("a file", pytest.param("closed", marks=AS_ANYBODY))


def wrong_folder(place: Path, kind: str) -> Path:
    """Return a folder where nobody can write, or something that is no folder."""
    found = place / kind
    if kind == "closed":
        found.mkdir(mode=0o500)
    else:
        found.write_text("")
    return found


@contextmanager
def disk_of(size: int) -> Generator[None]:
    """Let nobody write past that byte of a file, as if the disk ended there."""
    before, most = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, most))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (before, most))
