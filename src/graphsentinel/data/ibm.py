"""Operations between bank accounts, simulated by IBM and published as AMLworld."""

from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from functools import cache, partial
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from graphsentinel import settings
from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import DatasetSpec, LoadOptions, Publication
from graphsentinel.contracts.events import Attempts, EventLog, RawOperations, Truth, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Period, Strict
from graphsentinel.data import tables
from graphsentinel.data.catalogue import FOLDER
from graphsentinel.data.downloads import RemoteFile
from graphsentinel.data.ibm_files import DAY, convert

BATCH: Final = 50_000


class Variant(Strict):
    start: date
    end: date  # the operations from this day on are set aside
    operations: RemoteFile
    accounts: RemoteFile
    attempts: RemoteFile

    @property
    def tried(self) -> bool:
        """Tell whether somebody here has converted these files. If not, nobody knows their hashes."""
        return self.operations.sha256 is not None


class Catalogue(Strict):
    rates_from: str  # the variant that gives exactly the rates of the vocabulary
    vocabulary: Vocabulary
    variants: Mapping[str, Variant]


@cache
def catalogue() -> Catalogue:
    return settings.read(FOLDER / "ibm-aml.toml", Catalogue)


def source(name: str, validation: tuple[Period, ...], test: tuple[Period, ...]) -> DatasetSpec[EventLog]:
    return DatasetSpec(
        world=EventLog,
        load=partial(load, name),
        validation=validation,
        test=test,
        publication=Publication(licence="CDLA-Sharing-1.0", rows=True, weights=True),
        prepare=partial(prepare, name),
        truth=partial(truth, name),
        raw=partial(raw, name),
    )


def september(learn: int, score: int) -> Period:
    """Learn until the end of one day of September 2022, and score from there until the end of another.

    Nobody learns from the classes of day 1. Its accounts have no past, and it only gives one to the rest.
    """
    first, middle, last = (_minute(date(2022, 9, day)) for day in (2, learn + 1, score + 1))
    return Period(train_start=first, train_end=middle, score_start=middle, score_end=last)


def _minute(day: date) -> int:
    return (day - date(1970, 1, 1)).days * DAY


def prepare(name: str, downloads: Path, root: Path) -> None:
    known = catalogue()
    variant = known.variants[name]
    conversion = partial(
        convert,
        start=_minute(variant.start),
        end=_minute(variant.end),
        vocabulary=known.vocabulary,
        tolerance=0 if name == known.rates_from else 1e-4,
    )
    files = (variant.operations, variant.accounts, variant.attempts)
    tables.prepare(root / name, downloads, files, conversion)


def load(name: str, options: LoadOptions) -> EventLog:
    vocabulary = catalogue().vocabulary
    rows = tables.read(options.root / name, "operations")
    currencies = [currency.name for currency in vocabulary.currencies]
    paid = _codes(rows["currency_paid"], currencies)
    # The same operation as `Vocabulary.usd_cents`, which the service applies one by one.
    rates = np.array([currency.usd_cents for currency in vocabulary.currencies], dtype=np.float64)
    cents = np.rint(rows["amount_paid"].to_numpy() * rates[paid - 1])
    time = rows["minute"].to_numpy()
    return EventLog(
        time=time,
        payer=rows["payer"].to_numpy(),
        payee=rows["payee"].to_numpy(),
        usd_cents=np.nan_to_num(cents, nan=-1).astype(np.int64),
        currency_paid=paid,
        currency_received=_codes(rows["currency_received"], currencies),
        payment_format=_codes(rows["payment_format"], vocabulary.payment_formats),
        labels=Labels(rows["laundering"].to_numpy(), time),
        accounts=tables.manifest(options.root / name).counts["accounts"],
        vocabulary=vocabulary,
    )


def _codes(values: pl.Series, names: Sequence[str]) -> Ints:
    """Number the values from 1, in the order of the vocabulary and not in the one of the table."""
    return values.cast(pl.Enum(names)).to_physical().cast(pl.Int64).to_numpy() + 1


def truth(name: str, root: Path) -> Truth:
    schemes = tables.read(root / name, "attempts")
    kinds = schemes.unique("attempt").sort("attempt")["kind"]
    attempts = Attempts(schemes["event"].to_numpy(), schemes["attempt"].to_numpy(), tuple(kinds))
    return Truth(attempts, tables.read(root / name, "accounts", ["owner"])["owner"].to_numpy())


def raw(name: str, root: Path, until: int) -> Iterator[RawOperations]:
    """Give the operations before that minute. The number in their identifier is their position in the log."""
    rows = tables.read(root / name, "operations").filter(pl.col("minute") < until)
    accounts = tables.read(root / name, "accounts", ["bank", "number"])
    for first in range(0, len(rows), BATCH):
        batch = rows[first : first + BATCH]
        payer, payee = accounts[batch["payer"]], accounts[batch["payee"]]
        yield RawOperations(
            tx_id=[f"{name}-{event:09d}" for event in range(first, first + len(batch))],
            minute=batch["minute"].to_numpy(),
            payer_bank=payer["bank"].to_numpy(),
            payer_number=payer["number"].to_list(),
            payee_bank=payee["bank"].to_numpy(),
            payee_number=payee["number"].to_list(),
            amount_paid=batch["amount_paid"].to_numpy(),
            currency_paid=batch["currency_paid"].to_list(),
            amount_received=batch["amount_received"].to_numpy(),
            currency_received=batch["currency_received"].to_list(),
            payment_format=batch["payment_format"].to_list(),
        )
