"""Original files that nobody published: the format of the real ones, and not one of their rows."""

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Final, Self
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from graphsentinel.contracts.events import Vocabulary
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data import elliptic, ibm
from graphsentinel.data.downloads import RemoteFile

HEADER: Final = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
FIRST_NAME: Final = 1_000_000  # identifier of the first transaction that `coins` writes


def _place(downloads: Path, contents: Mapping[str, bytes]) -> list[RemoteFile]:
    """Put these files among the downloads, and describe them as the catalogue would."""
    files: list[RemoteFile] = []
    for path, content in contents.items():
        (downloads / path).parent.mkdir(parents=True, exist_ok=True)
        (downloads / path).write_bytes(content)
        # No name that ends in `.invalid` exists, so a test that lacks a file cannot download another one.
        url, sha = f"https://nobody.invalid/{path}", sha256(content).hexdigest()
        files.append(RemoteFile(path=path, url=url, size=len(content), sha256=sha))
    return files


def _text(lines: Sequence[str]) -> str:
    return "".join(f"{line}\n" for line in lines)


def _shuffled(lines: Sequence[str], rng: np.random.Generator) -> list[str]:
    return [lines[int(place)] for place in rng.permutation(len(lines))]


@dataclass(frozen=True)
class Bank:
    """The three files of one variant of AMLworld, line by line."""

    operations: Sequence[str]
    accounts: Sequence[str]
    attempts: Sequence[str]

    def publish(
        self,
        downloads: Path,
        vocabulary: Vocabulary,
        *,
        name: str = "ibm_hi_small",
        start: date = date(2022, 9, 1),
        days: int = 10,
        exact: bool = False,
    ) -> ibm.Catalogue:
        """Leave the files among the downloads and return a catalogue with them alone.

        `exact`: the rates of the vocabulary come from these same files.
        """
        contents = {
            "bank/operations.csv": _text((HEADER, *self.operations)).encode(),
            "bank/accounts.csv": _text(
                ("Bank Name,Bank ID,Account Number,Entity ID,Entity Name", *self.accounts)
            ).encode(),
            "bank/attempts.txt": _text(self.attempts).encode(),
        }
        operations, accounts, attempts = _place(downloads, contents)
        end = start + timedelta(days=days)
        variant = ibm.Variant(
            start=start, end=end, operations=operations, accounts=accounts, attempts=attempts
        )
        rates_from = name if exact else "ibm_another"
        return ibm.Catalogue(rates_from=rates_from, vocabulary=vocabulary, variants={name: variant})

    def shuffled(self, seed: int) -> Self:
        rng = np.random.default_rng(seed)
        operations, accounts = (_shuffled(lines, rng) for lines in (self.operations, self.accounts))
        return replace(self, operations=operations, accounts=accounts)


def bank(seed: int, vocabulary: Vocabulary, *, operations: int = 1500) -> Bank:
    """Ten days and a tail, with many operations in the same minute and every currency from the first day."""
    rng = np.random.default_rng(seed)
    start = datetime(2022, 9, 1)
    accounts = [(int(rng.integers(1, 9)) * 111, f"{number:09X}") for number in rng.integers(16**8, 16**9, 80)]
    minor = {currency.name: currency.minor_units for currency in vocabulary.currencies}
    rates = {currency.name: currency.usd_cents or 0 for currency in vocabulary.currencies}
    names, formats = list(minor), vocabulary.payment_formats

    def amount(units: int, currency: str) -> str:
        digits = len(str(minor[currency])) - 1
        return f"{units // minor[currency]}.{units % minor[currency]:0{digits}d},{currency}"

    def line(minute: int, paid: str, received: str, how: str, laundering: bool) -> str:
        (one, first), (two, second) = (accounts[int(i)] for i in rng.integers(0, len(accounts), 2))
        cents = int(rng.integers(10**9, 10**10))
        gives, gets = (max(round(cents / rates[name]), 1) for name in (paid, received))
        when = f"{start + timedelta(minutes=minute):%Y/%m/%d %H:%M}"
        ends = f"{one:06d},{first},{two:06d},{second}"
        return f"{when},{ends},{amount(gets, received)},{amount(gives, paid)},{how},{int(laundering)}"

    everyday = [line(i, "US Dollar", name, formats[i % len(formats)], False) for i, name in enumerate(names)]
    busy = rng.integers(0, 10 * 1440, 150)
    for minute in rng.choice(busy, operations).tolist():
        paid = names[int(rng.integers(len(names)))]
        received = paid if rng.random() < 0.9 else "US Dollar"
        everyday.append(line(minute, paid, received, formats[int(rng.integers(len(formats)))], False))
    everyday.append(everyday[-1])  # two people can write the same

    attempts: list[str] = []
    crimes: list[str] = []
    for kind, first_minute in (
        ("STACK", 10 * 1440),
        ("FAN-OUT", 3 * 1440),
        ("SCATTER-GATHER", 10 * 1440 - 60),
    ):
        minutes = first_minute + 30 * np.arange(4)
        scheme = [line(minute, "Euro", "Euro", formats[0], True) for minute in minutes.tolist()]
        attempts += [f"BEGIN LAUNDERING ATTEMPT - {kind}", *scheme, f"END LAUNDERING ATTEMPT - {kind}", ""]
        crimes += scheme
    holders = [
        f"Bank {one},{one},{number},{i // 2:09X},Person {i // 2}" for i, (one, number) in enumerate(accounts)
    ]
    return Bank([*crimes, *everyday], holders, attempts)  # in the original files, the crimes also come first


@dataclass(frozen=True)
class Coins:
    """The three files of Elliptic, line by line. Each one comes alone inside its archive."""

    transactions: Sequence[str]
    classes: Sequence[str]
    edges: Sequence[str]

    def publish(self, downloads: Path) -> elliptic.Catalogue:
        """Leave the files among the downloads and return a catalogue that describes them."""
        lines = {
            "features": self.transactions,
            "classes": ("txId,class", *self.classes),
            "edgelist": ("txId1,txId2", *self.edges),
        }
        contents: dict[str, bytes] = {}
        for name, text in lines.items():
            content = io.BytesIO()
            with ZipFile(content, "w", ZIP_DEFLATED) as archive:
                archive.writestr(f"{name}.csv", _text(text))
            contents[f"coins/{name}.csv.zip"] = content.getvalue()
        columns, classes, edges = _place(downloads, contents)
        return elliptic.Catalogue(
            files=elliptic.Files(columns=columns, classes=classes, edges=edges),
            columns=elliptic.catalogue().columns,
        )

    def shuffled(self, seed: int) -> Self:
        rng = np.random.default_rng(seed)
        parts = (_shuffled(lines, rng) for lines in (self.transactions, self.classes, self.edges))
        return type(self)(*parts)


def coins(graph: TransactionGraph) -> Coins:
    """Write a graph with 165 columns as Elliptic wrote its own, with the known crimes first."""
    said = np.full(len(graph), "unknown")
    known, illicit = graph.labels.select(np.arange(len(graph)))
    said[known] = np.where(illicit, "1", "2")
    order = [int(place) for place in np.argsort(said != "1", kind="stable")]
    return Coins(
        transactions=[
            ",".join([str(FIRST_NAME + i), str(graph.time[i]), *(str(value) for value in graph.columns[i])])
            for i in order
        ],
        classes=[f"{FIRST_NAME + i},{said[i]}" for i in order],
        edges=[
            f"{FIRST_NAME + int(spent)},{FIRST_NAME + int(spender)}"
            for spent, spender in zip(graph.spent, graph.spender, strict=True)
        ],
    )
