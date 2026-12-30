"""Converts the files of AMLworld: an order that says nothing, whole amounts and numbered accounts."""

from io import BytesIO
from math import isclose
from pathlib import Path
from typing import Final

import polars as pl

from graphsentinel.contracts.events import Currency, Vocabulary
from graphsentinel.data import DataError
from graphsentinel.data.order import fingerprints
from graphsentinel.data.tables import Converted

DAY: Final = 1440
DOLLAR: Final = "US Dollar"

_HEADER: Final = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
# The same columns with names of our own: in the header, two of them are called `Account`.
_COLUMNS: Final = (
    "minute",
    "payer_bank",
    "payer_number",
    "payee_bank",
    "payee_number",
    "amount_received",
    "currency_received",
    "amount_paid",
    "currency_paid",
    "payment_format",
    "laundering",
)
_BEGIN: Final = "BEGIN LAUNDERING ATTEMPT - "
_END: Final = "END LAUNDERING ATTEMPT - "


def convert(
    operations: Path,
    accounts: Path,
    attempts: Path,
    *,
    start: int,
    end: int,
    vocabulary: Vocabulary,
    tolerance: float,
) -> Converted:
    """Return the tables of what happened before `end`, and count what is set aside.

    The vocabulary has to come out again from the first four days, which are all that anybody knew when
    the first period to score begins. `tolerance` is how much its rates may differ.
    """
    with operations.open(encoding="utf-8") as file:
        if file.readline().rstrip("\n") != _HEADER:
            raise DataError(f"{operations.name} does not have the columns of AMLworld")
    every = _parse(operations, skip=1)
    _compare(deduce(every.filter(pl.col("minute") < start + 4 * DAY)), vocabulary, tolerance)
    kept = _in_order(_coded(every, vocabulary).filter(pl.col("minute") < end))
    kept, names = _numbered(kept)

    schemes = _attempts(attempts)
    # Two operations can say the same, and then each attempt takes one of them.
    repetition = _position().over("fingerprint").alias("repetition")
    criminal = kept.select("fingerprint", "laundering", event=_position()).filter("laundering")
    seen = _fingerprinted(_coded(schemes, vocabulary).filter(pl.col("minute") < end)).with_columns(repetition)
    seen = seen.join(
        criminal.with_columns(repetition), on=["fingerprint", "repetition"], how="left", validate="1:1"
    )
    if seen["event"].null_count():
        raise DataError(f"an attempt of {attempts.name} has operations that are not in {operations.name}")
    seen = seen.select("event", "kind", attempt=pl.col("attempt").rank("dense").cast(pl.Int64) - 1)
    counts = {
        "operations": len(kept),
        "accounts": len(names),
        "attempts": seen["attempt"].n_unique(),
        "operations set aside": len(every) - len(kept),
        "attempts set aside": schemes["attempt"].n_unique() - seen["attempt"].n_unique(),
    }
    return {
        "operations": kept.select("minute", "payer", "payee", *_COLUMNS[5:]),
        "accounts": _with_owner(names, accounts),
        "attempts": seen.sort("attempt", "event"),
    }, counts


def _parse(source: Path | BytesIO, skip: int = 0) -> pl.DataFrame:
    text = pl.read_csv(source, has_header=False, skip_rows=skip, schema=dict.fromkeys(_COLUMNS, pl.String))
    amounts = {
        side: [pl.col(f"amount_{side}").str.extract(r"^(\d+)\.(\d+)$", part) for part in (1, 2)]
        for side in ("paid", "received")
    }
    rows = text.with_columns(
        pl.col("minute").str.to_datetime("%Y/%m/%d %H:%M").dt.epoch("ms") // 60_000,
        pl.col("payer_bank", "payee_bank").cast(pl.Int64),
        pl.col("laundering").cast(pl.Enum(["0", "1"])) == "1",
        # The smallest units are the digits without the point, as long as all the amounts of a currency have
        # the same decimals. A decimal number would be rounded somewhere, and the trees cut at exact values.
        **{f"amount_{side}": (whole + part).cast(pl.Int64) for side, (whole, part) in amounts.items()},
        **{f"decimals_{side}": part.str.len_bytes() for side, (_, part) in amounts.items()},
    )
    wrong = [name for name, missing in rows.null_count().row(0, named=True).items() if missing]
    if wrong:
        raise DataError(
            f"there are rows without a value, or with one that cannot be read, in {', '.join(wrong)}"
        )
    return rows


def deduce(rows: pl.DataFrame) -> Vocabulary:
    """Read from the operations the payment formats, the currencies and what each one is worth in dollars.

    The rate of a currency divides all the cents of its exchanges with the dollar by all its smallest
    units. Sums of integers do not depend on the order of the rows, and in them the large amounts, where
    the rounding of each operation does not show, are the ones that decide.
    """
    sides = (("paid", "received"), ("received", "paid"))
    written = pl.concat(
        rows.select(name=f"currency_{side}", decimals=f"decimals_{side}") for side, _ in sides
    )
    exchanges = pl.concat(
        rows.filter(pl.col(f"currency_{side}") != DOLLAR, pl.col(f"currency_{other}") == DOLLAR).select(
            name=f"currency_{side}", units=f"amount_{side}", cents=f"amount_{other}"
        )
        for side, other in sides
    )
    totals = exchanges.group_by("name").agg(pl.col("cents", "units").cast(pl.Int128).sum())
    rates = {DOLLAR: 1.0} | {name: cents / units for name, cents, units in totals.iter_rows()}
    decimals = written.group_by("name").agg(pl.col("decimals").max()).sort("name")
    return Vocabulary(
        currencies=tuple(
            Currency(name=name, minor_units=10**digits, usd_cents=rates.get(name))
            for name, digits in decimals.iter_rows()
        ),
        payment_formats=tuple(rows["payment_format"].unique().sort()),
    )


def _compare(found: Vocabulary, said: Vocabulary, tolerance: float) -> None:
    for kind, ours, theirs in (
        ("payment formats", found.payment_formats, said.payment_formats),
        ("currencies", *([currency.name for currency in each.currencies] for each in (found, said))),
    ):
        if list(ours) != list(theirs):
            raise DataError(f"the {kind} of the first four days are {ours}, and in the catalogue {theirs}")
    for ours, theirs in zip(found.currencies, said.currencies, strict=True):
        close = isclose(ours.usd_cents or 0, theirs.usd_cents or 0, rel_tol=tolerance)
        if ours.minor_units != theirs.minor_units or not close:
            raise DataError(f"the first four days say {ours}, and the catalogue {theirs}")


def _coded(rows: pl.DataFrame, vocabulary: Vocabulary) -> pl.DataFrame:
    """Refuse the names that are not in the vocabulary, and the amounts written with other decimals."""
    digits = {currency.name: len(str(currency.minor_units)) - 1 for currency in vocabulary.currencies}
    for side in ("paid", "received"):
        expected = pl.col(f"currency_{side}").cast(pl.Enum(list(digits))).replace_strict(digits)
        wrong = rows.filter(expected != pl.col(f"decimals_{side}"))
        if len(wrong):
            raise DataError(f"{len(wrong):,} amounts do not have the decimals of their currency")
    return rows.with_columns(
        pl.col("currency_paid", "currency_received").cast(pl.Enum(list(digits))),
        pl.col("payment_format").cast(pl.Enum(vocabulary.payment_formats)),
    )


def _fingerprinted(rows: pl.DataFrame) -> pl.DataFrame:
    """Add the hash of what each row says, without its class."""
    said = rows.select(pl.concat_str(_COLUMNS[:-1], separator="\x1f")).to_series()
    return rows.with_columns(fingerprint=pl.Series(fingerprints(said)))


def _in_order(rows: pl.DataFrame) -> pl.DataFrame:
    # Two rows that say the same can still differ in their class. Then the last bit of their hash decides
    # which one goes first: it is always the same one, and its position does not give it away.
    coin = pl.col("laundering") ^ (pl.col("fingerprint") % 2 == 1)
    return _fingerprinted(rows).sort("minute", "fingerprint", coin)


def _position() -> pl.Expr:
    return pl.int_range(pl.len(), dtype=pl.Int64)


def _numbered(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Replace each account by its position in the list of the ones that operate, sorted by bank and number.

    Numbering them as they appear would copy the order of the original file.
    """
    ends = ("payer", "payee")
    found = pl.concat(rows.select(bank=f"{end}_bank", number=f"{end}_number") for end in ends)
    names = found.unique().sort("bank", "number")
    for end in ends:
        rows = rows.join(
            names.with_columns(_position().alias(end)),
            left_on=[f"{end}_bank", f"{end}_number"],
            right_on=["bank", "number"],
            how="left",
            maintain_order="left",
        )
    return rows, names


def _with_owner(names: pl.DataFrame, accounts: Path) -> pl.DataFrame:
    """Add the holder of each account, which only the evaluation reads."""
    types = {"Bank ID": pl.Int64, "Account Number": pl.String, "Entity ID": pl.String}
    holders = pl.read_csv(accounts, columns=list(types), schema_overrides=types)
    found = names.join(
        holders,
        left_on=["bank", "number"],
        right_on=["Bank ID", "Account Number"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    if found["Entity ID"].null_count():
        raise DataError(f"{found['Entity ID'].null_count():,} accounts have no holder in {accounts.name}")
    return found.select("bank", "number", owner=pl.col("Entity ID").rank("dense").cast(pl.Int64) - 1)


def _attempts(path: Path) -> pl.DataFrame:
    """Read the rows of every attempt, written as the operations are, with its number and its shape."""
    lines: list[str] = []
    numbers: list[int] = []
    kinds: list[str] = []
    inside = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(_BEGIN):
            kinds.append(line.removeprefix(_BEGIN).partition(":")[0].strip().lower().replace("-", "_"))
            inside = True
        elif line.startswith(_END):
            inside = False
        elif line:
            if not inside:
                raise DataError(f"{path.name} has operations outside of an attempt")
            lines.append(line)
            numbers.append(len(kinds) - 1)
    rows = _parse(BytesIO("\n".join(lines).encode()))
    return rows.with_columns(
        attempt=pl.Series(numbers, dtype=pl.Int64), kind=pl.Series([kinds[number] for number in numbers])
    )
