"""The operations of AMLworld come out in an order and with codes that do not give the answer away."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.contracts.events import Currency, EventLog, Operation, RawOperations, Vocabulary
from graphsentinel.contracts.labels import NEVER
from graphsentinel.data import DataError, ibm
from tests.unit.data.invented import HEADER, Bank, bank

NAME: Final = "ibm_invented"
FIRST: Final = 27_699_840  # 1 September 2022, 00:00 UTC, in minutes since 1970
DAY: Final = 1440
FEW: Final = Vocabulary(
    currencies=(
        Currency(name="Bitcoin", minor_units=1_000_000, usd_cents=1.25),
        Currency(name="Euro", minor_units=100, usd_cents=2.0),
        Currency(name="US Dollar", minor_units=100, usd_cents=1.0),
    ),
    payment_formats=("Cash", "Wire"),
)
BY_HAND: Final = Bank(
    operations=(
        "2022/09/06 23:59,0003,C00000001,0010,A00000001,1.50,US Dollar,1.50,US Dollar,Cash,0",
        "2022/09/07 00:00,0003,C00000002,0003,C00000001,1.00,US Dollar,1.00,US Dollar,Cash,1",
        "2022/09/05 12:00,0010,A00000001,0010,A00000001,0.03,Euro,0.03,Euro,Wire,1",
        "2022/09/01 00:01,0020,B00000001,0010,A00000001,10000.00,US Dollar,5000.00,Euro,Wire,0",
        "2022/09/02 00:01,0010,A00000001,0020,B00000001,0.800000,Bitcoin,10000.00,US Dollar,Cash,0",
    ),
    accounts=(
        "First Bank,10,A00000001,800000001,Person 1",
        "Second Bank,20,B00000001,800000002,Person 2",
        "Third Bank,3,C00000001,800000002,Person 2",
        "Third Bank,3,C00000002,800000003,Person 3",
        "Third Bank,3,C00000003,800000004,Nobody uses it",
    ),
    attempts=(
        "BEGIN LAUNDERING ATTEMPT - STACK",
        "2022/09/07 00:00,0003,C00000002,0003,C00000001,1.00,US Dollar,1.00,US Dollar,Cash,1",
        "END LAUNDERING ATTEMPT - STACK",
        "",
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out",
        "2022/09/05 12:00,0010,A00000001,0010,A00000001,0.03,Euro,0.03,Euro,Wire,1",
        "END LAUNDERING ATTEMPT - FAN-OUT",
        "",
    ),
)

type Prepare = Callable[..., Path]


@pytest.fixture
def prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Prepare:
    """Convert invented files as if the catalogue described them, and return the folder of the tables."""
    times = iter(range(100))

    def run(files: Bank, vocabulary: Vocabulary = FEW, *, days: int = 6, exact: bool = True) -> Path:
        folder = tmp_path / str(next(times))
        invented = files.publish(folder / "downloads", vocabulary, name=NAME, days=days, exact=exact)
        monkeypatch.setattr(ibm, "catalogue", lambda: invented)
        ibm.prepare(NAME, folder / "downloads", folder / "tables")
        return folder / "tables"

    return run


def _load(tables: Path) -> EventLog:
    return ibm.load(NAME, LoadOptions(tables))


def test_what_was_written_by_hand_comes_out_in_order_and_in_cents(prepare: Prepare) -> None:
    log = _load(prepare(BY_HAND))
    assert log.time.tolist() == [
        FIRST + 1,
        FIRST + DAY + 1,
        FIRST + 4 * DAY + 720,
        FIRST + 5 * DAY + 1439,
    ]
    # Accounts by bank and number: (3, C…1), (10, A…1), (20, B…1). C…2 only operates after the end.
    assert log.accounts == 3
    assert log.payer.tolist() == [2, 1, 1, 0]
    assert log.payee.tolist() == [1, 2, 1, 1]
    assert log.usd_cents.tolist() == [1_000_000, 1_000_000, 6, 150]  # of what is paid, not of what arrives
    assert [log.vocabulary.currencies[int(code) - 1].name for code in log.currency_paid] == [
        "Euro",
        "US Dollar",
        "Euro",
        "US Dollar",
    ]
    assert [log.vocabulary.currencies[int(code) - 1].name for code in log.currency_received] == [
        "US Dollar",
        "Bitcoin",
        "Euro",
        "US Dollar",
    ]
    assert [log.vocabulary.payment_formats[int(code) - 1] for code in log.payment_format] == [
        "Wire",
        "Cash",
        "Wire",
        "Cash",
    ]
    everything = np.arange(4)
    assert log.labels.select(everything)[1].tolist() == [False, False, True, False]
    # A class is known at the very instant of its operation. Whoever trains subtracts the delay.
    assert [int(log.labels.known(minute).sum()) for minute in log.time] == [0, 1, 2, 3]


def test_the_truth_names_the_holders_and_what_is_left_of_each_attempt(prepare: Prepare) -> None:
    truth = ibm.truth(NAME, prepare(BY_HAND))
    assert truth.owner.tolist() == [1, 0, 1]  # one person has the accounts of two banks
    assert truth.attempts.kind == ("fan_out",)  # nothing of the other one happened before the end
    assert truth.attempts.event.tolist() == [2]
    assert truth.attempts.attempt.tolist() == [0]


def test_two_attempts_can_have_an_operation_that_says_the_same(prepare: Prepare) -> None:
    crime = BY_HAND.operations[2]
    again = ("BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 1 hops", crime, "END LAUNDERING ATTEMPT - CYCLE")
    files = replace(BY_HAND, operations=(crime, *BY_HAND.operations), attempts=(*BY_HAND.attempts, *again))
    attempts = ibm.truth(NAME, prepare(files)).attempts
    assert attempts.kind == ("fan_out", "cycle")
    assert (attempts.event.tolist(), attempts.attempt.tolist()) == ([2, 3], [0, 1])


def test_the_operations_of_an_attempt_come_together(prepare: Prepare) -> None:
    one, two, three, four = (
        f"2022/09/03 00:0{i},0010,A00000001,0020,B00000001,1.00,Euro,1.00,Euro,Wire,1" for i in range(4)
    )
    attempts = (
        *("BEGIN LAUNDERING ATTEMPT - CYCLE", four, one, "END LAUNDERING ATTEMPT - CYCLE"),
        *("BEGIN LAUNDERING ATTEMPT - STACK", three, two, "END LAUNDERING ATTEMPT - STACK"),
    )
    files = replace(BY_HAND, operations=(*BY_HAND.operations, one, two, three, four), attempts=attempts)
    found = ibm.truth(NAME, prepare(files)).attempts
    assert (found.attempt.tolist(), found.event.tolist()) == ([0, 0, 1, 1], [2, 5, 3, 4])


def test_what_is_set_aside_is_counted(prepare: Prepare) -> None:
    counts = ibm.tables.manifest(prepare(BY_HAND) / NAME).counts
    assert counts == {
        "operations": 4,
        "accounts": 3,
        "attempts": 1,
        "operations set aside": 1,
        "attempts set aside": 1,
    }


def _rows(batch: RawOperations) -> list[tuple[Any, ...]]:
    return list(zip(*(getattr(batch, field.name) for field in fields(batch)), strict=True))


def test_the_raw_rows_keep_their_original_names_and_units(prepare: Prepare) -> None:
    (batch,) = ibm.raw(NAME, prepare(BY_HAND), FIRST + 2 * DAY)
    one, other = (20, "B00000001"), (10, "A00000001")
    first = (FIRST + 1, *one, *other, 500_000, "Euro", 1_000_000, "US Dollar", "Wire")
    second = (FIRST + DAY + 1, *other, *one, 1_000_000, "US Dollar", 800_000, "Bitcoin", "Cash")
    assert _rows(batch) == [("ibm_invented-000000000", *first), ("ibm_invented-000000001", *second)]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_order_of_the_original_files_changes_nothing(seed: int, prepare: Prepare) -> None:
    files = bank(seed, FEW)
    converted = [
        prepare(one, days=10, exact=False) / NAME
        for one in (files, files.shuffled(seed), files.shuffled(seed + 9))
    ]
    for name in ("operations.parquet", "accounts.parquet", "attempts.parquet"):
        first, *others = ((folder / name).read_bytes() for folder in converted)
        assert others == [first, first]


def test_the_operations_of_a_minute_go_by_the_hash_of_what_they_say(prepare: Prepare) -> None:
    # An operation is named by its position. If the hash, or the text that is hashed, were another one, all of
    # them would change their names, and `Manifest.version` would have to be raised. These orders come from
    # the definition in ADR 0004 and `hashlib`.
    ends = "0010,A00000001,0020,B00000001"
    at_once = [
        f"2022/09/03 00:00,{ends},0.0{cents},US Dollar,0.0{cents},US Dollar,Cash,{kind}"
        for cents in range(1, 9)
        for kind in (0, 1)
    ]
    log = _load(prepare(replace(BY_HAND, operations=(*BY_HAND.operations, *at_once))))
    minute = log.between(FIRST + 2 * DAY, FIRST + 2 * DAY + 1)
    assert log.usd_cents[minute].tolist() == [1, 1, 3, 3, 2, 2, 6, 6, 5, 5, 7, 7, 4, 4, 8, 8]
    # Of the two that only differ in their class, the last bit of their hash says which one goes first.
    first = log.labels.select(minute)[1][::2]
    assert first.tolist() == [True, True, True, True, True, False, True, True]


def test_the_class_of_an_operation_does_not_move_it(prepare: Prepare) -> None:
    files = bank(5, FEW)
    guilty = replace(files, operations=[f"{line[:-1]}1" for line in files.operations])
    one, other = (
        ibm.tables.read(prepare(each, days=10, exact=False) / NAME, "operations") for each in (files, guilty)
    )
    assert other["laundering"].all()
    assert not one["laundering"].all()
    assert one.drop("laundering").equals(other.drop("laundering"))


def test_two_operations_that_differ_only_in_their_class_do_not_show_it_with_their_order(
    prepare: Prepare,
) -> None:
    twins = [
        f"2022/09/06 {i // 60:02d}:{i % 60:02d},0010,A00000001,0020,B00000001,1.00,Euro,1.00,Euro,Wire,{kind}"
        for i in range(1000)
        for kind in (1, 0)
    ]
    log = _load(prepare(replace(BY_HAND, operations=(*twins, *BY_HAND.operations))))
    pairs = log.between(FIRST + 5 * DAY, FIRST + 5 * DAY + 1000)
    illicit = log.labels.select(pairs)[1].reshape(-1, 2)
    assert (illicit.sum(axis=1) == 1).all()
    assert 0.45 < illicit[:, 0].mean() < 0.55  # half of the times, as if a coin decided it


def test_the_raw_rows_and_the_log_are_the_same_history(
    prepare: Prepare, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The service fills its history with the raw rows, and it has to see what the detector was trained on.
    monkeypatch.setattr(ibm, "BATCH", 400)
    tables = prepare(bank(4, FEW), days=10, exact=False)
    log, batches = _load(tables), list(ibm.raw(NAME, tables, NEVER))
    assert [len(batch.tx_id) for batch in batches[:-1]] == [400] * (len(log) // 400)
    rows = [row for batch in batches for row in _rows(batch)]
    assert len({row[0] for row in rows}) == len(log)
    accounts = sorted({(row[i], row[i + 1]) for row in rows for i in (2, 4)})
    number = {account: i for i, account in enumerate(accounts)}
    known = log.vocabulary
    for event, (_, minute, *ends, paid, currency, _, received, how) in enumerate(rows):
        assert log.operation(event) == Operation(
            minute=minute,
            payer=number[ends[0], ends[1]],
            payee=number[ends[2], ends[3]],
            usd_cents=known.usd_cents(paid, currency),
            currency_paid=known.currency(currency),
            currency_received=known.currency(received),
            payment_format=known.payment_format(how),
        )


def test_the_raw_rows_stop_before_the_instant_that_is_asked_for(prepare: Prepare) -> None:
    tables = prepare(BY_HAND)
    for until, expected in ((FIRST, 0), (FIRST + 1, 0), (FIRST + 2, 1), (NEVER, 4)):
        assert sum(len(batch.tx_id) for batch in ibm.raw(NAME, tables, until)) == expected


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("1.50,US Dollar,Cash", "1.500,US Dollar,Cash", "decimals"),  # what is paid
        ("A00000001,1.50", "A00000001,1.5", "decimals"),  # what arrives
        ("0.03,Euro", "-0.03,Euro", "amount_paid"),
        ("0.03,Euro", "3,Euro", "amount_paid"),
        ("0.03,Euro", "0.03,Peseta", "Peseta"),
        ("0.03,Euro,Wire", "0.03,Euro,Barter", "Barter"),
        ("0.03,Euro,Wire,1", "0.03,Euro,Wire,2", "2"),
        ("0.03,Euro,Wire,1", "0.03,Euro,Wire", "laundering"),
        ("2022/09/05 12:00", "2022-09-05 12:00", "2022-09-05"),
        ("2022/09/05 12:00,0010", "2022/09/05 12:00,ten", "ten"),
        ("0010,A00000001,0.03", "0010,,0.03", "payee_number"),
        ("0003,C00000001,0010", "0003,C00000009,0010", "holder"),
        ("5000.00,Euro", "5001.00,Euro", "Euro"),
        ("5000.00,Euro,Wire", "5000.00,Euro,Barter", "Barter"),
        ("5000.00,Euro", "5000.00,Peseta", "Peseta"),
    ],
)
def test_a_file_that_is_not_what_was_expected_is_not_converted(
    before: str, after: str, message: str, prepare: Prepare
) -> None:
    changed = [line.replace(before, after) for line in BY_HAND.operations]
    assert changed != list(BY_HAND.operations)
    with pytest.raises(DataError, match=message):
        prepare(replace(BY_HAND, operations=changed))


@pytest.mark.parametrize(
    ("attempts", "message"),
    [
        ([line.replace("0.03", "0.04") for line in BY_HAND.attempts], "not in operations.csv"),
        ([*BY_HAND.attempts, *BY_HAND.attempts[4:7]], "not in operations.csv"),  # there is only one
        ([*BY_HAND.attempts, BY_HAND.operations[2]], "outside"),
        (BY_HAND.attempts[1:], "outside"),
    ],
)
def test_attempts_that_do_not_fit_the_operations_are_not_converted(
    attempts: Sequence[str], message: str, prepare: Prepare
) -> None:
    with pytest.raises(DataError, match=message):
        prepare(replace(BY_HAND, attempts=attempts))


def test_other_columns_are_not_converted(prepare: Prepare, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tests.unit.data.invented.HEADER", HEADER.replace("Received", "Sent"))
    with pytest.raises(DataError, match=r"operations\.csv .*columns"):
        prepare(BY_HAND)


@pytest.mark.parametrize(
    ("exact", "error", "accepted"),
    [(True, 0, True), (True, 5e-5, False), (False, 5e-5, True), (False, 2e-4, False)],
)
def test_the_rates_have_to_come_out_again(
    exact: bool, error: float, accepted: bool, prepare: Prepare
) -> None:
    # The variant that gave the rates gives exactly those. In another one they may differ by 0.01 %.
    bitcoin, euro, dollar = FEW.currencies
    changed = euro.model_copy(update={"usd_cents": 2.0 * (1 + error)})
    vocabulary = FEW.model_copy(update={"currencies": (bitcoin, changed, dollar)})
    with nullcontext() if accepted else pytest.raises(DataError, match="Euro"):
        prepare(BY_HAND, vocabulary, exact=exact)


def test_the_rates_come_only_from_the_first_four_days(prepare: Prepare) -> None:
    # Two euros for a dollar when the fifth day begins, which is the first one to be scored.
    later = "2022/09/05 00:00,0010,A00000001,0020,B00000001,1000000.00,US Dollar,2000000.00,Euro,Wire,0"
    log = _load(prepare(replace(BY_HAND, operations=(*BY_HAND.operations, later))))
    assert log.usd_cents.max() == 400_000_000


def test_a_rate_is_what_all_the_exchanges_say_together(prepare: Prepare) -> None:
    # A millionth of a bitcoin is worth more than a cent, and the rounding takes a fifth of it.
    least = "2022/09/03 00:00,0010,A00000001,0020,B00000001,0.01,US Dollar,0.000001,Bitcoin,Wire,0"
    bitcoin, *others = FEW.currencies
    rounded = bitcoin.model_copy(update={"usd_cents": 1_000_001 / 800_001})
    vocabulary = FEW.model_copy(update={"currencies": (rounded, *others)})
    assert len(_load(prepare(replace(BY_HAND, operations=(*BY_HAND.operations, least)), vocabulary))) == 5


@pytest.mark.parametrize(
    "more",
    [
        {"payment_formats": ("Cash", "Cheque", "Wire")},
        {"currencies": (*FEW.currencies, Currency(name="Yen", minor_units=100, usd_cents=1.0))},
    ],
    ids=["a payment format", "a currency"],
)
def test_a_catalogue_with_names_that_had_not_appeared_yet_is_refused(
    more: dict[str, Any], prepare: Prepare
) -> None:
    with pytest.raises(DataError, match="of the first four days are"):
        prepare(BY_HAND, FEW.model_copy(update=more))


def test_a_currency_that_is_never_exchanged_for_dollars_has_no_price(prepare: Prepare) -> None:
    yen = Currency(name="Yen", minor_units=100, usd_cents=None)
    vocabulary = FEW.model_copy(update={"currencies": (*FEW.currencies, yen)})
    row = "2022/09/03 00:00,0010,A00000001,0020,B00000001,7.00,Yen,7.00,Yen,Cash,0"
    log = _load(prepare(replace(BY_HAND, operations=(*BY_HAND.operations, row)), vocabulary))
    assert log.usd_cents.tolist() == [1_000_000, 1_000_000, -1, 6, 150]
