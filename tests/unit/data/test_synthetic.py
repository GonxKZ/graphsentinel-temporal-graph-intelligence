"""What the synthetic worlds promise: laundering schemes, a trap in the future and guilt that is inherited."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.components import DATASETS
from graphsentinel.contracts.arrays import Ints
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import (
    DAY,
    SHAPES,
    START,
    SyntheticEvents,
    synthetic_events,
    synthetic_transactions,
)

DATA = synthetic_events(SEED)


def columns(data: SyntheticEvents) -> dict[str, Ints]:
    found = {field.name: getattr(data.log, field.name) for field in fields(data.log)}
    return {name: value for name, value in found.items() if isinstance(value, np.ndarray)}


def test_the_seed_decides_every_operation() -> None:
    again, other = columns(synthetic_events(SEED)), columns(synthetic_events(SEED + 1))
    assert all(np.array_equal(value, again[name]) for name, value in columns(DATA).items())
    assert not np.array_equal(DATA.log.payer[:100], other["payer"][:100])


def test_the_six_shapes_of_laundering_appear() -> None:
    attempts = DATA.truth.attempts
    assert set(attempts.kind) == set(SHAPES)
    assert set(attempts.attempt.tolist()) == set(range(len(attempts.kind)))
    known, illicit = DATA.log.labels.select(np.arange(len(DATA.log)))
    assert set(known[illicit].tolist()) == set(attempts.event.tolist()) & set(known.tolist())


def test_whoever_is_paid_by_laundering_makes_a_tiny_payment_later() -> None:
    log, trap = DATA.log, np.flatnonzero(DATA.trap)
    assert len(trap) == len(DATA.truth.attempts.event)
    assert (log.usd_cents[trap] <= 4).all()  # one smallest unit of the currency
    assert not log.labels.select(trap)[1].any()
    for event in DATA.truth.attempts.event.tolist():
        wait = log.time[trap[log.payer[trap] == log.payee[event]]] - log.time[event]
        assert ((wait >= 1) & (wait <= 30)).any()


def test_the_class_is_unknown_for_whole_accounts() -> None:
    log = DATA.log
    unknown = ~log.labels.known()
    assert 0.2 < unknown.mean() < 0.4
    assert not set(log.payer[unknown].tolist()) & set(log.payer[~unknown].tolist())


def test_some_accounts_appear_halfway() -> None:
    first_day, newest = DATA.log.before(START + DAY), int(0.9 * DATA.log.accounts)
    assert first_day.payer.max() < newest <= DATA.log.payer.max()


def test_the_log_has_ties_and_transfers_from_an_account_to_itself() -> None:
    log = DATA.log
    assert (np.bincount(log.time - START) > 1).sum() > 1000  # minutes with several operations
    assert 0.08 < log.self_transfer.mean() < 0.12


def test_the_raw_rows_give_the_same_operations_as_the_log() -> None:
    source, until = DATASETS.load("synthetic_events"), START + 3 * DAY
    assert source.raw is not None
    words = DATA.log.vocabulary
    rows = [
        (minute, int(payer[1:]), int(payee[1:]), words.usd_cents(paid, currency), words.payment_format(name))
        for batch in source.raw(Path(), until)
        for minute, payer, payee, paid, currency, name in zip(
            batch.minute.tolist(),
            batch.payer_number,
            batch.payee_number,
            batch.amount_paid.tolist(),
            batch.currency_paid,
            batch.payment_format,
            strict=True,
        )
    ]
    log = DATA.log.before(until)
    expected = np.column_stack([log.time, log.payer, log.payee, log.usd_cents, log.payment_format])
    np.testing.assert_array_equal(np.array(rows), expected)


def test_a_transaction_spends_only_from_earlier_ones_of_its_step() -> None:
    graph = synthetic_transactions(1)
    assert (graph.spent < graph.spender).all()
    assert (graph.time[graph.spent] == graph.time[graph.spender]).all()


def test_guilt_is_inherited_along_the_edges() -> None:
    graph = synthetic_transactions(1, steps=60)
    everyone = np.arange(len(graph))
    known, illicit = graph.labels.select(everyone)
    guilty = np.zeros(len(graph), dtype=np.bool_)
    guilty[known[illicit]] = True
    heir = np.zeros(len(graph), dtype=np.bool_)
    heir[graph.spender[guilty[graph.spent]]] = True
    assert illicit[heir[known]].mean() > 2 * illicit[~heir[known]].mean()


@pytest.mark.parametrize("days", [1, 2])
def test_a_world_too_short_for_a_scheme_has_none(days: int) -> None:
    data = synthetic_events(1, accounts=60, events=200, days=days)
    assert len(data.log) == 200
    assert data.truth.attempts.kind == ()
