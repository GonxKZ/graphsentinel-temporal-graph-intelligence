"""Worlds changed on purpose: each control breaks one thing and leaves the rest as it was."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.evaluation.controls import CONTROLS
from graphsentinel.evaluation.controls.held_out_accounts import held_out
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table
from tests.support.worlds import tangled_log

WORLDS: dict[type[World], Callable[[int], World]] = {
    EventLog: tangled_log,
    TransactionGraph: partial(synthetic_transactions, steps=4, size=60),
}


def classes(world: World) -> dict[int, bool]:
    known, illicit = world.labels.select(np.arange(len(world)))
    return dict(zip(known.tolist(), illicit.tolist(), strict=True))


@pytest.mark.parametrize("name", CONTROLS.names())
def test_it_moves_no_position_repeats_itself_and_leaves_the_original_alone(name: str) -> None:
    control = CONTROLS.load(name)
    for kind, make in WORLDS.items():
        if control.world in {None, kind}:
            world, untouched = make(3), make(3)
            changed, again = control.apply(world, 1), control.apply(world, 1)
            np.testing.assert_array_equal(changed.time, world.time)
            assert classes(changed) == classes(again)
            assert classes(world) == classes(untouched)
            assert type(changed) is kind


def test_shuffled_classes_are_the_same_ones_in_other_places() -> None:
    log = tangled_log(3)
    changed = CONTROLS.load("shuffled_labels").apply(log, 0)
    before, after = classes(log), classes(changed)
    assert before.keys() == after.keys()
    assert sum(before.values()) == sum(after.values())
    assert before != after
    assert classes(CONTROLS.load("shuffled_labels").apply(log, 1)) != after


def test_shuffled_edges_keep_the_degree_of_every_transaction_and_its_step() -> None:
    graph = synthetic_transactions(3, steps=5, size=80)
    mixed = np.random.default_rng(0).permutation(len(graph.spent))  # nobody promises that edges are sorted
    graph = TransactionGraph(
        graph.time, graph.columns, graph.names, graph.spent[mixed], graph.spender[mixed], graph.labels
    )
    changed = CONTROLS.load("shuffled_edges").apply(graph, 0)
    for end in ("spent", "spender"):
        np.testing.assert_array_equal(np.bincount(getattr(changed, end)), np.bincount(getattr(graph, end)))
    np.testing.assert_array_equal(graph.time[changed.spent], graph.time[changed.spender])
    kept = set(zip(graph.spent.tolist(), graph.spender.tolist(), strict=True)) & set(
        zip(changed.spent.tolist(), changed.spender.tolist(), strict=True)
    )
    assert len(kept) < len(graph.spent) / 10


def neighbours(graph: TransactionGraph) -> Ints:
    """Count, for each transaction, how many others it is joined with, whoever spends from whom."""
    pairs = {frozenset(pair) for pair in zip(graph.spent.tolist(), graph.spender.tolist(), strict=True)}
    return np.bincount([one for pair in pairs if len(pair) == 2 for one in pair], minlength=len(graph))


@pytest.mark.parametrize("seed", range(5))
def test_shuffled_edges_never_join_a_transaction_with_itself_or_twice_with_another(seed: int) -> None:
    graph = synthetic_transactions(3, steps=5, size=80)
    changed = CONTROLS.load("shuffled_edges").apply(graph, seed)
    np.testing.assert_array_equal(neighbours(changed), neighbours(graph))


@pytest.mark.parametrize(
    ("spent", "spender"),
    [
        ([], []),
        ([0, 1, 2], [3, 3, 3]),  # all of them can only meet the same one
        ([0, 1], [1, 0]),  # whatever is dealt, they meet twice or meet themselves
    ],
)
def test_a_step_with_no_other_way_of_joining_its_edges_is_not_a_problem(
    spent: list[int], spender: list[int]
) -> None:
    step = np.ones(4, dtype=np.int64)
    graph = TransactionGraph(
        time=step,
        columns=np.zeros((4, 1), dtype=np.float32),
        names=("c",),
        spent=np.array(spent, dtype=np.int64),
        spender=np.array(spender, dtype=np.int64),
        labels=Labels.from_optional([None] * 4, step),
    )
    changed = CONTROLS.load("shuffled_edges").apply(graph, 0)
    assert (changed.spent.tolist(), sorted(changed.spender.tolist())) == (spent, sorted(spender))


def without(log: EventLog, gone: Ints) -> tuple[EventLog, Ints]:
    """Delete some events for real, and tell where each of the others went."""
    left = np.setdiff1d(np.arange(len(log)), gone)
    columns = {
        name: getattr(log, name)[left]
        for name in (
            "time",
            "payer",
            "payee",
            "usd_cents",
            "currency_paid",
            "currency_received",
            "payment_format",
        )
    }
    return EventLog(
        **columns, labels=log.labels.take(left), accounts=log.accounts, vocabulary=log.vocabulary
    ), left


def test_a_missing_operation_leaves_the_history_as_if_it_had_been_deleted() -> None:
    log, control = tangled_log(3), CONTROLS.load("missing_history")
    changed = control.apply(log, 0)
    assert control.present is not None
    present = control.present(changed, np.arange(len(log)))
    assert 0.75 < len(present) / len(log) < 0.85
    gone = np.setdiff1d(np.arange(len(log)), present)
    assert not changed.labels.known()[gone].any()  # neither seen nor scored
    deleted, left = without(log, gone)
    np.testing.assert_array_equal(left, present)
    columns, timing = HistoryColumns(), Timing()
    np.testing.assert_array_equal(
        history_table(changed, present, columns, timing.cuts(changed.time[present])),
        history_table(deleted, np.arange(len(deleted)), columns, timing.cuts(deleted.time)),
    )


def test_an_account_that_is_held_out_is_gone_from_what_is_learnt() -> None:
    log = tangled_log(3, accounts=400)
    changed = CONTROLS.load("held_out_accounts").apply(log, 0)
    apart = held_out(np.arange(log.accounts))
    assert apart.any()
    touched = apart[log.payer] | apart[log.payee]
    assert not np.isin(np.concatenate([changed.payer, changed.payee]), np.flatnonzero(apart)).any()
    assert not changed.labels.known()[touched].any()
    np.testing.assert_array_equal(changed.payer[~touched], log.payer[~touched])
    np.testing.assert_array_equal(changed.labels.known()[~touched], log.labels.known()[~touched])


def test_one_account_in_ten_is_held_out() -> None:
    assert held_out(np.arange(100_000)).mean() == pytest.approx(0.1, abs=0.003)


def test_only_one_control_takes_what_is_unknown_for_licit() -> None:
    log = tangled_log(3)
    changed = CONTROLS.load("unknown_as_licit").apply(log, 0)
    before, after = classes(log), classes(changed)
    assert len(after) == len(log) > len(before)
    assert {target: after[target] for target in before} == before
    assert not any(value for target, value in after.items() if target not in before)
    assert not changed.labels.known(int(log.time[-1])).all()  # they are known no sooner than they happen


@pytest.mark.parametrize(
    ("name", "stage"),
    [
        ("held_out_accounts", "training"),
        ("missing_history", "scoring"),
        ("shuffled_edges", "both"),
        ("shuffled_labels", "training"),
        ("unknown_as_licit", "training"),
    ],
)
def test_each_one_acts_where_it_has_to(name: str, stage: str) -> None:
    assert CONTROLS.load(name).stage == stage
