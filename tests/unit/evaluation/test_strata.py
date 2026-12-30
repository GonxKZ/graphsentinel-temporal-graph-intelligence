"""Ways of splitting the targets, with cases small enough to be read."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.components import DATASETS
from graphsentinel.contracts.datasets import LoadOptions, World
from graphsentinel.contracts.events import Attempts, Currency, EventLog, Truth, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Period
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.evaluation.blocks import blocks, span, stretches
from graphsentinel.evaluation.controls.held_out_accounts import held_out
from graphsentinel.evaluation.strata import STRATA, Scene

DAY = 1440


def log_of(*rows: tuple[int, int, int, int]) -> EventLog:
    """Build a log from minute, payer, payee and payment format."""
    minute, payer, payee, form = (np.array(column, dtype=np.int64) for column in zip(*rows, strict=True))
    ones = np.ones(len(rows), dtype=np.int64)
    return EventLog(
        time=minute,
        payer=payer,
        payee=payee,
        usd_cents=ones,
        currency_paid=ones,
        currency_received=ones,
        payment_format=form,
        labels=Labels.from_optional([False] * len(rows), minute),
        accounts=20,
        vocabulary=Vocabulary(
            currencies=(Currency(name="US Dollar", minor_units=100, usd_cents=1),),
            payment_formats=("Wire", "ACH"),
        ),
    )


def scene(world: World, start: int, truth: Truth | None = None) -> Scene:
    end = int(world.time[-1]) + 1
    period = Period(train_start=start - 1, train_end=start, score_start=start, score_end=end)
    return Scene(period, start, truth)


def split(name: str, world: World, start: int, truth: Truth | None = None) -> list[str]:
    stratum, targets = STRATA.load(name), world.between(start, int(world.time[-1]) + 1)
    return [stratum.groups[place] for place in stratum.split(world, targets, scene(world, start, truth))]


GRAPH = TransactionGraph(
    time=np.array([1, 1, 2, 2, 2, 2]),
    columns=np.zeros((6, 1), dtype=np.float32),
    names=("c",),
    spent=np.array([0, 2, 2, 3, 3]),
    spender=np.array([1, 3, 4, 4, 5]),
    labels=Labels.from_optional([True, None, True, False, None, True], np.array([1, 1, 2, 2, 2, 2])),
)


def test_neighbours_count_both_ends() -> None:
    assert split("neighbours", GRAPH, 1) == ["1-2", "1-2", "1-2", "3-9", "1-2", "1-2"]
    alone = replace(GRAPH, spent=np.empty(0, np.int64), spender=np.empty(0, np.int64))
    assert set(split("neighbours", alone, 1)) == {"0"}


def test_a_transaction_that_spends_two_outputs_of_another_has_one_neighbour() -> None:
    # Every edge is there twice, and once more with its ends exchanged. Nobody is a neighbour of itself.
    spent, spender = GRAPH.spent, GRAPH.spender
    more = replace(
        GRAPH,
        spent=np.concatenate([spent, spent, spender, [5]]),
        spender=np.concatenate([spender, spender, spent, [5]]),
    )
    assert split("neighbours", more, 1) == split("neighbours", GRAPH, 1)


def test_who_spends_from_a_known_illicit_transaction() -> None:
    # 1 spends from 0, 3 and 4 spend from 2, and both are illicit. 5 spends from 3, which is licit.
    assert split("spent_illicit", GRAPH, 1) == ["no", "yes", "no", "yes", "yes", "no"]
    hidden = GRAPH.with_labels(GRAPH.labels.hide(np.arange(6) == 2))
    assert split("spent_illicit", hidden, 2) == ["no", "no", "no", "no"]


def test_payment_formats_are_ach_and_the_rest() -> None:
    log = log_of((0, 1, 2, 1), (1, 1, 2, 2), (2, 1, 2, 0))
    assert split("payment_format", log, 0) == ["other", "ACH", "other"]
    foreign = replace(log, vocabulary=log.vocabulary.model_copy(update={"payment_formats": ("W", "X")}))
    assert set(split("payment_format", foreign, 0)) == {"other"}


def test_the_degree_counts_earlier_operations_of_the_busiest_account() -> None:
    rows = [(minute, 1, 2, 1) for minute in range(12)]
    log = log_of(*rows, (12, 1, 3, 1), (12, 4, 1, 1), (13, 5, 6, 1), (14, 4, 6, 1))
    assert split("degree", log, 0) == ["0", *["1-9"] * 9, *["10-99"] * 4, "0", "1-9"]


def test_an_account_is_new_if_it_never_appeared_while_learning() -> None:
    apart = np.flatnonzero(held_out(np.arange(20))).tolist()
    a, b, c, d = [account for account in range(20) if account not in apart][:4]
    log = log_of((0, a, b, 1), (5, a, b, 1), (6, b, c, 1), (7, c, d, 1), (8, apart[0], a, 1), (9, b, a, 1))
    assert split("new_account", log, 5) == ["seen", "new", "new", "held_out", "seen"]


def test_attempts_are_named_by_their_shape_however_it_is_written() -> None:
    log = log_of(*((minute, 1, 2, 1) for minute in range(5)))
    truth = Truth(
        Attempts(np.array([1, 2, 3]), np.array([0, 1, 2]), ("FAN-OUT", "gather_scatter", "Something else")),
        np.arange(20),
    )
    assert split("attempt", log, 0, truth) == ["none", "fan_out", "gather_scatter", "other", "none"]
    with pytest.raises(ValueError, match="whole schemes"):
        split("attempt", log, 0)


def test_each_step_and_each_day_is_a_stretch() -> None:
    assert split("stretch", GRAPH, 1) == ["1", "1", "2", "2", "2", "2"]
    assert split("stretch", GRAPH, 2) == ["1"] * 4
    log = log_of((0, 1, 2, 1), (DAY - 1, 1, 2, 1), (DAY, 1, 2, 1), (3 * DAY, 1, 2, 1))
    assert split("stretch", log, 0) == ["1", "1", "2", "4"]
    assert stretches(log, np.arange(4)).tolist() == [0, 0, 1, 3]
    assert split("stretch", log_of((0, 1, 2, 1), (30 * DAY, 1, 2, 1)), 0) == ["1", "31"]
    with pytest.raises(ValueError, match="more than 31"):
        split("stretch", log_of((0, 1, 2, 1), (31 * DAY, 1, 2, 1)), 0)


def test_a_window_is_told_by_its_steps_or_by_its_dates() -> None:
    def told(world: type[World], start: int, end: int) -> str:
        return span(world, Period(train_start=0, train_end=start, score_start=start, score_end=end))

    assert told(TransactionGraph, 5, 6) == "step 5"
    assert told(TransactionGraph, 5, 7) == "steps 5 to 6"
    assert told(EventLog, 19_680 * DAY, 19_681 * DAY) == "2023-11-19"
    assert told(EventLog, 19_680 * DAY, 19_682 * DAY) == "2023-11-19 to 2023-11-20"


def test_a_block_is_a_step_or_else_a_scheme_or_the_account_that_pays() -> None:
    assert blocks(GRAPH, np.arange(6), None).tolist() == [1, 1, 2, 2, 2, 2]
    log = log_of((0, 1, 2, 1), (1, 3, 2, 1), (2, 1, 5, 1), (3, 3, 4, 1), (4, 1, 4, 1))
    truth = Truth(Attempts(np.array([1, 2]), np.array([0, 0]), ("cycle",)), np.arange(20))
    together = blocks(log, np.arange(5), truth)
    assert together[1] == together[2]
    assert together[0] == together[4]
    assert len({together[0], together[1], together[3]}) == 3
    np.testing.assert_array_equal(np.unique(blocks(log, np.arange(5), None)), [1, 3])


@pytest.mark.parametrize("name", STRATA.names())
def test_every_split_gives_a_group_to_every_target(name: str) -> None:
    stratum = STRATA.load(name)
    sources = [source for source in map(DATASETS.load, DATASETS.names()) if source.synthetic]
    readable = [source for source in sources if stratum.world in {None, source.world}]
    assert readable, "a new kind of data needs a synthetic data set to be tested"
    for source in readable:
        world, period = source.load(LoadOptions(Path())), source.validation[0]
        targets = world.between(period.score_start, period.score_end)
        truth = source.truth(Path()) if source.truth else None
        place = stratum.split(world, targets, Scene(period, period.score_start, truth))
        assert place.shape == targets.shape
        assert 0 <= place.min() <= place.max() < len(stratum.groups)
