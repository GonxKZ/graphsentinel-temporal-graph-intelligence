"""The neighbourhood that a network reads: the same from the index as from the stored history."""

from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Timing
from graphsentinel.graph.columns import DAY
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.graph.trees import EventTree, Pick, TemporalIndex, tree_from_view
from tests.support.worlds import TIMINGS, beyond, some_targets, tangled_log
from tests.unit.graph import tiny

ROOTS = st.lists(st.integers(0, 5), min_size=1, max_size=4)
FANOUTS = st.lists(st.integers(1, 4), min_size=1, max_size=3)


def same(first: EventTree, second: EventTree) -> bool:
    names = [field.name for field in fields(EventTree) if field.name != "roots"]
    pairs = ((getattr(first, name), getattr(second, name)) for name in names)
    return first.roots == second.roots and all(torch.equal(one, other) for one, other in pairs)


def ends(log: EventLog, targets: Ints) -> Ints:
    return np.stack([log.payer[targets], log.payee[targets]], axis=1)


def busiest(log: EventLog) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the account with most events, and an instant from which all of them are visible."""
    account = np.bincount(np.concatenate([log.payer, log.payee])).argmax()
    return torch.tensor([int(account)]), torch.tensor([int(log.time[-1]) + 1])


def by_hand(log: EventLog, account: int, cut: int) -> list[int]:
    """Read the whole log for what an account may be asked about, the latest first."""
    ends = zip(log.time.tolist(), log.payer.tolist(), log.payee.tolist(), strict=True)
    seen = (minute < cut and payer != payee and account in (payer, payee) for minute, payer, payee in ends)
    return [event for event, visible in enumerate(seen) if visible][::-1]


@given(tiny.tiny_logs(), ROOTS, FANOUTS, st.integers(-2, 80))
def test_a_small_tree_equals_the_reference(
    log: EventLog, accounts: list[int], fanouts: list[int], after: int
) -> None:
    cut = int(log.time[0]) + after
    tree = TemporalIndex(log).tree(torch.tensor(accounts), torch.full((len(accounts),), cut), fanouts)
    assert same(tree, tree_from_view(accounts, AccountIndex.build(log).view(cut), fanouts))


@given(tiny.tiny_logs(), st.lists(st.tuples(st.integers(0, 5), st.integers(0, 35)), min_size=1), FANOUTS)
def test_with_ties_a_tree_holds_the_events_chosen_by_hand(
    log: EventLog, roots: list[tuple[int, int]], fanouts: list[int]
) -> None:
    """Each root looks up to its own cut, and so does everything below it."""
    copies = [(account, int(log.time[0]) + after) for account, after in roots]
    accounts, cuts = (torch.tensor(values) for values in zip(*copies, strict=True))
    tree = TemporalIndex(log).tree(accounts, cuts, fanouts)
    front, links = list(range(len(roots))), list[tuple[int, int, bool, int]]()
    for fanout in fanouts:
        below: list[int] = []
        for parent in front:
            account, cut = copies[parent]
            for event in by_hand(log, account, cut)[:fanout]:
                other = int(log.payer[event] + log.payee[event]) - account
                links.append((parent, event, bool(log.payer[event] == account), cut - int(log.time[event])))
                below.append(len(copies))
                copies.append((other, cut))
        front = below
    found = (values.numpy().tolist() for values in (tree.parent, tree.event, tree.outgoing, tree.age))
    assert list(zip(*found, strict=True)) == links
    assert tree.account.numpy().tolist() == [account for account, _ in copies]


@pytest.mark.parametrize("name", TIMINGS)
@pytest.mark.parametrize("fanouts", [(20, 10), (3, 2), (5,)])
@pytest.mark.parametrize("accounts", [60, 400])
def test_the_index_and_the_view_give_the_same_tree(
    name: str, fanouts: tuple[int, ...], accounts: int
) -> None:
    log = tangled_log(accounts, accounts=accounts)
    targets, view, index = some_targets(log, 0, 40), AccountIndex.build(log).view, TemporalIndex(log)
    cuts = TIMINGS[name].cuts(log.time[targets])
    links = 0
    for pair, cut in zip(ends(log, targets).tolist(), cuts.tolist(), strict=True):
        tree = index.tree(torch.tensor(pair), torch.tensor([cut, cut]), fanouts)
        assert same(tree, tree_from_view(pair, view(cut), fanouts))
        assert (tree.age > 0).all()
        links += len(tree.parent)
    assert links > 2 * len(targets)


def test_many_trees_at_once_are_the_same_as_one_by_one() -> None:
    log = tangled_log(1)
    targets, index = some_targets(log, 0, 100), TemporalIndex(log)
    accounts = torch.as_tensor(ends(log, targets).flatten())
    cut = torch.as_tensor(log.time[targets]).repeat_interleave(2)
    alone = [index.tree(accounts[[i]], cut[[i]], (4, 3)).event for i in range(len(accounts))]
    assert torch.equal(index.tree(accounts, cut, (4, 3)).event.sort()[0], torch.cat(alone).sort()[0])


@pytest.mark.parametrize("pick", ["latest", "uniform"])
@pytest.mark.parametrize("name", TIMINGS)
def test_nothing_from_the_cut_onwards_moves_a_tree(name: str, pick: Pick) -> None:
    log, timing = tangled_log(2), TIMINGS[name]
    for target in some_targets(log, 1, 25).tolist():
        accounts = torch.as_tensor(ends(log, np.array([target]))[0])
        cut = torch.as_tensor(timing.cuts(log.time[[target, target]]))
        other = beyond(log, timing, target)
        assert isinstance(other, EventLog)
        # At close the target is in the past, and the index does not leave it out: both see it.
        trees = [
            TemporalIndex(seen).tree(accounts, cut, (5, 5), pick, torch.Generator().manual_seed(0))
            for seen in (log, other)
        ]
        assert same(*trees)


def test_a_daily_snapshot_holds_nothing_of_the_open_day() -> None:
    log, targets, timing = tangled_log(5), some_targets(tangled_log(5), 3, 200), Timing(snapshot=DAY)
    accounts, index = torch.as_tensor(ends(log, targets).flatten()), TemporalIndex(log)
    today = torch.as_tensor(log.time[targets] // DAY * DAY).repeat_interleave(2)
    for cuts, some in ((log.time[targets], True), (timing.cuts(log.time[targets]), False)):
        tree = index.tree(accounts, torch.as_tensor(cuts).repeat_interleave(2), (20,))
        in_the_open_day = torch.as_tensor(log.time)[tree.event] >= today[tree.parent]
        assert bool(in_the_open_day.any()) is some
        assert len(tree.event) > len(targets)


def test_a_log_without_events_gives_trees_without_links() -> None:
    log = tangled_log(0)
    tree = TemporalIndex(log.before(0)).tree(torch.tensor([3, 1]), torch.tensor([5, 9]), (4, 2))
    assert same(tree, tree_from_view([3, 1], AccountIndex.build(log.before(0)).view(9), (4, 2)))
    assert len(tree.parent) == 0


@pytest.mark.parametrize("pick", ["latest", "uniform"])
def test_the_events_of_an_account_come_from_the_latest_backwards(pick: Pick) -> None:
    log = tangled_log(3)
    account, end = busiest(log)
    tree = TemporalIndex(log).tree(account.expand(50), end.expand(50), (10,), pick)
    events = tree.event.reshape(50, 10)
    assert (events[:, 1:] < events[:, :-1]).all()


@given(st.integers(1, 40), st.integers(1, 12), st.integers(0, 2**32))
def test_a_sample_is_the_one_that_its_formula_says(visible: int, limit: int, seed: int) -> None:
    """One number in [0, 1) decides the whole sample: places floor((j + u) n / k), from the latest."""
    index, cut = TemporalIndex(star(visible)), torch.tensor([visible + 5])
    tree, again = (
        index.tree(torch.tensor([0]), cut, (limit,), "uniform", torch.Generator().manual_seed(seed))
        for _ in range(2)
    )
    assert same(tree, again)
    u = torch.rand(1, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)).item()
    places = [int((j + u) * visible / limit) for j in range(limit)] if visible > limit else range(visible)
    events = tree.event.numpy().tolist()
    assert events == [visible - 1 - place for place in places]
    assert len(set(events)) == min(visible, limit)


def star(events: int) -> EventLog:
    """One account pays to another one every minute, and once more later."""
    log = tangled_log(0).before(0)
    ones = np.ones(events + 1, dtype=np.int64)
    time = np.append(np.arange(events), events + 5)
    known = Labels.from_optional([None] * len(time), time)
    return replace(
        log, time=time, payer=0 * ones, payee=ones, usd_cents=ones, currency_paid=ones,
        currency_received=ones, payment_format=ones, labels=known,
    )  # fmt: skip


def test_a_sample_takes_each_visible_event_with_the_same_probability() -> None:
    log = tangled_log(3)
    account, end = busiest(log)
    index, repeats, limit = TemporalIndex(log), 20_000, 10
    everything = index.tree(account, end, (len(log),)).event
    sample = index.tree(
        account.expand(repeats), end.expand(repeats), (limit,), "uniform", torch.Generator().manual_seed(0)
    )
    assert len(sample.event) == repeats * limit
    share = torch.bincount(sample.event, minlength=len(log))[everything] / repeats
    torch.testing.assert_close(share, torch.full_like(share, limit / len(everything)), rtol=0, atol=0.02)
    drawn = sample.parent * len(log) + sample.event
    assert len(set(drawn.numpy().tolist())) == len(drawn)  # never twice in the same draw


def test_the_largest_draw_never_reaches_what_is_not_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    log = tangled_log(3)
    account, _ = busiest(log)
    cut = torch.tensor([int(np.median(log.time))])

    def almost_one(*size: int, **_: object) -> torch.Tensor:
        return torch.full(size, 1 - 2**-53, dtype=torch.float64)

    monkeypatch.setattr(torch, "rand", almost_one)
    tree = TemporalIndex(log).tree(account, cut, (10,), "uniform")
    assert (tree.age > 0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("pick", ["latest", "uniform"])
def test_the_graphics_card_gives_the_same_trees(pick: Pick, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each device draws numbers of its own, so here both take those of the processor."""
    rand = torch.rand

    def drawn_by_the_processor(*size: int, device: torch.device, **others: Any) -> torch.Tensor:
        return rand(*size, **others).to(device)

    monkeypatch.setattr(torch, "rand", drawn_by_the_processor)
    log, targets = tangled_log(4), some_targets(tangled_log(4), 0, 1000)
    accounts = torch.as_tensor(ends(log, targets).flatten())
    cuts = torch.as_tensor(log.time[targets]).repeat_interleave(2)
    one, other = (
        TemporalIndex(log, device).tree(
            accounts.to(device), cuts.to(device), (20, 10), pick, torch.Generator().manual_seed(0)
        )
        for device in ("cpu", "cuda")
    )
    assert other.account.is_cuda
    assert len(one.parent) > 10_000
    assert same(
        one, EventTree(other.roots, *(getattr(other, field.name).cpu() for field in fields(other)[1:]))
    )
