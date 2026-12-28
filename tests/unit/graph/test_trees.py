"""The neighbourhood that a network reads: the same from the index as from the stored history."""

from dataclasses import fields

import numpy as np
import pytest
import torch

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.graph.trees import EventTree, Pick, TemporalIndex, tree_from_view
from tests.support.worlds import TIMINGS, beyond, some_targets, tangled_log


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
