"""The same subgraphs as the sampler of PyG, which nothing in the package uses."""

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from pyg_lib.sampler import neighbor_sample  # pyright: ignore[reportMissingTypeStubs]

from graphsentinel.contracts.events import EventLog
from graphsentinel.graph.trees import TemporalIndex
from tests.support.worlds import some_targets, tangled_log
from tests.unit.graph import tiny

type Links = set[tuple[int, int, int]]  # hop, root and event


def by_pyg(log: EventLog, roots: list[tuple[int, int]], fanouts: list[int]) -> Links:
    edge = np.flatnonzero(~log.self_transfer)
    own = np.concatenate([log.payer[edge], log.payee[edge]])
    other, event = np.concatenate([log.payee[edge], log.payer[edge]]), np.concatenate([edge, edge])
    order = np.lexsort((log.time[event], own))
    event, start = event[order], np.searchsorted(own[order], np.arange(log.accounts + 1))
    accounts, cuts = (torch.tensor(values) for values in zip(*roots, strict=True))
    _, copy, node, link, _, by_hop = neighbor_sample(
        torch.as_tensor(start),
        torch.as_tensor(other[order]),
        accounts,
        fanouts,
        edge_time=torch.as_tensor(log.time[event]),
        seed_time=cuts - 1,  # it also takes what happens at the very instant of the root
        csc=True,
        disjoint=True,
        temporal_strategy="last",
    )
    assert link is not None
    hop = np.repeat(np.arange(len(fanouts)), by_hop).tolist()
    root = node[copy, 0].numpy().tolist()
    return set(zip(hop, root, event[link.numpy()].tolist(), strict=True))


def by_index(log: EventLog, roots: list[tuple[int, int]], fanouts: list[int]) -> Links:
    accounts, cuts = (torch.tensor(values) for values in zip(*roots, strict=True))
    tree = TemporalIndex(log).tree(accounts, cuts, fanouts)
    parents = [int(parent) for parent in tree.parent]
    hop, root = [0] * len(roots), list(range(len(roots)))
    for parent in parents:  # a copy comes always after the one that it hangs from
        hop.append(hop[parent] + 1)
        root.append(root[parent])
    events = tree.event.numpy().tolist()
    return {(hop[one], root[one], event) for one, event in zip(parents, events, strict=True)}


@given(
    tiny.tiny_logs(ties=False),
    st.lists(st.tuples(st.integers(0, 5), st.integers(0, 35)), min_size=1, max_size=5),
    st.lists(st.integers(1, 4), min_size=1, max_size=2),
)
def test_without_ties_the_subgraphs_are_those_of_pyg(
    log: EventLog, roots: list[tuple[int, int]], fanouts: list[int]
) -> None:
    """PyG visits each account once for each root, and here it has a copy for each visit: hence the sets."""
    roots = [(account, int(log.time[0]) + after) for account, after in roots]
    assert by_index(log, roots, fanouts) == by_pyg(log, roots, fanouts)


@pytest.mark.parametrize("accounts", [60, 400])
def test_in_a_larger_log_too(accounts: int) -> None:
    log = tangled_log(1, accounts=accounts)
    minute = np.arange(len(log), dtype=np.int64)  # every event at a minute of its own
    spread = EventLog(
        minute, log.payer, log.payee, log.usd_cents, log.currency_paid, log.currency_received,
        log.payment_format, log.labels, log.accounts, log.vocabulary,
    )  # fmt: skip
    targets = some_targets(spread, 0, 200)
    roots = list(zip(spread.payer[targets].tolist(), minute[targets].tolist(), strict=True))
    found = by_index(spread, roots, [10, 5])
    assert found == by_pyg(spread, roots, [10, 5])
    assert len(found) > 5000
