"""How the shape of a graph changes from one stretch of time to the next: a step, a day or an hour."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Period
from graphsentinel.contracts.transactions import TransactionGraph


@dataclass(frozen=True, slots=True)
class Shape:
    """One stretch. Its nodes are accounts or transactions, and its edges join two different ones.

    What a stretch is too small to tell is None, and never zero.
    """

    start: int  # in the unit of the data: a step, or minutes since 1970
    nodes: int
    edges: int
    density: float | None  # share of the pairs of nodes that are joined; each direction is a pair
    degree_median: float  # edges that touch a node, in both directions
    degree_p90: float
    degree_p99: float
    degree_max: int
    new_nodes: float | None  # share of the accounts that had never appeared; a transaction appears only once
    repeated_pairs: float | None  # share of the edges whose pair had already been joined, in that direction
    reciprocity: float | None  # share of the pairs joined that are also joined the other way round
    largest_component: float  # share of the nodes, whatever the direction of the edges
    longest_chain: int | None  # edges that follow one another; None if they go round in circles
    illicit: int  # operations or transactions, of those whose class is known
    illicit_groups: int  # joined to one another without help from the rest
    largest_illicit_group: int
    homophily: float | None  # of transactions joined by an edge, or of operations of the same account
    degree_shift: float | None  # between its degrees and those that whoever scores it learnt from


@dataclass(frozen=True, slots=True)
class _Part:
    """A stretch with its nodes numbered from 0, and what each kind of data measures in its own way."""

    nodes: int
    tail: Ints  # who pays, or what is spent
    head: Ints
    repeated: Mask
    new_nodes: float | None
    longest_chain: int | None
    groups: Ints  # size of each illicit group
    homophily: float | None

    @property
    def degree(self) -> Ints:
        return np.bincount(np.concatenate([self.tail, self.head]), minlength=self.nodes)


def shapes(world: EventLog | TransactionGraph, windows: Sequence[Period], width: int) -> list[Shape]:
    """Measure every stretch of that length with something in it."""
    parts = dict(_of_log(world, width) if isinstance(world, EventLog) else _of_graph(world, width))
    degrees = {start: part.degree for start, part in parts.items()}

    def shift(start: int) -> float | None:
        for window in windows:
            if window.score_start <= start < window.score_end:
                learnt = [degrees[one] for one in parts if window.train_start <= one < window.train_end]
                return _largest_gap(degrees[start], np.concatenate(learnt)) if learnt else None
        return None

    return [_shape(start, part, degrees[start], shift(start)) for start, part in parts.items()]


def homophily(same: float, illicit: float) -> float | None:
    """Return 1 when neighbours are always of the same class, and 0 when only as often as by chance.

    `same` is the share of the pairs that agree, and `illicit` the share of their ends that are illicit.
    With a single class there is no chance to compare with. It is the adjusted homophily of Platonov et al.
    """
    chance = illicit**2 + (1 - illicit) ** 2
    return None if chance == 1 else (same - chance) / (1 - chance)


def _shape(start: int, part: _Part, degree: Ints, shift: float | None) -> Shape:
    nodes, edges = part.nodes, len(part.tail)
    pairs = np.unique(part.tail * nodes + part.head)
    both_ways = np.isin(pairs, part.head * nodes + part.tail)
    median, p90, p99 = np.quantile(degree, [0.5, 0.9, 0.99]).tolist()
    return Shape(
        start=start,
        nodes=nodes,
        edges=edges,
        density=len(pairs) / (nodes * (nodes - 1)) if nodes > 1 else None,
        degree_median=median,
        degree_p90=p90,
        degree_p99=p99,
        degree_max=int(degree.max()),
        new_nodes=part.new_nodes,
        repeated_pairs=float(part.repeated.mean()) if edges else None,
        reciprocity=float(both_ways.mean()) if edges else None,
        largest_component=int(np.bincount(_components(part.tail, part.head, nodes)).max()) / nodes,
        longest_chain=part.longest_chain,
        illicit=int(part.groups.sum()),
        illicit_groups=len(part.groups),
        largest_illicit_group=int(part.groups.max(initial=0)),
        homophily=part.homophily,
        degree_shift=shift,
    )


def _stretches(world: World, width: int) -> Iterator[tuple[int, Ints]]:
    for start in np.unique(world.time // width * width).tolist():
        yield start, world.between(start, start + width)


def _of_log(log: EventLog, width: int) -> Iterator[tuple[int, _Part]]:
    first = np.full(log.accounts, len(log), dtype=np.int64)  # event in which each account appears
    for account in (log.payer, log.payee):
        np.minimum.at(first, account, np.arange(len(log)))
    repeated = _repeated(log.payer * log.accounts + log.payee)
    for start, here in _stretches(log, width):
        ends = np.concatenate([log.payer[here], log.payee[here]])
        accounts, place = np.unique(ends, return_inverse=True)
        payer, payee = place[: len(here)], place[len(here) :]
        edge = payer != payee
        positions, illicit = log.labels.select(here)
        known = positions - here[0]
        bad = known[illicit]
        yield (
            start,
            _Part(
                nodes=len(accounts),
                tail=payer[edge],
                head=payee[edge],
                repeated=repeated[here[edge]],
                new_nodes=float((first[accounts] >= here[0]).mean()),
                longest_chain=_longest_in_time(log.time[here[edge]], payer[edge], payee[edge], len(accounts)),
                groups=_sizes(_components(payer[bad], payee[bad], len(accounts))[payer[bad]]),
                homophily=_homophily_of_accounts(payer[known], payee[known], illicit),
            ),
        )


def _of_graph(graph: TransactionGraph, width: int) -> Iterator[tuple[int, _Part]]:
    # Each step has its transactions together, so in this order it has its edges together too.
    order = np.argsort(graph.spent, kind="stable")
    spent, spender = graph.spent[order], graph.spender[order]
    repeated = _repeated(spent * len(graph) + spender)
    for start, here in _stretches(graph, width):
        inside = slice(*np.searchsorted(spent, [here[0], here[-1] + 1]))
        tail, head = spent[inside] - here[0], spender[inside] - here[0]
        positions, illicit = graph.labels.select(here)
        known, bad = np.zeros(len(here), dtype=np.bool_), np.zeros(len(here), dtype=np.bool_)
        known[positions - here[0]] = True
        bad[positions[illicit] - here[0]] = True
        told, joined = known[tail] & known[head], bad[tail] & bad[head]
        one, other = bad[tail[told]], bad[head[told]]
        share = float(np.concatenate([one, other]).mean()) if told.any() else 0
        yield (
            start,
            _Part(
                nodes=len(here),
                tail=tail,
                head=head,
                repeated=repeated[inside],
                new_nodes=None,
                longest_chain=_longest_path(tail, head, len(here)),
                groups=_sizes(_components(tail[joined], head[joined], len(here))[bad]),
                homophily=homophily(float((one == other).mean()), share) if told.any() else None,
            ),
        )


def _repeated(pair: Ints) -> Mask:
    """Tell which of these pairs had already appeared."""
    repeated = np.ones(len(pair), dtype=np.bool_)
    repeated[np.unique(pair, return_index=True)[1]] = False
    return repeated


def _components(tail: Ints, head: Ints, nodes: int) -> Ints:
    """Name the group of each node, whatever the direction of the edges."""
    joined = sparse.coo_array((np.ones(len(tail), dtype=np.bool_), (tail, head)), shape=(nodes, nodes))
    return np.asarray(connected_components(joined, directed=False)[1], dtype=np.int64)


def _sizes(group: Ints) -> Ints:
    return np.unique(group, return_counts=True)[1]


def _longest_in_time(minute: Ints, payer: Ints, payee: Ints, accounts: int) -> int:
    """Count the operations of the longest chain in which each one spends, minutes later, what it was paid."""
    reached = np.zeros(accounts, dtype=np.int64)  # by the longest chain that ends in each account
    turns = np.flatnonzero(np.diff(minute, prepend=-1)).tolist()  # where each minute begins
    for start, end in pairwise([*turns, len(minute)]):
        np.maximum.at(reached, payee[start:end], reached[payer[start:end]] + 1)
    return int(reached.max())


def _longest_path(tail: Ints, head: Ints, nodes: int) -> int | None:
    """Count the edges of the longest path, unless one never ends."""
    reached = np.zeros(nodes, dtype=np.int64)
    for _ in range(nodes):
        longer = reached.copy()
        np.maximum.at(longer, head, reached[tail] + 1)
        if np.array_equal(longer, reached):
            return int(reached.max())
        reached = longer
    return None


def _homophily_of_accounts(payer: Ints, payee: Ints, illicit: Mask) -> float | None:
    """Ask, for each operation and each of its accounts, how many others of that account are of its class.

    Every operation weighs the same. Counting pairs, one account with a thousand of them would weigh as
    much as half a million accounts with two.
    """
    two = payer != payee
    ends, bad = np.concatenate([payer, payee[two]]), np.concatenate([illicit, illicit[two]])
    count, guilty = np.bincount(ends), np.bincount(ends, weights=bad)
    several = count > 1
    if not several.any():
        return None
    count, guilty = count[several], guilty[several]
    innocent = count - guilty
    same = (guilty * (guilty - 1) + innocent * (innocent - 1)) / (count - 1)
    return homophily(float(same.sum() / count.sum()), float(guilty.sum() / count.sum()))


def _largest_gap(one: Ints, other: Ints) -> float:
    """Return the largest difference between two cumulative distributions, as Kolmogorov and Smirnov did."""
    size = int(max(one.max(), other.max())) + 1
    share = [np.cumsum(np.bincount(some, minlength=size)) / len(some) for some in (one, other)]
    return float(np.abs(share[0] - share[1]).max())
