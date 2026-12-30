"""The transactions of Elliptic come out with what was known when each one arrived, and with nothing else."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.data import DataError, elliptic, tables
from graphsentinel.data.synthetic import synthetic_transactions
from tests.unit.data.invented import Coins, coins


def _line(name: int, step: int) -> str:
    """Write a transaction whose column fj is worth its name plus j thousandths."""
    return ",".join([str(name), str(step), *(f"{name + j / 1000}" for j in range(2, 167))])


BY_HAND: Final = Coins(
    transactions=(_line(21, 2), _line(11, 1), _line(13, 1), _line(22, 2), _line(12, 1)),
    classes=("22,1", "21,2", "13,unknown", "12,2", "11,1"),
    edges=("22,21", "11,13", "11,12"),
)

type Prepare = Callable[[Coins], Path]


@pytest.fixture
def prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Prepare:
    """Convert invented files as if the catalogue described them, and return the folder of the tables."""
    times = iter(range(100))

    def run(files: Coins) -> Path:
        folder = tmp_path / str(next(times))
        invented = files.publish(folder / "downloads")
        monkeypatch.setattr(elliptic, "catalogue", lambda: invented)
        elliptic.prepare(folder / "downloads", folder / "tables")
        return folder / "tables"

    return run


def _names(root: Path) -> list[int]:
    return tables.read(root / "elliptic", "transactions", ["tx_id"])["tx_id"].to_list()


def test_every_transaction_keeps_its_step_and_its_class(prepare: Prepare) -> None:
    root = prepare(BY_HAND)
    graph, names = elliptic.load(LoadOptions(root)), _names(root)
    assert dict(zip(names, graph.time.tolist(), strict=True)) == {11: 1, 12: 1, 13: 1, 21: 2, 22: 2}
    known, illicit = graph.labels.select(np.arange(5))
    classes = {names[int(target)]: bool(kind) for target, kind in zip(known, illicit, strict=True)}
    assert classes == {11: True, 12: False, 21: False, 22: True}  # nothing is said of 13
    # A class is known at the very step of its transaction. Whoever trains subtracts the delay.
    assert [int(graph.labels.known(step).sum()) for step in (1, 2, 3)] == [0, 2, 4]


def test_the_second_transaction_of_an_edge_spends_from_the_first(prepare: Prepare) -> None:
    root = prepare(BY_HAND)
    graph, names = elliptic.load(LoadOptions(root)), _names(root)
    edges = {(names[int(a)], names[int(b)]) for a, b in zip(graph.spent, graph.spender, strict=True)}
    assert edges == {(22, 21), (11, 13), (11, 12)}


def test_what_was_converted_is_counted(prepare: Prepare) -> None:
    counts = tables.manifest(prepare(BY_HAND) / "elliptic").counts
    assert counts == {"transactions": 5, "edges": 3, "steps": 2, "illicit": 2, "licit": 2}


def test_only_what_was_known_on_arrival_is_given(prepare: Prepare) -> None:
    root = prepare(BY_HAND)
    graph = elliptic.load(LoadOptions(root))
    given = [*range(2, 23), *range(95, 101), *range(107, 131)]
    assert graph.names == tuple(f"f{j}" for j in given)
    expected = np.add.outer(_names(root), np.array(given) / 1000)
    np.testing.assert_allclose(graph.columns, expected, rtol=1e-6)


def test_the_columns_come_in_the_order_in_which_they_are_asked_for(prepare: Prepare) -> None:
    root = prepare(BY_HAND)
    graph = elliptic.load(LoadOptions(root), ["f130", "f101", "f2"])
    assert graph.names == ("f130", "f101", "f2")
    np.testing.assert_allclose(graph.columns, np.add.outer(_names(root), [0.130, 0.101, 0.002]), rtol=1e-6)


@pytest.mark.parametrize(
    ("names", "told"), [(["f23"], "f23"), (["f2", "f94", "f131"], "f94, f131"), (["f166"], "f166")]
)
def test_a_column_that_was_computed_later_is_refused_by_its_name(
    names: Sequence[str], told: str, prepare: Prepare
) -> None:
    root = prepare(BY_HAND)
    with pytest.raises(DataError, match=rf"^{told} .*retrospective=True"):
        elliptic.load(LoadOptions(root), names)
    assert elliptic.load(LoadOptions(root, retrospective=True), names).names == tuple(names)


def test_whoever_accepts_a_retrospective_result_gets_every_column(prepare: Prepare) -> None:
    root = prepare(BY_HAND)
    graph = elliptic.load(LoadOptions(root, retrospective=True))
    assert graph.names == tuple(f"f{j}" for j in range(2, 167))
    np.testing.assert_allclose(graph.columns, np.add.outer(_names(root), np.arange(2, 167) / 1000), rtol=1e-6)


@pytest.mark.parametrize("name", ["f1", "f167", "tx_id", "illicit"])
def test_a_column_that_does_not_exist_is_refused_by_its_name(name: str, prepare: Prepare) -> None:
    with pytest.raises(DataError, match=f"no column called {name}"):
        elliptic.load(LoadOptions(prepare(BY_HAND), retrospective=True), ["f2", name])


def test_the_file_with_the_later_columns_is_not_even_opened(prepare: Prepare) -> None:
    root = prepare(BY_HAND)
    (root / "elliptic" / "retrospective.parquet").write_bytes(b"this is not a table")
    assert len(elliptic.load(LoadOptions(root))) == 5
    with pytest.raises(DataError, match=r"retrospective\.parquet cannot be read"):
        elliptic.load(LoadOptions(root, retrospective=True))


def test_the_order_of_the_original_files_changes_nothing(prepare: Prepare) -> None:
    files = coins(synthetic_transactions(1, steps=4, size=60, columns=165))
    converted = [prepare(one) / "elliptic" for one in (files, files.shuffled(2), files.shuffled(3))]
    for name in ("transactions.parquet", "retrospective.parquet", "edges.parquet"):
        first, *others = ((folder / name).read_bytes() for folder in converted)
        assert others == [first, first]


def test_inside_a_step_the_transactions_go_by_the_hash_of_their_identifier(prepare: Prepare) -> None:
    # Not by the identifier, which in the original files says something of the class. These orders come from
    # the definition in ADR 0004 and `hashlib`. Any other one needs another `Manifest.version`.
    names = range(1, 9)
    root = prepare(
        Coins(
            transactions=[_line(name, 1) for name in names],
            classes=[f"{name},unknown" for name in names],
            edges=("8,7", "6,2", "4,2", "1,6"),
        )
    )
    assert _names(root) == [6, 4, 2, 8, 5, 3, 1, 7]
    graph = elliptic.load(LoadOptions(root))
    assert (graph.spender.tolist(), graph.spent.tolist()) == ([0, 2, 2, 7], [6, 0, 1, 3])


def test_the_place_inside_a_step_says_nothing_of_the_class(prepare: Prepare) -> None:
    size = 300
    files = coins(synthetic_transactions(5, steps=4, size=size, columns=165))
    graph = elliptic.load(LoadOptions(prepare(files)))
    known, illicit = graph.labels.select(np.arange(len(graph)))
    crimes = known[illicit]
    assert 60 < len(crimes) < 120
    # In the original files they come first. Taken at random, their mean place would be the middle, give or
    # take 11: a standard deviation of 300 / sqrt(12) divided by the square root of how many there are.
    assert abs((crimes % size).mean() - size / 2) < 33


@pytest.mark.parametrize(
    "changes",
    [
        {"classes": BY_HAND.classes[1:]},
        {"classes": (*BY_HAND.classes, "99,1")},
        {"classes": (*BY_HAND.classes[1:], "22,3")},
        {"classes": (*BY_HAND.classes[1:], "22")},
        {"transactions": (*BY_HAND.transactions, _line(21, 2))},
        {"transactions": (*BY_HAND.transactions[1:], _line(21, 2).rpartition(",")[0])},
        {"transactions": (*BY_HAND.transactions[1:], _line(21, 2) + ",0")},
        {"transactions": (*BY_HAND.transactions[1:], _line(21, 2).replace("21.002", "much"))},
        {"edges": (*BY_HAND.edges, "11,99")},
    ],
    ids=[
        "a class is missing",
        "a class is of nobody",
        "a class is another",
        "a class is empty",
        "a transaction is repeated",
        "a column is missing",
        "there is one column too many",
        "a column is not a number",
        "an edge goes nowhere",
    ],
)
def test_files_that_do_not_fit_together_are_not_converted(
    changes: dict[str, Sequence[str]], prepare: Prepare
) -> None:
    with pytest.raises(DataError):
        prepare(replace(BY_HAND, **changes))
