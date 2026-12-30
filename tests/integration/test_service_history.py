"""Operations that arrive in disorder: what each analysis saw is read again for ever, and it is the same."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.releases import Assessment
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.service.analysis import SEEN
from graphsentinel.store.history import SqliteHistory
from graphsentinel.store.operations import analyses, by_seq
from graphsentinel.store.schema import Store
from tests.unit.service.serving import Toy, body, serving, toy
from tests.unit.store.samples import VOCABULARY

COUNT = 1500
ACCOUNTS = 60
MINUTES = 400  # fewer than operations, so that many share the same one


class Witness(Toy):
    """Writes down the past that each operation was scored with."""

    def __init__(self) -> None:
        super().__init__(toy().manifest)
        self.saw = dict[int, tuple[list[int], list[int]]]()  # by the cents, which no two of them share

    def assess(self, operation: Operation, view: HistoryView) -> Assessment:
        payer, payee = (
            [past.event for past in view.recent(end, SEEN)] for end in (operation.payer, operation.payee)
        )
        self.saw[operation.usd_cents] = payer, payee
        # It raises no alert: to explain one it would be asked again, with amounts that nobody sent.
        return replace(super().assess(operation, view), probability=0.0, interval=(0.0, 0.0))


def expected(sent: Sequence[dict[str, Any]], place: int, end: str) -> list[int]:
    """Choose by hand what an operation can see of one of its accounts, from the newest."""
    this = sent[place]
    seen = [
        (one["event_time"], seq)
        for seq, one in enumerate(sent[:place], start=1)
        if one["event_time"] < this["event_time"]
        and one["payer"] != one["payee"]
        and this[end] in (one["payer"], one["payee"])
    ]
    return [seq for _, seq in sorted(seen, reverse=True)[:SEEN]]


@pytest.mark.slow
def test_every_context_is_read_again_as_it_was_seen(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261230)
    ends = (rng.random((COUNT, 2)) ** 2 * ACCOUNTS).astype(int).tolist()
    minutes = rng.permutation(np.sort(rng.integers(0, MINUTES, COUNT))).tolist()
    sent = [
        {**body(0, f"t-{place}", payer, payee, minute), "amount_paid": place}
        for place, ((payer, payee), minute) in enumerate(zip(ends, minutes, strict=True))
    ]
    model = Witness()
    with serving(Store.open(tmp_path / "store.sqlite3", VOCABULARY.currencies), model) as service:
        service.clock.now += MINUTES * 60_000_000
        told = [service.send(one) for one in sent]
        assert [one["graph_seq"] for one in told] == list(range(1, COUNT + 1))
        for place, one in enumerate(told):
            query = f"cut={one['cut']}&graph_seq={one['graph_seq']}"
            found = service.read("reader", f"/v1/transactions/{one['tx_id']}/context?{query}")
            again = tuple([past["seq"] for past in found[end]] for end in ("payer", "payee"))
            assert again == model.saw[place]
            assert again == tuple(expected(sent, place, end) for end in ("payer", "payee"))
        _the_columns_are_the_same(service.analyst.store)


def _the_columns_are_the_same(store: Store) -> None:
    columns = HistoryColumns()
    with store.reading() as connection:
        for seq, operation in by_seq(connection, range(1, COUNT + 1)).items():
            (one,) = analyses(connection, seq)
            view = SqliteHistory(connection, VOCABULARY, one.cut, one.graph_seq, frozenset({seq}))
            row = columns.row(operation.coded(VOCABULARY), view)
            read = {
                name: None if np.isnan(value) else value
                for name, value in zip(columns.names, row, strict=True)
            }
            assert one.detail.inputs == read
