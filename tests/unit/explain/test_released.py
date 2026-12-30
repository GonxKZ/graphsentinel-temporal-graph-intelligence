"""The comparison over a model that has really learnt, with the schemes that the synthetic operations hide."""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import pytest

from graphsentinel.contracts.arrays import Mask
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import synthetic_events
from graphsentinel.explain.cases import HistoryCase
from graphsentinel.explain.comparison import measure, same_attempt
from graphsentinel.explain.occlusion import CANDIDATES_PER_ACCOUNT
from graphsentinel.explain.rankers import RANKERS
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.releases import ReleasedModel
from tests.support.releases import END, released

DATA = synthetic_events(SEED)


def half_seen(model: ReleasedModel) -> Iterator[tuple[HistoryCase, Mask]]:
    """Return the operations of a scheme that already had some of it in sight, and where it is."""
    log, attempts, index = DATA.log, DATA.truth.attempts, AccountIndex.build(DATA.log)
    for event in attempts.event[log.time[attempts.event] >= END].tolist():
        view = index.view(int(log.time[event]))
        case = HistoryCase.of(model, log.operation(event), view, CANDIDATES_PER_ACCOUNT)
        truth = same_attempt(attempts, event, case.events)
        if truth.any() and not truth.all():
            yield case, truth


def test_no_other_event_is_as_necessary_as_the_first_one_of_occlusion(tmp_path: Path) -> None:
    model = ReleasedModel.open(released(DATA.log, tmp_path / "model"))
    methods, cases = {name: RANKERS.load(name) for name in RANKERS.names()}, list(islice(half_seen(model), 2))
    assert len(cases) == 2
    for seed, (case, truth) in enumerate(cases):
        rows = {one.method: one for one in measure(case, methods, 1, seed=seed, truth=truth)}
        assert rows.keys() == {"largest", "latest", "occlusion", "random"}  # an account has no distance
        first = rows["occlusion"].fidelity.necessity
        assert first > 0
        for one in rows.values():
            assert one.fidelity.necessity <= first + 1e-9
            assert one.right is not None
            assert 0 <= one.right <= 1
            assert one.found == pytest.approx(one.right / truth.sum())  # with a single mark
