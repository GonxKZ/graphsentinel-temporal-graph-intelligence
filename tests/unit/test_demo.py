"""What the demonstration tells is what the released model answers."""

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.cli import main
from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.signals import AccountRisk
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import synthetic_events
from graphsentinel.explain.occlusion import explain
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.releases import ReleasedModel
from graphsentinel.signals.risk import account_risk, relation_risk
from graphsentinel.walkthrough import learn, score

DATA = synthetic_events(SEED)
SCORED = score(learn(DATA.log), DATA.log)


@dataclass(frozen=True, slots=True)
class Told:
    text: str
    model: ReleasedModel
    event: int
    operation: Operation
    view: HistoryView

    def line(self, start: str) -> str:
        found = [line.strip() for line in self.text.splitlines() if line.strip().startswith(start)]
        assert len(found) == 1, (start, found)
        return found[0]


@pytest.fixture(scope="module")
def told(tmp_path_factory: pytest.TempPathFactory) -> Told:
    folder, output = tmp_path_factory.mktemp("demo") / "synthetic", io.StringIO()
    with contextlib.redirect_stdout(output):
        assert main(["demo", "--release", str(folder)]) == 0
    event = int(SCORED.event[SCORED.probability.argmax()])
    view = AccountIndex.build(DATA.log).view(int(DATA.log.time[event]))
    return Told(output.getvalue(), ReleasedModel.open(folder), event, DATA.log.operation(event), view)


def test_the_alert_carries_its_probability_and_its_interval(told: Told) -> None:
    answer = told.model.assess(told.operation, told.view)
    assert f"operation {told.event}" in told.line("2023-11-")
    low, high = answer.interval
    expected = f"{answer.probability:.3f}, between {low:.3f} and {high:.3f}"
    assert expected in told.line("probability")


def test_it_shows_the_earlier_operations_that_weighed_most(told: Told) -> None:
    found = explain(told.model, told.operation, told.view)
    for effect in found.events[:3]:
        line = told.line(f"{effect.delta:+.3f}")
        assert line.endswith(f"(operation {effect.event})")
        amount = DATA.log.usd_cents[effect.event] / 100
        assert f"{amount:,.2f} USD" in line
    assert f"out of {found.candidates}" in told.text
    assert found.counterfactual is not None
    assert all(f"operation {event}" in told.line("Without") for event in found.counterfactual)


def test_it_shows_the_risk_of_both_accounts_before_and_after(told: Told) -> None:
    settings, minute = told.model.manifest.signals, told.operation.minute
    pairs: list[list[AccountRisk]] = []
    for account in (told.operation.payer, told.operation.payee):
        pairs.append([account_risk(SCORED, account, now, settings) for now in (minute, minute + 1)])
        line = told.line(f"account {account} ")
        shown = [f"{one.risk:.3f} ({one.interval[0]:.3f} to {one.interval[1]:.3f})" for one in pairs[-1]]
        assert [line.index(text) for text in shown] == sorted(line.index(text) for text in shown)
    before, after = (relation_risk(payer, payee, 0).risk for payer, payee in zip(*pairs, strict=True))
    assert f"{before:.3f}" in told.line("both together")
    assert f"{after:.3f}" in told.line("both together")


def test_it_ends_with_the_truth(told: Told) -> None:
    laundering = np.isin(SCORED.event, DATA.truth.attempts.event)
    alerts = SCORED.probability >= told.model.manifest.policy.threshold
    assert f"{(laundering & alerts).sum()} of the {alerts.sum()} alerts" in told.text
    assert f"{laundering.sum()} of the {len(laundering):,} operations" in told.text


def test_it_never_writes_over_a_release(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "mine").mkdir()
    assert main(["demo", "--release", str(tmp_path / "mine")]) == 1
    assert "already exists" in capsys.readouterr().err
    assert list((tmp_path / "mine").iterdir()) == []
