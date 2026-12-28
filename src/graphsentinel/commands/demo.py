"""The whole path over synthetic operations, up to one alert and its reasons."""

from __future__ import annotations

import argparse
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from graphsentinel.contracts.arrays import Ints, Mask
    from graphsentinel.contracts.events import EventLog
    from graphsentinel.contracts.history import HistoryView
    from graphsentinel.contracts.signals import AccountRisk, ScoredEvents
    from graphsentinel.releases import ReleasedModel

HELP = "Learn from synthetic operations, release the model and explain its strongest alert."
SHOWN: Final = 3  # reasons of each kind


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--release",
        type=Path,
        metavar="FOLDER",
        help="keep the released model in this new folder (by default it is thrown away)",
    )


def run(options: argparse.Namespace) -> int:
    from graphsentinel.data.sources.synthetic_events import SEED
    from graphsentinel.data.synthetic import synthetic_events
    from graphsentinel.graph.memory import AccountIndex
    from graphsentinel.releases import ReleasedModel
    from graphsentinel.walkthrough import SEEDS, learn, release, score

    data = synthetic_events(SEED)
    log = data.log
    first, last = (_moment(int(log.time[place])) for place in (0, -1))
    print(f"{len(log):,} synthetic operations of {log.accounts:,} accounts, from {first} to {last} UTC.")
    lesson = learn(log)
    with TemporaryDirectory() as temporary:
        folder = options.release or Path(temporary) / "synthetic"
        manifest = release(folder, lesson, log)
        model = ReleasedModel.open(folder)
    print(f"Learnt from those until {manifest.trained_on.until}, once with each of {len(SEEDS)} seeds.")
    print(f"Released as {manifest.model_version} and opened again: its {len(manifest.files)} files match.")
    scored = score(lesson, log)
    alerts = scored.probability >= manifest.policy.threshold
    print(f"Scored the other {len(alerts):,} with what each one could see on arrival: {alerts.sum()} alerts.")

    strongest = int(scored.probability.argmax())
    view = AccountIndex.build(log).view(int(scored.minute[strongest]))
    _tell_the_alert(model, log, int(scored.event[strongest]), view)
    _tell_the_risks(model, scored, strongest, view)
    _tell_the_truth(scored, alerts, strongest, data.truth.attempts.event)
    return 0


def _tell_the_alert(model: ReleasedModel, log: EventLog, event: int, view: HistoryView) -> None:
    from graphsentinel.explain.occlusion import explain

    operation = log.operation(event)
    answer, found = model.assess(operation, view), explain(model, operation, view)
    low, high = answer.interval
    print(f"\nThe strongest alert\n  {_operation(log, event)}")
    print(f"  probability {answer.probability:.3f}, between {low:.3f} and {high:.3f} depending on the seed")
    print(f"  {found.without_history:.3f} without the history of its accounts")
    print(f"  {model.manifest.policy.threshold:.3f} is enough for an alert")

    print(f"\nThe earlier operations that weighed most, out of {found.candidates}, and what each one adds")
    for effect in found.events[:SHOWN]:
        print(f"  {effect.delta:+.3f}  {_operation(log, effect.event)}")
    if found.counterfactual:
        missing = " and ".join(f"operation {one}" for one in found.counterfactual)
        print(f"  Without {missing} there would be no alert.")

    print("\nThe columns that weighed most, as the model reads them, and what each one adds to the logit")
    for column in [one for one in found.columns if one.name in answer.inputs][:SHOWN]:
        print(f"  {column.logit:+.3f}  {column.name} = {answer.inputs[column.name]:.4g}")


def _tell_the_risks(model: ReleasedModel, scored: ScoredEvents, place: int, view: HistoryView) -> None:
    from graphsentinel.signals.risk import account_risk, relation_risk, risky_groups

    settings, now = model.manifest.signals, view.cut
    payer, payee = int(scored.payer[place]), int(scored.payee[place])
    before, after = (
        (account_risk(scored, payer, instant, settings), account_risk(scored, payee, instant, settings))
        for instant in (now, now + 1)
    )
    print(f"\n{'Risk of its accounts':<22}{'before it':<26}{'after it':<26}scored operations")
    for one, other in zip(before, after, strict=True):
        print(f"  account {one.account:<12}{_risk(one):<26}{_risk(other):<26}{other.events}")
    paid = view.pair_events(payer, payee, settings.group_minutes)
    both = [relation_risk(one, other, paid).risk for one, other in (before, after)]
    print(f"  {'both together':<20}{both[0]:<26.3f}{both[1]:<26.3f}earlier payments between them: {paid}")

    lately = _only(scored, (scored.minute > now - settings.group_minutes) & (scored.minute <= now))
    groups = risky_groups(lately, settings.group_threshold)
    group = next(one for one in groups if scored.event[place] in one.events)
    print(
        f"  {'its group':<20}risky operations: {len(group.events)}, accounts: {len(group.accounts)}, "
        f"moved: {group.usd_cents / 100:,.2f} USD, expected laundering: {group.expected_illicit:.1f}"
    )


def _tell_the_truth(scored: ScoredEvents, alerts: Mask, strongest: int, laundering: Ints) -> None:
    import numpy as np

    guilty = np.isin(scored.event, laundering)
    print(
        "\nThe data are synthetic, so the truth is known: "
        f"this operation {'was' if guilty[strongest] else 'was not'} laundering.\n"
        f"{(guilty & alerts).sum()} of the {alerts.sum()} alerts were, "
        f"and {guilty.sum()} of the {len(guilty):,} operations."
    )


def _only(scored: ScoredEvents, chosen: Mask) -> ScoredEvents:
    return type(scored)(*(getattr(scored, column.name)[chosen] for column in fields(scored)))


def _operation(log: EventLog, event: int) -> str:
    cents = int(log.usd_cents[event])
    amount = f"{cents / 100:,.2f} USD" if cents >= 0 else "an unknown amount"
    parties = f"account {log.payer[event]} pays {amount} to account {log.payee[event]}"
    return f"{_moment(int(log.time[event]))}  {parties}  (operation {event})"


def _moment(minute: int) -> str:
    return datetime.fromtimestamp(minute * 60, UTC).strftime("%Y-%m-%d %H:%M")


def _risk(risk: AccountRisk) -> str:
    return f"{risk.risk:.3f} ({risk.interval[0]:.3f} to {risk.interval[1]:.3f})"
