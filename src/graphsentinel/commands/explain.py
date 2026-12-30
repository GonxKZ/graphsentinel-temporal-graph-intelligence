"""Tells why a released model gave its score to one operation."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from graphsentinel.errors import UserError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from graphsentinel.contracts.events import EventLog
    from graphsentinel.contracts.explanations import Explanation
    from graphsentinel.contracts.releases import Assessment

HELP = "Tell why a released model gives its score to one operation of a data set."
COLUMNS: Final = 5


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("release", type=Path, help="folder of the released model")
    parser.add_argument("dataset", help="data set with operations between accounts, such as synthetic_events")
    parser.add_argument("operation", type=int, help="its place in the data set, counting from 0")


def run(options: argparse.Namespace) -> int:
    from graphsentinel.components import DATASETS
    from graphsentinel.contracts.datasets import LoadOptions
    from graphsentinel.contracts.events import EventLog
    from graphsentinel.explain.occlusion import explain
    from graphsentinel.graph.memory import AccountIndex
    from graphsentinel.releases import ReleasedModel
    from graphsentinel.settings import data_root

    model, source = ReleasedModel.open(options.release), DATASETS.load(options.dataset)
    if source.world is not EventLog:
        raise UserError(f"{options.dataset} has no operations between accounts")
    log, event = source.load(LoadOptions(data_root())), options.operation
    if not 0 <= event < len(log):
        raise UserError(f"the operations of {options.dataset} go from 0 to {len(log) - 1}")
    manifest = model.manifest
    if log.vocabulary != manifest.vocabulary:
        raise UserError(f"{options.dataset} does not have the currencies and payment formats of this model")

    # A decision taken at close looks beyond the operation, which is still not part of its own history.
    cut = int(manifest.timing.cuts(log.time[[event]])[0])
    operation, view = log.operation(event), AccountIndex.build(log).view(cut, frozenset({event}))
    answer, found = model.assess(operation, view), explain(model, operation, view)
    low, high = answer.interval
    alert = "enough" if answer.probability >= manifest.policy.threshold else "not enough"
    print(_operation(log, event))
    print(f"  probability {answer.probability:.3f}, between {low:.3f} and {high:.3f} depending on the seed")
    print(f"  {alert} for an alert, which takes {manifest.policy.threshold:.3f}")
    print(f"  {found.without_history:.3f} without the history of its accounts")
    print(*reasons(found, answer, lambda one: _operation(log, one)), sep="\n")
    return 0


def reasons(found: Explanation, answer: Assessment, name: Callable[[int], str]) -> Iterator[str]:
    """Write the explanation line by line. `name` describes an earlier operation."""
    from graphsentinel.explain.comparison import SIZE
    from graphsentinel.explain.occlusion import NOTES

    yield ""
    if found.events and "history_hardly_counts" not in found.notes:
        yield f"What weighed most, among the {found.candidates} latest operations of its accounts"
        yield from (f"  {one.delta:+.3f}  {name(one.event)}" for one in found.events[:SIZE])
    if found.counterfactual:
        missing = " and ".join(f"operation {event}" for event in found.counterfactual)
        yield f"  Without {missing} there would be no alert."
    yield from (f"  {NOTES[note].capitalize()}." for note in found.notes)
    if found.fidelity is not None:
        how = found.fidelity
        yield ""
        yield "How far that list can be trusted"
        yield (
            f"  without these {how.size} the score changes {how.necessity:.3f}, "
            f"and with only these, {how.sufficiency:.3f}"
        )
        yield (
            f"  without one in ten of these at random it changes {how.robust_necessity:.3f}, "
            f"and without one in ten of the others, {how.robust_sufficiency:.3f}"
        )
        if found.stability is not None:
            yield (
                f"  with slightly different amounts and times, the overlap with this list "
                f"is {found.stability:.2f} (1 would be the same one)"
            )
    yield ""
    yield "The columns that weighed most, as the model reads them, and what each one adds to the logit"
    for column in [one for one in found.columns if one.name in answer.inputs][:COLUMNS]:
        yield f"  {column.logit:+.3f}  {column.name} = {answer.inputs[column.name]:.4g}"


def _operation(log: EventLog, event: int) -> str:
    moment = datetime.fromtimestamp(int(log.time[event]) * 60, UTC).strftime("%Y-%m-%d %H:%M")
    cents = int(log.usd_cents[event])
    amount = f"{cents / 100:,.2f} USD" if cents >= 0 else "an unknown amount"
    parties = f"account {log.payer[event]} pays {amount} to account {log.payee[event]}"
    return f"{moment}  {parties}  (operation {event})"
