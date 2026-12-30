"""What `graphsentinel explain` tells is what the explanation says, and it refuses what it cannot explain."""

from dataclasses import replace
from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.commands.explain import reasons
from graphsentinel.components import DETECTORS
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.explanations import ColumnEffect, EventEffect, Explanation, Fidelity
from graphsentinel.contracts.releases import Assessment
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.explain.occlusion import NOTES, explain
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.releases import ReleasedModel, write_release
from tests.support.releases import END, description, trained_members

DATA = synthetic_events(SEED)
LOG: EventLog = DATA.log
CLOSE = Timing(moment=Moment.CLOSE, delay=360)


@pytest.fixture(scope="module")
def releases(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a model that decides on arrival, one that waits six hours and one that reads other words."""
    folder, members = tmp_path_factory.mktemp("explain"), trained_members(LOG)
    write_release(folder / "arrival", members, description(LOG))
    spec = DETECTORS.load("event_boosting")
    waiting = spec.build(spec.quick, CLOSE)
    waiting.fit(LOG.before(END), TrainingWindow(START + DAY, END, END), seed=0)
    write_release(folder / "close", [waiting], description(LOG, timing=CLOSE, seeds=(0,)))
    other = Vocabulary(currencies=LOG.vocabulary.currencies, payment_formats=("Wire",))
    write_release(folder / "other", members, description(LOG, vocabulary=other))
    return folder


def alert(model: ReleasedModel, index: AccountIndex) -> int:
    """Return the first known laundering that the model finds after the days that it learnt from."""
    for event in DATA.truth.attempts.event.tolist():
        if LOG.time[event] >= END:
            seen = index.view(int(LOG.time[event]))
            if model.assess(LOG.operation(event), seen).probability >= model.manifest.policy.threshold:
                return event
    raise AssertionError("the model finds nothing")


@pytest.mark.parametrize("moment", ["arrival", "close"])
def test_it_tells_the_explanation_of_the_operation_with_the_past_that_the_model_sees(
    releases: Path, moment: str, capsys: pytest.CaptureFixture[str]
) -> None:
    model, index = ReleasedModel.open(releases / moment), AccountIndex.build(LOG)
    event = alert(ReleasedModel.open(releases / "arrival"), index)
    assert main(["explain", str(releases / moment), "synthetic_events", str(event)]) == 0
    told = capsys.readouterr().out
    cut = int(LOG.time[event]) + (CLOSE.delay if moment == "close" else 0)
    operation, view = LOG.operation(event), index.view(cut, frozenset({event}))
    answer, found = model.assess(operation, view), explain(model, operation, view)
    assert f"(operation {event})" in told.splitlines()[0]
    assert f"probability {answer.probability:.3f}" in told
    alerts = answer.probability >= model.manifest.policy.threshold
    assert f"  {'enough' if alerts else 'not enough'} for an alert" in told
    assert f"{found.without_history:.3f} without the history" in told
    expected = list(reasons(found, answer, lambda one: f"operation {one}"))
    assert len(expected) > 5
    shown = [line for line in told.splitlines() if line.startswith("  +") or line.startswith("  -")]
    assert [line[:8] for line in shown] == [line[:8] for line in expected if line[:3] in {"  +", "  -"}]


FOUND = Explanation(
    method="test",
    model_version="1",
    probability=0.61,
    without_history=0.02,
    candidates=9,
    events=tuple(
        EventEffect(event, delta) for event, delta in ((4, 0.4), (2, -0.1), (7, 0.05), (1, 0), (3, 0), (8, 0))
    ),
    columns=(ColumnEffect("base", -3), ColumnEffect("usd", 1.25)),
    counterfactual=(4, 7),
    fidelity=Fidelity(5, 0.35, 0.02, 0.5, 0.041, 0.003),
    stability=0.8,
)
ANSWER = Assessment(0.61, (0.5, 0.7), (0.4,), {"usd": 6.5}, ())


def told(found: Explanation) -> list[str]:
    return list(reasons(found, ANSWER, lambda event: f"payment {event}"))


def test_it_lists_the_first_five_and_what_is_enough_to_end_the_alert() -> None:
    text = told(FOUND)
    assert [line for line in text if "payment" in line] == [
        "  +0.400  payment 4",
        "  -0.100  payment 2",
        "  +0.050  payment 7",
        "  +0.000  payment 1",
        "  +0.000  payment 3",
    ]
    assert "among the 9 latest" in "\n".join(text)
    assert "  Without operation 4 and operation 7 there would be no alert." in text
    assert "  +1.250  usd = 6.5" in text  # the base is not a column that the model reads


def test_the_columns_that_weighed_most_are_the_first_ones() -> None:
    names = [f"c{place}" for place in range(7)]
    columns = tuple(ColumnEffect(name, 7.0 - place) for place, name in enumerate(names))
    answer = Assessment(0.61, (0.5, 0.7), (0.4,), dict.fromkeys(names, 1.0), ())
    text = list(reasons(replace(FOUND, columns=columns), answer, str))
    assert [line.split()[1] for line in text[-5:]] == names[:5]


def test_it_says_how_far_the_list_can_be_trusted() -> None:
    text = "\n".join(told(FOUND))
    assert "without these 5 the score changes 0.350, and with only these, 0.020" in text
    assert "0.041" in text
    assert "the overlap with this list is 0.80" in text


def test_a_stability_that_nobody_could_measure_is_not_told() -> None:
    text = "\n".join(told(replace(FOUND, stability=None)))
    assert "without these 5 the score changes 0.350" in text
    assert "overlap" not in text


def test_a_history_that_hardly_counted_has_no_list() -> None:
    text = told(
        replace(FOUND, notes=("history_hardly_counts",), fidelity=None, stability=None, counterfactual=None)
    )
    assert not any("payment" in line for line in text)
    assert NOTES["history_hardly_counts"].capitalize() in "\n".join(text)
    assert "  +1.250  usd = 6.5" in text


def test_an_empty_list_is_not_announced() -> None:
    nothing = replace(FOUND, candidates=0, events=(), counterfactual=None, fidelity=None, stability=None)
    text = "\n".join(told(replace(nothing, notes=("other_history_counts",))))
    assert "latest operations" not in text
    assert NOTES["other_history_counts"].capitalize() in text


def test_the_rest_of_the_notes_go_with_the_list() -> None:
    text = "\n".join(told(replace(FOUND, notes=("events_count_only_together", "other_history_counts"))))
    assert "payment 4" in text
    assert NOTES["events_count_only_together"].capitalize() in text
    assert NOTES["other_history_counts"].capitalize() in text


@pytest.mark.parametrize(
    ("release", "dataset", "operation", "reason"),
    [
        ("arrival", "synthetic_events", str(len(LOG)), f"from 0 to {len(LOG) - 1}"),
        ("arrival", "synthetic_events", "-1", f"from 0 to {len(LOG) - 1}"),
        ("arrival", "synthetic_transactions", "0", "no operations between accounts"),
        ("other", "synthetic_events", "0", "payment formats"),
        ("nowhere", "synthetic_events", "0", "cannot be read"),
        ("arrival", "nothing", "0", "nothing"),
    ],
)
def test_it_refuses_with_a_reason(
    releases: Path,
    release: str,
    dataset: str,
    operation: str,
    reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["explain", str(releases / release), dataset, "--", operation]) == 1
    assert reason in capsys.readouterr().err
