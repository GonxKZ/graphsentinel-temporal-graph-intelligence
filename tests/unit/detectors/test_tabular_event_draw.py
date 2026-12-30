"""Which operations a table detector learns from, how the draw is made up for, and how few tables it takes."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.arrays import Columns, Floats, Ints, Mask
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.detectors._tabular import known_rows, sample
from graphsentinel.graph import cache
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table
from tests.support.ranking import average_precision

LOG, END = synthetic_events(1).log, START + 7 * DAY
WINDOW = TrainingWindow(START + DAY, END, END - DAY)
SETTINGS = {  # of the part that each model calls by its own name
    "event_boosting": {"trees": {"trees": 5, "licit_fraction": 0.2}},
    "event_forest": {"forest": {"trees": 5, "licit_fraction": 0.2}},
    "event_linear": {"linear": {"licit_fraction": 0.2}},
    "event_isolation": {"isolation": {"trees": 5, "fraction": 0.2}},
}


def positions(log: EventLog, targets: Ints) -> Columns:
    """Stand for the rows of some targets, and say which ones they are."""
    return targets[:, None].astype(np.float32)


def test_the_draw_takes_its_part_and_no_class_decides_it() -> None:
    chosen, every = sample(LOG, WINDOW, 0.2), LOG.between(START + DAY, END)
    assert np.isin(chosen, every).all()
    assert len(chosen) / len(every) == pytest.approx(0.2, abs=0.02)
    nobody = LOG.with_labels(LOG.labels.hide(np.ones(len(LOG), dtype=np.bool_)))
    later = TrainingWindow(WINDOW.loss_start, WINDOW.loss_end, START + 2 * DAY)
    for log, window in ((nobody, WINDOW), (LOG, later)):
        np.testing.assert_array_equal(sample(log, window, 0.2), chosen)
    np.testing.assert_array_equal(sample(LOG, WINDOW, 1), every)


@pytest.mark.parametrize("licit_fraction", [0.2, 1])
def test_every_known_illicit_target_is_learnt_and_only_a_part_of_the_others(licit_fraction: float) -> None:
    rows, illicit = known_rows(LOG, WINDOW, licit_fraction, positions)
    learnt = rows[:, 0].astype(np.int64)
    known, guilty = WINDOW.targets(LOG)
    assert len(np.unique(learnt)) == len(learnt)
    assert set(learnt[illicit].tolist()) == set(known[guilty].tolist())
    assert set(learnt[~illicit].tolist()) <= set(known[~guilty].tolist())
    assert (~illicit).sum() / (~guilty).sum() == pytest.approx(licit_fraction, abs=0.02)


@pytest.fixture
def computed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Ints]:
    """Keep the tables in an empty folder, and write down which targets are computed each time."""
    asked: list[Ints] = []

    def counted(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> Columns:
        asked.append(targets)
        return history_table(log, targets, columns, cut)

    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path))
    monkeypatch.setattr(cache, "LARGE", 1)
    monkeypatch.setattr(cache, "history_table", counted)
    return asked


def test_the_models_the_seeds_and_the_label_delays_share_the_history(computed: list[Ints]) -> None:
    left_out: dict[int, Ints] = {}
    for name, params in SETTINGS.items():
        spec = DETECTORS.load(name)
        for seed in (0, 1):
            for delay in (0, DAY):
                window = TrainingWindow(WINDOW.loss_start, END, END - delay)
                detector: Any = spec.build(spec.params.model_validate(params), Timing())
                detector.fit(LOG.before(END), window, seed=seed)
                left_out[delay] = illicit_left_out(window)
    drawn, *others = computed
    np.testing.assert_array_equal(drawn, sample(LOG, WINDOW, 0.2))  # the slow one, only once
    assert [asked.tolist() for asked in others] == [left_out[0].tolist(), left_out[DAY].tolist()]


def illicit_left_out(window: TrainingWindow) -> Ints:
    known, illicit = window.targets(LOG)
    chosen: Mask = np.isin(known, sample(LOG, window, 0.2))
    return known[illicit & ~chosen]


SUPERVISED = {  # each one learns from a licit operation in ten
    # Trees free to learn the few illicit operations by heart fall short, with a draw and without it.
    "event_boosting": {"trees": {"trees": 60, "depth": 2, "min_child_weight": 5, "licit_fraction": 0.1}},
    "event_forest": {"forest": {"trees": 100, "min_leaf": 5, "licit_fraction": 0.1}},
    "event_linear": {"linear": {"licit_fraction": 0.1}},
}


def learnt(name: str, log: EventLog) -> Any:
    spec = DETECTORS.load(name)
    detector = spec.build(spec.params.model_validate(SUPERVISED[name]), Timing())
    detector.fit(log.before(END), TrainingWindow(START + DAY, END, END), seed=0)
    return detector


@pytest.mark.parametrize("name", SUPERVISED)
def test_the_correction_brings_the_mean_probability_back_to_the_real_share(name: str) -> None:
    """Half of the classes are hidden at random, and the model is asked about those.

    Later days would not do: there the share of illicit operations is another, with or without a draw.
    """
    illicit, logits = list[Mask](), list[Floats]()
    for seed in range(1, 7):
        log = synthetic_events(seed).log
        hidden = np.random.default_rng(seed).random(len(log)) < 0.5
        inside = log.between(START + DAY, END)
        targets, guilty = log.labels.select(inside[hidden[inside]])
        illicit.append(guilty)
        logits.append(learnt(name, log.with_labels(log.labels.hide(hidden))).logits(log, targets))
    share, found = np.concatenate(illicit).mean(), np.concatenate(logits)
    corrected, as_learnt = (1 / (1 + np.exp(-each)) for each in (found, found - np.log(0.1)))
    assert corrected.mean() == pytest.approx(share, rel=0.3)
    assert as_learnt.mean() > 3 * share


@pytest.mark.parametrize("name", SUPERVISED)
def test_the_illicit_operations_of_the_days_to_come_are_put_first(name: str) -> None:
    targets, illicit = LOG.labels.select(LOG.between(END, END + 3 * DAY))
    assert average_precision(illicit, learnt(name, LOG).logits(LOG, targets)) > 5 * illicit.mean()
