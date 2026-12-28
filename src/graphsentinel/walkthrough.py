"""The whole path over the synthetic operations: learn, calibrate, release and score."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy.optimize import minimize

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.detectors import Detector, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.releases import Calibration, ReleaseManifest, ReviewPolicy, TrainedOn
from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.contracts.timing import Period, Timing
from graphsentinel.data.sources.synthetic_events import SOURCE
from graphsentinel.provenance import code_version
from graphsentinel.releases import write_release

DETECTOR: Final = "event_boosting"
SEEDS: Final = (0, 1, 2)
EARLIER, PERIOD = SOURCE.validation[-1], SOURCE.test[0]
MISSED_COST: Final = 10  # what missing a laundering operation costs, in useless reviews


@dataclass(frozen=True, slots=True)
class Lesson:
    """What was learnt before the days that are scored."""

    members: tuple[Detector[Any], ...]
    calibration: Calibration
    prior_risk: float  # share of laundering among the operations that it learnt from

    def logits(self, log: EventLog, targets: Ints) -> Floats:
        return _mean_logits(self.members, log, targets)


def learn(log: EventLog) -> Lesson:
    """Calibrate with what an earlier model said of a day that it had not seen, and learn until that day."""
    known = log.before(PERIOD.train_end)
    earlier, _ = _train(known, EARLIER)
    targets, illicit = known.labels.select(known.between(EARLIER.score_start, EARLIER.score_end))
    slope, intercept = fit_platt(_mean_logits(earlier, known, targets), illicit)
    members, prior_risk = _train(known, PERIOD)
    calibration = Calibration(
        slope=slope, intercept=intercept, start=EARLIER.score_start, end=EARLIER.score_end
    )
    return Lesson(members, calibration, prior_risk)


def _train(log: EventLog, period: Period) -> tuple[tuple[Detector[Any], ...], float]:
    spec = DETECTORS.load(DETECTOR)
    past = log.before(period.train_end)
    window = TrainingWindow(period.train_start, period.train_end, period.train_end)
    members = tuple(spec.build(spec.quick, Timing()) for _ in SEEDS)
    for seed, member in zip(SEEDS, members, strict=True):
        member.fit(past, window, seed=seed)
    return members, float(window.targets(past)[1].mean())


def _mean_logits(members: Sequence[Detector[Any]], log: EventLog, targets: Ints) -> Floats:
    return np.mean([member.logits(log, targets) for member in members], axis=0)


def fit_platt(logits: Floats, illicit: Mask) -> tuple[float, float]:
    """Return the slope and the intercept of the sigmoid that turns logits into probabilities.

    The classes are smoothed as Platt proposed. Without that, a few well separated cases would ask
    for an infinite slope.
    """
    positive = int(illicit.sum())
    wanted = np.where(illicit, (positive + 1) / (positive + 2), 1 / (len(illicit) - positive + 2))

    def loss(line: Floats) -> tuple[float, Floats]:
        z = line[0] * logits + line[1]
        error = np.exp(-np.logaddexp(0, -z)) - wanted
        return float(np.logaddexp(0, z).sum() - wanted @ z), np.array([error @ logits, error.sum()])

    slope, intercept = minimize(loss, np.array([1.0, 0.0]), jac=True).x.tolist()
    return slope, intercept


def score(lesson: Lesson, log: EventLog) -> ScoredEvents:
    """Score every operation of the last days on its arrival."""
    events = log.between(PERIOD.score_start, PERIOD.score_end)
    return ScoredEvents(
        event=events,
        minute=log.time[events],
        payer=log.payer[events],
        payee=log.payee[events],
        usd_cents=log.usd_cents[events],
        probability=lesson.calibration.probabilities(lesson.logits(log, events)),
    )


def release(folder: Path, lesson: Lesson, log: EventLog) -> ReleaseManifest:
    """Write a release that the service can open. It only knows the synthetic operations."""
    code = code_version()
    description = {
        "model_version": "synthetic-1",
        "detector": DETECTOR,
        "timing": Timing(),
        "vocabulary": log.vocabulary,
        "calibration": lesson.calibration,
        "policy": ReviewPolicy(
            version="1",
            threshold=1 / (1 + MISSED_COST),
            audit_probability=0.01,
            blind_probability=0.2,
            audit_key_id="synthetic",
        ),
        "signals": RiskSettings(prior_risk=lesson.prior_risk),
        "trained_on": TrainedOn(
            dataset="synthetic_events",
            manifest_sha256=None,
            until=datetime.fromtimestamp((PERIOD.train_end - 1) * 60, UTC).date(),
        ),
        "commit": code.commit if code and not code.dirty else None,
        "seeds": SEEDS,
    }
    return write_release(folder, lesson.members, description)
