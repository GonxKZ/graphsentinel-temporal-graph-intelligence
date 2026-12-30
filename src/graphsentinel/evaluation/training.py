"""Trains one variant once and scores what comes next, unless somebody already did.

The code of this module is part of what names a run, so whatever does not decide a result stays out of it.
"""

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Literal

from graphsentinel.components import DATASETS, DETECTORS
from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.datasets import AnyDatasetSpec, LoadOptions, World
from graphsentinel.contracts.detectors import Detector, FitReport, TrainingWindow
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.blocks import span
from graphsentinel.evaluation.controls import CONTROLS
from graphsentinel.provenance import Clock
from graphsentinel.runs import Request, Run, code, fingerprint


@dataclass(frozen=True, slots=True)
class Loaded:
    """A data set in memory."""

    source: AnyDatasetSpec
    world: World
    sha256: str


@dataclass(frozen=True, slots=True)
class Library:
    """Opens each data set once, however many trainings need it."""

    root: Path
    _open: dict[tuple[str, bool], Loaded] = field(default_factory=dict[tuple[str, bool], Loaded])

    def load(self, name: str, *, retrospective: bool = False) -> Loaded:
        if (name, retrospective) not in self._open:
            source = DATASETS.load(name)
            world: World = source.load(LoadOptions(self.root, retrospective))
            self._open[name, retrospective] = Loaded(source, world, fingerprint(world))
        return self._open[name, retrospective]


@cache
def code_of(detector: str, control: str | None) -> str:
    """Hash the modules that decide what a detector learns and says, as they were on the first call."""
    used = [f"{DETECTORS.package}.{detector}", *([f"{CONTROLS.package}.{control}"] if control else [])]
    return code(*used, alone=__name__)


def obtain(request: Request, library: Library) -> Run:
    """Return the run that answers this request, and do it first if nobody has."""
    done = Run.find(request)
    if done is not None:
        return done
    clock = Clock.start()
    if request.scored_on == request.dataset:
        detector, report = _learn(request, library)
    else:
        # The model that scored its own data set, as it is: training it again could give another one.
        own = {"scored_on": request.dataset, "scored_on_sha256": request.dataset_sha256}
        trained = obtain(request.model_copy(update=own), library)
        detector, report = trained.detector(), _report(trained)
    scores = _score(request, library, detector)
    return Run.save(request, clock.stop(), report, detector, scores)


def _learn(request: Request, library: Library) -> tuple[Detector[Any], FitReport]:
    """Give the detector nothing after the end of training, and tell it which classes it may use."""
    spec, period = DETECTORS.load(request.detector), request.period
    world = library.load(request.dataset, retrospective=request.retrospective).world
    past = _changed(world.before(period.train_end), request, "training")
    start = period.train_start
    if request.train_last is not None:
        start = max(start, period.train_end - request.train_last)
    window = TrainingWindow(
        loss_start=start,
        loss_end=period.train_end - request.timing.delay,
        labels_before=period.train_end - request.label_delay,
    )
    detector = spec.build(spec.params.model_validate(request.params), request.timing)
    return detector, detector.fit(past, window, seed=request.seed)


def _score(request: Request, library: Library, detector: Detector[Any]) -> tuple[Ints, Floats]:
    """Score every target whose wait fits in the window. What comes after the window is not even loaded."""
    period = request.period
    world = library.load(request.scored_on, retrospective=request.retrospective).world
    seen = _changed(world.before(period.score_end), request, "scoring")
    targets = seen.between(period.score_start, period.score_end - request.timing.delay)
    present = CONTROLS.load(request.control).present if request.control else None
    if present is not None:
        targets = present(seen, targets)
    if not len(targets):
        raise ExperimentError(f"{request.scored_on} has nothing to score in {span(type(world), period)}")
    return targets, detector.logits(seen, targets)


def _changed(world: World, request: Request, stage: Literal["training", "scoring"]) -> World:
    control = CONTROLS.load(request.control) if request.control else None
    if control is None or control.stage not in {stage, "both"}:
        return world
    return control.apply(world, request.seed)


def _report(run: Run) -> FitReport:
    known = run.record
    return FitReport(
        epochs=known.epochs,
        losses=known.losses,
        parameters=known.parameters,
        seconds=0,
        peak_memory_mb=known.peak_memory_mb,
        diagnostics=known.diagnostics,
    )
