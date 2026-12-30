"""Reads an experiment file, refuses what cannot be done and lists the trainings that it needs."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, Self

from pydantic import ValidationError

from graphsentinel.components import DATASETS, DETECTORS
from graphsentinel.contracts.datasets import AnyDatasetSpec
from graphsentinel.contracts.timing import Period
from graphsentinel.errors import UserError
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.blocks import length
from graphsentinel.evaluation.calibration import CALIBRATORS
from graphsentinel.evaluation.controls import CONTROLS
from graphsentinel.evaluation.experiment import Comparison, ExperimentFile, Variant
from graphsentinel.evaluation.metrics import METRICS
from graphsentinel.evaluation.strata import STRATA
from graphsentinel.evaluation.training import Library, code_of
from graphsentinel.runs import Request
from graphsentinel.settings import read

EXPERIMENTS: Final = "experiments"


@dataclass(frozen=True, slots=True)
class Place:
    """Where an experiment is: `<root>/experiments/<area>/<name>.toml`."""

    root: Path
    area: str
    name: str

    @classmethod
    def of(cls, path: Path) -> Self:
        whole = path.resolve()
        if whole.suffix != ".toml" or whole.parent.parent.name != EXPERIMENTS:
            raise ExperimentError(f"{path} is not in {EXPERIMENTS}/<area>/<name>.toml")
        return cls(whole.parents[2], whole.parent.name, whole.stem)

    @property
    def file(self) -> str:
        """Name it from the root of the repository, as Git does."""
        return f"{EXPERIMENTS}/{self.area}/{self.name}.toml"

    @property
    def path(self) -> Path:
        return self.root / self.file

    def __str__(self) -> str:
        return f"{self.area}/{self.name}"

    def another(self, against: str) -> tuple[Self, str]:
        """Find `[[<area>/]<experiment>/]<variant>`, as seen from this file."""
        *where, variant = against.split("/")
        area, name = [*(self.area, self.name)[: 2 - len(where)], *where]
        return type(self)(self.root, area, name), variant


@dataclass(frozen=True, slots=True, eq=False)
class Planned:
    """One variant in one window. Two of them are never equal, so that a cache can use them as keys."""

    variant: Variant
    period: Period
    dataset: str  # whose targets are scored
    delay: int  # with which the classes become known
    calibration: str
    requests: Mapping[int, tuple[Request, ...]]  # for each seed a training, or one before each step
    earlier: "Planned | None"  # the window that its calibrator learns from


@dataclass(frozen=True, slots=True)
class Question:
    """A comparison, with the windows that decide it."""

    asked: Comparison
    ours: tuple[Planned, ...]
    theirs: tuple[Planned, ...]  # empty when the other side is a number


@dataclass(frozen=True, slots=True)
class Plan:
    place: Place
    file: ExperimentFile
    sha256: str
    windows: tuple[Planned, ...]
    questions: tuple[Question, ...]
    others: tuple[Place, ...]  # experiments that it compares itself with

    def trainings(self) -> tuple[tuple[str, Request], ...]:
        """List every training once, also those of the windows that only calibrate or compare.

        Each one goes with the first variant that needs it.
        """
        pending = [*self.windows, *(one for question in self.questions for one in question.theirs)]
        found: dict[str, tuple[str, Request]] = {}
        for planned in pending:
            if planned.earlier is not None:
                pending.append(planned.earlier)
            for one in (one for turns in planned.requests.values() for one in turns):
                found.setdefault(one.sha256, (planned.variant.name, one))
        return tuple(found.values())

    def requests(self) -> tuple[Request, ...]:
        return tuple(request for _, request in self.trainings())


class Planner:
    """Plans experiments that may ask about variants of one another."""

    def __init__(self, library: Library) -> None:
        self._library = library
        self._known: dict[tuple[Place, str], dict[int, Planned]] = {}

    def plan(self, path: Path) -> Plan:
        place = Place.of(path)
        file = checked(place)
        windows = [one for variant in file.variant for one in self._windows(place, file, variant).values()]
        questions = tuple(self._question(place, file, asked) for asked in file.comparison)
        named = [one.against for one in file.comparison if isinstance(one.against, str)]
        others = dict.fromkeys(place.another(one)[0] for one in named)
        return Plan(
            place=place,
            file=file,
            sha256=sha256(place.path.read_bytes()).hexdigest(),
            windows=tuple(windows),
            questions=questions,
            others=tuple(one for one in others if one != place),
        )

    def _windows(self, place: Place, file: ExperimentFile, variant: Variant) -> dict[int, Planned]:
        """Plan the windows of a variant, by their position in the list of the data set."""
        key = (place, variant.name)
        if key not in self._known:
            source = DATASETS.load(file.dataset)
            listed = _listed(file, source)
            chosen = {one: listed[one] for one in sorted(set(variant.periods or range(len(listed))))}
            # The test learns nothing from itself: what calibrates it is the last window of the validation.
            before = source.validation if file.partition == "test" else tuple(chosen.values())
            self._known[key] = {
                position: self._planned(file, variant, period, before) for position, period in chosen.items()
            }
        return self._known[key]

    def _planned(
        self, file: ExperimentFile, variant: Variant, period: Period, before: tuple[Period, ...]
    ) -> Planned:
        """Plan one window and, if it is among those `before`, the last one that had already ended."""
        past = [one for one in before if one.score_end <= period.train_end]
        earlier = None
        if past and file.calibration != "none":
            # A model goes to another data set with the calibrator that it had at home.
            own = variant.model_copy(update={"score_on": None})
            earlier = self._planned(file, own, max(past, key=lambda one: one.score_end), ())
        return Planned(
            variant=variant,
            period=period,
            dataset=variant.score_on or file.dataset,
            delay=file.delay(variant),
            calibration=file.calibration,
            requests=self._requests(file, variant, period),
            earlier=earlier,
        )

    def _requests(
        self, file: ExperimentFile, variant: Variant, period: Period
    ) -> dict[int, tuple[Request, ...]]:
        scored_on = variant.score_on or file.dataset
        own, other = (
            self._library.load(name, retrospective=variant.retrospective)
            for name in (file.dataset, scored_on)
        )
        params = DETECTORS.load(variant.detector).params.model_validate(variant.params)
        request = Request(
            detector=variant.detector,
            params=params.model_dump(mode="json"),
            control=variant.control,
            dataset=file.dataset,
            dataset_sha256=own.sha256,
            partition="test" if period in own.source.test else "validation",
            retrospective=variant.retrospective,
            timing=variant.timing,
            period=period,
            label_delay=file.delay(variant),
            train_last=variant.train_last,
            scored_on=scored_on,
            scored_on_sha256=other.sha256,
            seed=0,
            code=code_of(variant.detector, variant.control),
        )
        turns = _turns(variant, own.source, period)
        if any(turn.score_end - turn.score_start <= variant.timing.delay for turn in turns):
            raise ExperimentError(f"{variant.name}: with that wait nothing is left to score")
        return {
            seed: tuple(request.model_copy(update={"seed": seed, "period": turn}) for turn in turns)
            for seed in variant.seeds or file.seeds
        }

    def _question(self, place: Place, file: ExperimentFile, asked: Comparison) -> Question:
        """Find both sides of a comparison and the windows where they meet."""
        ours = self._windows(place, file, _named(place, file, asked.variant))
        theirs = ours
        if isinstance(asked.against, str):
            where, name = place.another(asked.against)
            there = file if where == place else checked(where)
            if (there.dataset, there.partition) != (file.dataset, file.partition):
                raise ExperimentError(f"{asked.name}: {where} is about other data")
            theirs = self._windows(where, there, _named(where, there, name))
        shared = ours.keys() & theirs.keys()
        if METRICS[asked.metric].calibrated:
            shared = {
                one for one in shared if _has_probabilities(ours[one]) and _has_probabilities(theirs[one])
            }
        chosen = sorted(shared if asked.periods is None else set(asked.periods))
        if not chosen or not shared.issuperset(chosen):
            raise ExperimentError(f"{asked.name}: both sides do not define {asked.metric} in those windows")
        if any(ours[one].dataset != theirs[one].dataset for one in chosen):
            raise ExperimentError(f"{asked.name}: each side scored a different data set")
        if file.partition == "test" and len(chosen) > 1:
            raise ExperimentError(
                f"{asked.name}: test windows are never averaged. Say which one in `periods`"
            )
        if len(ours[chosen[0]].requests.keys() & theirs[chosen[0]].requests.keys()) < 2:
            raise ExperimentError(f"{asked.name}: it takes two seeds in common to compare")
        against = () if isinstance(asked.against, float) else tuple(theirs[one] for one in chosen)
        return Question(asked, tuple(ours[one] for one in chosen), against)


def _listed(file: ExperimentFile, source: AnyDatasetSpec) -> tuple[Period, ...]:
    return source.validation if file.partition == "validation" else source.test


def _named(place: Place, file: ExperimentFile, name: str) -> Variant:
    found = next((one for one in file.variant if one.name == name), None)
    if found is None:
        raise ExperimentError(f"{place} has no variant called {name}")
    return found


def _has_probabilities(planned: Planned) -> bool:
    return planned.earlier is not None or planned.calibration == "none"


def _turns(variant: Variant, source: AnyDatasetSpec, period: Period) -> list[Period]:
    """Return the window, or its steps or days if the variant learns again before each one."""
    if variant.refit == "once":
        return [period]
    step = length(source.world)
    starts = range(period.score_start, period.score_end, step)
    return [
        Period(
            train_start=period.train_start,
            train_end=start,
            score_start=start,
            score_end=min(start + step, period.score_end),
        )
        for start in starts
    ]


def checked(place: Place) -> ExperimentFile:
    """Read the file and find what is wrong with it before anything is trained."""
    file = read(place.path, ExperimentFile)
    wrong = list(_wrong(file, DATASETS.load(file.dataset)))
    if wrong:
        raise ExperimentError("\n".join(f"{place}: {one}" for one in wrong))
    return file


def _wrong(file: ExperimentFile, source: AnyDatasetSpec) -> Iterator[str]:
    if file.calibration not in CALIBRATORS:
        yield f"there is no calibration called {file.calibration!r}, but {', '.join(CALIBRATORS)}"
    for name in file.strata:
        if STRATA.load(name).world not in {None, source.world}:
            yield f"{name} cannot split the targets of {file.dataset}"
    for variant in file.variant:
        for one in _impossible(variant, source, len(_listed(file, source))):
            yield f"{variant.name}: {one}"
    for asked in file.comparison:
        if asked.metric not in METRICS or METRICS[asked.metric].better is None:
            yield f"{asked.name}: {asked.metric} does not tell who is better"


def _impossible(variant: Variant, source: AnyDatasetSpec, windows: int) -> Iterator[str]:
    spec = DETECTORS.load(variant.detector)
    if spec.world is not source.world:
        yield f"{variant.detector} does not read this kind of data"
    decides = variant.timing.moment in spec.moments
    if not decides:
        yield f"{variant.detector} does not decide at that moment"
    if variant.control and CONTROLS.load(variant.control).world not in {None, source.world}:
        yield f"{variant.control} does not change this kind of data"
    if variant.score_on and DATASETS.load(variant.score_on).world is not source.world:
        yield f"{variant.score_on} holds another kind of data"
    if max(variant.periods or (0,)) >= windows:
        yield f"there are only {windows} windows, counted from 0"
    try:
        params = spec.params.model_validate(variant.params)
        if decides:
            spec.build(params, variant.timing)  # only the detector knows what else it cannot do
    except ValidationError as error:
        for one in error.errors():
            yield f"{'.'.join(('params', *map(str, one['loc'])))}: {one['msg']}"
    except UserError as error:
        yield str(error)
