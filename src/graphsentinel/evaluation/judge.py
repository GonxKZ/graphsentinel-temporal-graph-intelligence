"""Turns the scores that are already saved into the numbers of a result. It trains nothing."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from hashlib import sha256
from typing import Final

import numpy as np

from graphsentinel.components import DATASETS
from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.events import Truth
from graphsentinel.contracts.releases import Calibration
from graphsentinel.contracts.runs import Provenance
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.blocks import blocks, span, stretches
from graphsentinel.evaluation.calibration import CALIBRATORS, Calibrator
from graphsentinel.evaluation.comparison import answers, face
from graphsentinel.evaluation.costs import f1_threshold
from graphsentinel.evaluation.intervals import Window, estimate, groups, measured
from graphsentinel.evaluation.metrics import METRICS, Sample, measure, ranking
from graphsentinel.evaluation.plan import Plan, Planned, Question
from graphsentinel.evaluation.results import ExperimentResult, MetricEstimate, Scorecard, VariantResult
from graphsentinel.evaluation.shift import expected_share, has_changed
from graphsentinel.evaluation.strata import STRATA, Scene
from graphsentinel.evaluation.training import Library
from graphsentinel.runs import Request, Run, RunError

DECIDES: Final = "average_precision"
EXPECTED: Final = "expected_share_illicit"  # what `shift` says, among the metrics of the mean of the seeds


@dataclass(frozen=True, slots=True)
class _Scores:
    """What the seeds of one variant said of the targets of one window."""

    runs: tuple[Run, ...]
    targets: Ints
    by_seed: Mapping[int, Floats]
    mean: Floats  # what a release with all these seeds would say


@dataclass(frozen=True, slots=True)
class _Lesson:
    """What the window before teaches about the scores of the next one."""

    calibrator: Calibrator
    threshold: float = 0.0  # of the logit, for the F1
    share: float | None = None  # of illicit targets; the plain sigmoid learns none
    span: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class _Judged:
    scores: _Scores
    lesson: _Lesson | None
    by_seed: Mapping[int, Sample]
    ensemble: Sample


class _Facts:
    """What is known today of every target of a window, whoever scores it."""

    def __init__(self, library: Library, dataset: str, span: tuple[int, int], *, retrospective: bool) -> None:
        data = library.load(dataset, retrospective=retrospective)
        self.world = data.world
        self.truth: Truth | None = data.source.truth(library.root) if data.source.truth else None
        targets = self.world.between(*span)
        self._first = int(targets[0])
        self._known = self.world.labels.known()[targets]
        self._illicit: Mask = np.zeros(len(targets), dtype=np.bool_)
        self._illicit[self._known] = self.world.labels.select(targets)[1]
        self._stretch = stretches(self.world, targets)
        self._block = groups(blocks(self.world, targets, self.truth))

    def sample(self, targets: Ints, logits: Floats, lesson: _Lesson | None) -> Sample:
        place = targets - self._first
        known, illicit = self._known[place], self._illicit[place]
        sample = Sample.of(logits, illicit, known, self._stretch[place], self._block[place])
        if lesson is None:
            return sample
        return sample.with_probability(lesson.calibrator.probabilities, lesson.threshold)


class Judge:
    """Measures and compares variants from their saved runs."""

    def __init__(self, library: Library) -> None:
        self._library = library
        self._facts = lru_cache(maxsize=2)(self._look)
        # The samples of one variant may hold millions of targets, so only those in use are kept. Their
        # numbers are small, and several questions share them.
        self._judged = lru_cache(maxsize=2)(self._judge)
        self._measured = cache(self._measure)
        self._scored = cache(self._digest)

    def judge(self, plan: Plan, locked_by: str | None = None) -> ExperimentResult:
        metrics = tuple(dict.fromkeys((DECIDES, *(one.asked.metric for one in plan.questions))))
        variants: list[VariantResult] = []
        notes = [
            f"{one.name} reads columns that did not exist when the decision was taken"
            for one in plan.file.variant
            if one.retrospective
        ]
        for planned in plan.windows:
            variants.append(self._variant(planned, plan.file.strata))
            notes += self._notes(planned)
            for metric in metrics:
                self._measured(metric, planned)  # now, while its samples are in memory
        records = tuple(_done(request).record for request in plan.requests())
        notes += _origins([one.provenance for one in records])
        return ExperimentResult(
            experiment=str(plan.place),
            file_sha256=plan.sha256,
            dataset=plan.file.dataset,
            partition=plan.file.partition,
            runs=records,
            variants=tuple(variants),
            comparisons=answers([face(one.asked, self._differences(one)) for one in plan.questions]),
            notes=tuple(notes),
            estimates=tuple(one for metric in metrics for one in self._estimates(metric, plan)),
            calibration=plan.file.calibration,
            locked_by=locked_by,
        )

    def _look(self, dataset: str, start: int, end: int, retrospective: bool) -> _Facts:
        return _Facts(self._library, dataset, (start, end), retrospective=retrospective)

    def _facts_of(self, planned: Planned) -> _Facts:
        period, retrospective = planned.period, planned.variant.retrospective
        return self._facts(planned.dataset, period.score_start, period.score_end, retrospective)

    def _judge(self, planned: Planned) -> _Judged:
        scores, lesson, facts = _read(planned), self._learn(planned), self._facts_of(planned)
        return _Judged(
            scores=scores,
            lesson=lesson,
            by_seed={
                seed: facts.sample(scores.targets, said, lesson) for seed, said in scores.by_seed.items()
            },
            ensemble=facts.sample(scores.targets, scores.mean, lesson),
        )

    def _learn(self, planned: Planned) -> _Lesson | None:
        """Fit the calibrator with what the seeds said together, and with classes that were known in time."""
        nothing: tuple[Floats, Mask] = np.empty(0), np.empty(0, dtype=np.bool_)
        if planned.calibration == "none":
            return _Lesson(CALIBRATORS["none"](*nothing))
        earlier = planned.earlier
        if earlier is None:
            return None
        world = self._library.load(earlier.dataset, retrospective=earlier.variant.retrospective).world
        scores, now = _read(earlier), planned.period.score_start - planned.delay
        targets, illicit = world.labels.select(scores.targets, now)
        if illicit.all() or not illicit.any():
            return None
        logits = scores.mean[np.searchsorted(scores.targets, targets)]
        return _Lesson(
            calibrator=CALIBRATORS[planned.calibration](logits, illicit),
            threshold=f1_threshold(logits, illicit),
            share=float(illicit.mean()),
            span=(earlier.period.score_start, min(earlier.period.score_end, now)),
        )

    def _measure(self, metric: str, planned: Planned) -> Window:
        return measured(METRICS[metric].value, list(self._judged(planned).by_seed.values()))

    def _digest(self, planned: Planned) -> str:
        """Name the targets of a window, to know later whether another one has the same."""
        return sha256(self._judged(planned).scores.targets.data).hexdigest()

    def _variant(self, planned: Planned, strata: Sequence[str]) -> VariantResult:
        found, calibration = self._judged(planned), None
        if found.lesson and found.lesson.calibrator.line and found.lesson.span:
            (slope, intercept), (start, end) = found.lesson.calibrator.line, found.lesson.span
            calibration = Calibration(slope=slope, intercept=intercept, start=start, end=end)
        metrics, expected = measure(found.ensemble), _expected(found)
        if expected is not None:
            metrics[EXPECTED] = expected
        return VariantResult(
            variant=planned.variant.name,
            period=planned.period,
            runs=tuple(one.record.run_sha256 for one in found.scores.runs),
            by_seed=tuple(
                Scorecard(metrics=measure(sample), strata={}, calibration=calibration)
                for sample in found.by_seed.values()
            ),
            ensemble=Scorecard(
                metrics=metrics, strata=self._split(planned, found, strata), calibration=calibration
            ),
        )

    def _split(
        self, planned: Planned, found: _Judged, strata: Sequence[str]
    ) -> dict[str, dict[str, dict[str, float]]]:
        """Measure the mean of the seeds in each group. The groups share the queue of their step or day."""
        facts, order = self._facts_of(planned), ranking(found.scores.mean)
        scene = Scene(planned.period, planned.period.score_start - planned.delay, facts.truth)
        parts: dict[str, dict[str, dict[str, float]]] = {}
        for name in strata:
            stratum = STRATA.load(name)
            group = stratum.split(facts.world, found.scores.targets, scene)[order]
            parts[name] = {
                stratum.groups[one]: measure(found.ensemble.part(group == one)) for one in np.unique(group)
            }
        return parts

    def _differences(self, question: Question) -> list[Window]:
        metric, against = question.asked.metric, question.asked.against
        if isinstance(against, float):
            return [self._measured(metric, one).minus(against) for one in question.ours]
        both = zip(question.ours, question.theirs, strict=True)
        return [self._difference(metric, ours, theirs) for ours, theirs in both]

    def _difference(self, metric: str, ours: Planned, theirs: Planned) -> Window:
        """Pair the seeds that both have, over the targets that both scored."""
        seeds, sides = [one for one in ours.requests if one in theirs.requests], (ours, theirs)
        if self._scored(ours) == self._scored(theirs):
            first, second = (
                self._measured(metric, one).only([[*one.requests].index(seed) for seed in seeds])
                for one in sides
            )
            return first.minus(second)
        judged = [self._judged(one) for one in sides]
        shared = np.intersect1d(*(one.scores.targets for one in judged), assume_unique=True)
        facts, value = self._facts_of(ours), METRICS[metric].value
        first, second = (
            measured(value, [_only(facts, one, shared, seed) for seed in seeds]) for one in judged
        )
        return first.minus(second)

    def _estimates(self, metric: str, plan: Plan) -> Iterator[MetricEstimate]:
        """Give an interval to what decides: the average precision and whatever the questions measure."""
        for variant in plan.file.variant:
            windows = [one for one in plan.windows if one.variant is variant]
            # The windows of the validation repeat a question. Those of the test ask different ones.
            for some in [windows] if plan.file.partition == "validation" else [[one] for one in windows]:
                found = {one.period: self._measured(metric, one) for one in some}
                defined = {period: window for period, window in found.items() if _has_interval(window)}
                if not defined:
                    continue
                known = estimate([*defined.values()])
                spread = np.mean([np.var(window.by_seed, ddof=1) for window in defined.values()])
                yield MetricEstimate(
                    variant=variant.name,
                    metric=metric,
                    periods=tuple(defined),
                    value=known.value,
                    deviation=float(spread) ** 0.5,
                    interval=known.interval,
                )

    def _notes(self, planned: Planned) -> Iterator[str]:
        """Tell what a person should know before believing the numbers of a window."""
        found = self._judged(planned)
        where = f"{planned.variant.name}, {span(DATASETS.load(planned.dataset).world, planned.period)}"
        if planned.earlier and not found.lesson:
            yield f"{where}: the window before had no known classes of both kinds to calibrate with"
        learnt, seems = found.lesson.share if found.lesson else None, _expected(found)
        if learnt and seems is not None and has_changed(seems, learnt):
            yield (
                f"{where}: {seems:.1%} of the targets seem illicit without looking at any class, and the "
                f"calibrator learnt from {learnt:.1%}. Its probabilities may no longer hold"
            )


def _origins(found: Sequence[Provenance]) -> Iterator[str]:
    """Tell what makes some trainings hard to repeat, or to compare with the others."""
    if any(one.dirty for one in found):
        yield "some of these trainings were done with code that is in no commit"
    names = [name for name, _ in {pair for one in found for pair in one.packages.items()}]
    if mixed := sorted({name for name in names if names.count(name) > 1}):
        yield f"these trainings were done with different versions of {', '.join(mixed)}"


def _done(request: Request) -> Run:
    run = Run.find(request)
    if run is None:
        raise RunError(f"nobody has done the run {request.sha256}")
    return run


def _read(planned: Planned) -> _Scores:
    """Join what each seed said. All of them have to speak of the same targets."""
    runs = {seed: [_done(request) for request in turns] for seed, turns in planned.requests.items()}
    scores = {seed: [run.scores() for run in turns] for seed, turns in runs.items()}
    targets, *others = [np.concatenate([one for one, _ in turns]) for turns in scores.values()]
    if any(not np.array_equal(targets, one) for one in others):
        raise ExperimentError(f"the seeds of {planned.variant.name} did not score the same targets")
    logits = {seed: np.concatenate([said for _, said in turns]) for seed, turns in scores.items()}
    every = tuple(run for turns in runs.values() for run in turns)
    return _Scores(every, targets, logits, np.mean([*logits.values()], axis=0))


def _only(facts: _Facts, side: _Judged, shared: Ints, seed: int) -> Sample:
    """Judge one seed as if nobody had asked it about the other targets."""
    kept = np.isin(side.scores.targets, shared, assume_unique=True)
    return facts.sample(shared, side.scores.by_seed[seed][kept], side.lesson)


def _has_interval(window: Window) -> bool:
    enough = len(window.by_seed) > 1 and len(window.without) > 1
    return bool(enough and np.isfinite(window.by_seed).all() and np.isfinite(window.without).all())


def _expected(found: _Judged) -> float | None:
    """Estimate the share of illicit targets among those with a class, without looking at any."""
    said, known = found.ensemble.probability, found.ensemble.known
    if said is None or found.lesson is None or found.lesson.share is None or not known.any():
        return None
    return expected_share(said[known], found.lesson.share)
