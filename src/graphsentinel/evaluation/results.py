"""What goes to Git: aggregated numbers and where they come from. Never a row of the data."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal, cast

from pydantic import Field

from graphsentinel.contracts.releases import Calibration, Commit, Sha256
from graphsentinel.contracts.runs import RunRecord
from graphsentinel.contracts.timing import Period, Strict
from graphsentinel.evaluation.experiment import Comparison, Name

RESULTS: Final = "results"
_EXACT: Final = {"params", "calibration"}  # somebody may train or release again with them


class Scorecard(Strict):
    """Metrics of one set of scores, whole and by groups."""

    metrics: Mapping[str, float]
    strata: Mapping[str, Mapping[str, Mapping[str, float]]]  # stratum, group and metric
    calibration: Calibration | None  # fitted on the window before; the first one has none


class VariantResult(Strict):
    variant: Name
    period: Period
    runs: tuple[Sha256, ...]  # one per seed; with `refit = "every_step"`, one per seed and step
    by_seed: tuple[Scorecard, ...]
    ensemble: Scorecard  # of the mean logit of the seeds, which is what a release serves


class MetricEstimate(Strict):
    """The mean of a metric over windows and seeds. Two test windows are never averaged."""

    variant: Name
    metric: str
    periods: tuple[Period, ...]
    value: float
    deviation: float  # between seeds of the same window
    interval: tuple[float, float]  # blocks and seeds together


class ComparisonResult(Strict):
    name: Name
    difference: float
    interval: tuple[float, float]  # blocks and seeds together
    p_value: float
    adjusted_p_value: float  # Holm, inside its family
    periods_won: tuple[int, int]  # of how many; with a single window, its steps or its days
    pairs_won: tuple[int, int]
    detectable: float  # smallest difference that would have been seen with this noise
    answer: Literal["yes", "no", "cannot_tell"]
    asked: Comparison


class ExperimentResult(Strict):
    experiment: str
    file_sha256: Sha256
    dataset: str
    partition: Literal["validation", "test"]
    runs: tuple[RunRecord, ...]
    variants: tuple[VariantResult, ...]
    comparisons: tuple[ComparisonResult, ...] = ()
    notes: tuple[str, ...] = Field(default=())
    estimates: tuple[MetricEstimate, ...] = ()
    calibration: str = "platt"
    locked_by: Commit | None = None  # the commit that held the lock before the test was opened


def write(result: ExperimentResult, path: Path) -> None:
    """Write one line for each run, each window and each answer, so that two versions are easy to compare."""
    parts: list[str] = []
    for name, value in _short(result.model_dump(mode="json")).items():
        if isinstance(value, list) and value:
            lines = ",\n  ".join(map(_line, cast(list[Any], value)))
            parts.append(f" {_line(name)}: [\n  {lines}\n ]")
        else:
            parts.append(f" {_line(name)}: {_line(value)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".part")
    draft.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")
    draft.replace(path)


def _line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _short(value: Any) -> Any:
    """Keep six figures of every number. The rest is noise that makes the file twice as large."""
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, list):
        return [_short(one) for one in cast(list[Any], value)]
    if isinstance(value, dict):
        inside = cast(dict[str, Any], value)
        return {name: one if name in _EXACT else _short(one) for name, one in inside.items()}
    return value
