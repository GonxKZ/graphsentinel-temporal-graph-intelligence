"""A released model: a folder with a manifest that names every file and its SHA-256."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Protocol, Self

import numpy as np
from pydantic import Field, StringConstraints, model_validator

from graphsentinel.contracts.arrays import Floats
from graphsentinel.contracts.events import Operation, Vocabulary
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.signals import RiskSettings
from graphsentinel.contracts.timing import Strict, Timing

type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
type Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
type Probability = Annotated[float, Field(ge=0, le=1)]
type Member = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]  # never leaves the release


class Calibration(Strict):
    """p = sigmoid(slope * logit + intercept), fitted on a period earlier than the one it is used on."""

    slope: float
    intercept: float
    start: int
    end: int

    def probabilities(self, logits: Floats) -> Floats:
        """Apply the sigmoid through its logarithm, which does not overflow with extreme logits."""
        return np.exp(-np.logaddexp(0, -(self.slope * logits + self.intercept)))


class ReviewPolicy(Strict):
    """Which operations reach a person. Changing it means releasing another version."""

    version: str
    threshold: Probability  # calibrated probability from which a case is opened
    audit_probability: Probability  # chance of reviewing an operation below the threshold
    # Audits are reviewed without the score. So are some alerts: if not, hiding it would give the audits away.
    blind_probability: Probability
    audit_key_id: str


class TrainedOn(Strict):
    dataset: str
    manifest_sha256: Sha256 | None  # of the prepared files; None: the code of `commit` generates the data
    until: date  # the last day that it learnt from


class ReleaseManifest(Strict):
    model_version: str
    detector: str  # module in graphsentinel.detectors; it decides whether PyTorch is imported
    timing: Timing
    members: tuple[Member, ...] = Field(min_length=1)  # one folder per seed
    files: Mapping[str, Sha256]
    vocabulary: Vocabulary  # with the rates; the history has to have been stored with the same ones
    calibration: Calibration
    policy: ReviewPolicy
    signals: RiskSettings
    trained_on: TrainedOn
    commit: Commit | None  # None: made with changes that are in no commit, or where nobody could tell it
    packages: Mapping[str, str]
    seeds: tuple[int, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if len(self.seeds) != len(self.members):
            raise ValueError("a release needs one seed for each member")
        return self


@dataclass(frozen=True, slots=True)
class Assessment:
    """What a released model says about one operation."""

    probability: float
    interval: tuple[float, float]  # lowest and highest seed
    logits: tuple[float, ...]
    inputs: Mapping[str, float]
    warnings: tuple[str, ...]


class Scorer(Protocol):
    """What the service needs from a model. It does not know whether there is a network behind."""

    @property
    def manifest(self) -> ReleaseManifest: ...

    def assess(self, operation: Operation, view: HistoryView) -> Assessment: ...

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]: ...
