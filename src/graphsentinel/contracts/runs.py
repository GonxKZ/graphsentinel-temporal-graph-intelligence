"""Where every number comes from: trained detectors, and tables that come from something else."""

from collections.abc import Mapping
from datetime import datetime
from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from graphsentinel.contracts.releases import Commit, Sha256
from graphsentinel.contracts.timing import Period, Strict, Timing


class Hardware(Strict):
    cpu: str
    threads: int
    memory_gb: float
    gpu: str | None


class Provenance(Strict):
    """What is needed to get a number again. No result is written without one."""

    command: str
    commit: Commit
    dirty: bool  # there were changes without a commit
    packages: Mapping[str, str]
    hardware: Hardware
    started_at: datetime
    seconds: float


class RunRecord(Strict):
    """One trained detector and its scores. It names no experiment: several can use the same run."""

    run_sha256: Sha256  # of everything that decides the result; two equal runs are the same run
    provenance: Provenance
    detector: str
    params: Mapping[str, JsonValue]  # all of them, also the defaults: optimizer, schedule, loss, precision...
    control: str | None
    dataset: str
    dataset_sha256: Sha256
    partition: Literal["validation", "test"]
    retrospective: bool  # it used columns that did not exist when the decision was taken
    timing: Timing
    period: Period
    label_delay: int = Field(ge=0)
    train_last: int | None  # it learnt only from that much time before the end
    scored_on: str  # the same data set, unless the model was tried on another one
    seed: int
    epochs: int
    losses: tuple[float, ...]
    parameters: int
    peak_memory_mb: float | None
    diagnostics: Mapping[str, float]
    detector_sha256: Sha256  # the trained detector and its scores stay on this machine
    scored: int


class Table(Strict):
    """Numbers that no experiment file gives: the shape of a graph, latencies, risks against the truth."""

    name: str
    provenance: Provenance
    columns: tuple[str, ...]
    rows: tuple[tuple[str | int | float | None, ...], ...]
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _rectangular(self) -> Self:
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError(f"every row of {self.name} needs {len(self.columns)} cells")
        return self
