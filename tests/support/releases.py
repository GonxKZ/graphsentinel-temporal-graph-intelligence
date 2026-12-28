"""A small released model over the synthetic operations, for whoever needs one."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.detectors import Detector, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.releases import Calibration, ReviewPolicy, TrainedOn
from graphsentinel.contracts.signals import RiskSettings
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START
from graphsentinel.releases import write_release

END = START + 7 * DAY  # the release learns until here


def trained_members(log: EventLog, seeds: int = 2, end: int = END) -> list[Detector[Any]]:
    spec = DETECTORS.load("event_boosting")
    members = [spec.build(spec.quick, Timing()) for _ in range(seeds)]
    for seed, member in enumerate(members):
        member.fit(log.before(end), TrainingWindow(START + DAY, end, end), seed=seed)
    return members


def description(log: EventLog, **changes: object) -> dict[str, object]:
    """Everything that a manifest needs and that does not come out of the detectors."""
    return {
        "model_version": "test-1",
        "detector": "event_boosting",
        "timing": Timing(),
        "vocabulary": log.vocabulary,
        "calibration": Calibration(slope=0.8, intercept=-0.5, start=START, end=END),
        "policy": ReviewPolicy(
            version="1", threshold=0.1, audit_probability=0.01, blind_probability=0.2, audit_key_id="test"
        ),
        "signals": RiskSettings(),
        "trained_on": TrainedOn(
            dataset="synthetic_events",
            manifest_sha256=None,
            until=datetime.fromtimestamp((END - 1) * 60, UTC).date(),
        ),
        "commit": None,
        "seeds": (0, 1),
        **changes,
    }


def released(log: EventLog, folder: Path) -> Path:
    """Write the release in a folder that does not exist yet, and return it."""
    write_release(folder, trained_members(log), description(log))
    return folder
