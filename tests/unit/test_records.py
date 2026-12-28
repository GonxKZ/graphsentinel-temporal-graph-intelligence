"""Files that travel: manifests, provenance and tables reject what they cannot stand for."""

from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from graphsentinel.contracts.events import Vocabulary
from graphsentinel.contracts.releases import Calibration, ReleaseManifest, ReviewPolicy, TrainedOn
from graphsentinel.contracts.runs import Hardware, Provenance, Table
from graphsentinel.contracts.signals import RiskSettings
from graphsentinel.contracts.timing import Timing

CALIBRATION = Calibration(slope=2, intercept=-1, start=0, end=1)


def manifest(**changes: object) -> dict[str, Any]:
    return {
        "model_version": "test-1",
        "detector": "event_boosting",
        "timing": Timing(),
        "members": ("member-0",),
        "files": {"member-0/trees.ubj": "a" * 64},
        "vocabulary": Vocabulary(currencies=(), payment_formats=()),
        "calibration": CALIBRATION,
        "policy": ReviewPolicy(
            version="1", threshold=0.1, audit_probability=0.01, blind_probability=0.2, audit_key_id="test"
        ),
        "signals": RiskSettings(),
        "trained_on": TrainedOn(
            dataset="synthetic_events", manifest_sha256="b" * 64, until=date(2023, 11, 21)
        ),
        "commit": "c" * 40,
        "packages": {"numpy": "2.5.5"},
        "seeds": (0,),
        **changes,
    }


def test_a_manifest_survives_a_round_trip() -> None:
    written = ReleaseManifest.model_validate(manifest())
    assert ReleaseManifest.model_validate_json(written.model_dump_json()) == written


@pytest.mark.parametrize("member", ["../elsewhere", "/etc", "a/b", "..", ""])
def test_a_member_is_always_a_folder_of_the_release(member: str) -> None:
    with pytest.raises(ValidationError, match="members"):
        ReleaseManifest.model_validate(manifest(members=(member,)))


def test_every_member_was_trained_with_a_seed() -> None:
    with pytest.raises(ValidationError, match="one seed for each member"):
        ReleaseManifest.model_validate(manifest(seeds=(0, 1)))


def test_generated_data_have_no_manifest() -> None:
    generated = TrainedOn(dataset="synthetic_events", manifest_sha256=None, until=date(2023, 11, 21))
    assert ReleaseManifest.model_validate(manifest(trained_on=generated)).trained_on == generated


def test_a_release_made_outside_git_says_that_its_commit_is_unknown() -> None:
    assert ReleaseManifest.model_validate(manifest(commit=None)).commit is None
    with pytest.raises(ValidationError, match="commit"):
        ReleaseManifest.model_validate(manifest(commit="main"))


def test_the_calibrator_is_a_sigmoid_that_never_overflows() -> None:
    found = CALIBRATION.probabilities(np.array([-1e6, 0.5, 1e6]))
    np.testing.assert_allclose(found, [0, 0.5, 1])


def test_a_number_that_is_not_finite_is_rejected() -> None:
    with pytest.raises(ValidationError, match="finite"):
        Calibration(slope=float("nan"), intercept=0, start=0, end=1)


def test_every_row_of_a_table_has_every_column() -> None:
    provenance = Provenance(
        command="graphsentinel graph describe synthetic_events",
        commit="c" * 40,
        dirty=False,
        packages={"numpy": "2.5.5"},
        hardware=Hardware(cpu="some processor", threads=4, memory_gb=16, gpu=None),
        started_at=datetime(2026, 12, 28, tzinfo=UTC),
        seconds=1.5,
    )
    Table(name="shape", provenance=provenance, columns=("day", "nodes"), rows=((1, 10), (2, None)))
    with pytest.raises(ValidationError, match="shape needs 2 cells"):
        Table(name="shape", provenance=provenance, columns=("day", "nodes"), rows=((1,),))
