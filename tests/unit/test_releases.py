"""A released model answers like the detectors it was made from, or it does not open at all."""

import math
import shutil
from dataclasses import replace
from hashlib import sha256
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.events import UNKNOWN, Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.monitoring import ColumnReference, DriftReference, Span
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, synthetic_events
from graphsentinel.graph.empty import NoHistory
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.releases import ReleasedModel, ReleaseError, write_release
from tests.support.releases import END, description, released, trained_members

LOG = synthetic_events(1).log


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return released(LOG, tmp_path_factory.mktemp("releases") / "test-1")


@pytest.fixture
def copy(release: Path, tmp_path: Path) -> Path:
    """A release that a test can spoil."""
    return Path(shutil.copytree(release, tmp_path / "copy"))


def case(event: int) -> tuple[Operation, HistoryView]:
    return LOG.operation(event), AccountIndex.build(LOG).view(int(LOG.time[event]))


def a_known_payer() -> int:
    """Return an operation after training whose payer has a past, and whose payee has never paid."""
    events = LOG.between(END, END + DAY).tolist()
    paid = set(LOG.payer[: events[0]].tolist())
    return next(e for e in events if LOG.payer[e] in paid and LOG.payee[e] not in paid)


def test_it_answers_with_the_calibrated_mean_of_its_seeds(release: Path) -> None:
    model, targets = ReleasedModel.open(release), LOG.between(END, END + DAY)
    logits = np.stack([one.logits(LOG, targets) for one in trained_members(LOG)])
    every = 1 / (1 + np.exp(0.5 - 0.8 * logits))
    centre = 1 / (1 + np.exp(0.5 - 0.8 * logits.mean(axis=0)))
    split = int(np.abs(every.mean(axis=0) - centre).argmax())  # here the mean of the probabilities is another
    assert abs(every[:, split].mean() - centre[split]) > 1e-3
    answer = model.assess(*case(int(targets[split])))
    assert answer.logits == pytest.approx(logits[:, split].tolist(), abs=1e-4)
    assert answer.probability == pytest.approx(centre[split], abs=1e-4)
    assert answer.interval == pytest.approx((every[:, split].min(), every[:, split].max()), abs=1e-4)


def test_the_contributions_are_those_of_the_mean_logit(release: Path) -> None:
    model, event = ReleasedModel.open(release), a_known_payer()
    parts, answer = model.contributions(*case(event)), model.assess(*case(event))
    assert sum(parts.values()) == pytest.approx(np.mean(answer.logits), abs=1e-4)
    assert parts.keys() == answer.inputs.keys() | {"base"}


def test_the_manifest_names_every_file_and_the_versions(release: Path) -> None:
    manifest = ReleasedModel.open(release).manifest
    on_disk = {path.relative_to(release).as_posix() for path in release.rglob("*") if path.is_file()}
    assert set(manifest.files) == on_disk - {"manifest.json", "manifest.sha256"}
    assert manifest.members == ("member-0", "member-1")
    assert manifest.packages["xgboost-cpu"] == metadata.version("xgboost-cpu")


FILES = ["manifest.json", "manifest.sha256", "member-0/trees.ubj", "member-1/detector.json"]


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("position", [0, 0.5, 1])
def test_one_changed_byte_is_enough_to_reject_it(copy: Path, name: str, position: float) -> None:
    content = bytearray((copy / name).read_bytes())
    content[int(position * (len(content) - 1))] ^= 1
    (copy / name).write_bytes(content)
    with pytest.raises(ReleaseError, match="copy"):
        ReleasedModel.open(copy)


@pytest.mark.parametrize("name", FILES)
def test_a_missing_file_is_enough_to_reject_it(copy: Path, name: str) -> None:
    (copy / name).unlink()
    with pytest.raises(ReleaseError, match="copy"):
        ReleasedModel.open(copy)


@pytest.mark.parametrize("name", ["notes.txt", "member-0/manifest.json", "member-0/manifest.sha256"])
def test_a_file_that_the_manifest_does_not_name_is_enough_to_reject_it(copy: Path, name: str) -> None:
    (copy / name).write_text("{}", encoding="utf-8")
    with pytest.raises(ReleaseError, match=name.split("/")[-1]):
        ReleasedModel.open(copy)


def test_a_folder_that_is_not_there_is_not_a_release(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="nothing"):
        ReleasedModel.open(tmp_path / "nothing")


def test_a_release_is_never_written_over_another(release: Path) -> None:
    with pytest.raises(ReleaseError, match="already exists"):
        write_release(release, trained_members(LOG, 1), description(LOG))


def test_a_detector_that_only_works_in_bulk_is_not_served(tmp_path: Path) -> None:
    spec = DETECTORS.load("transaction_boosting")
    with pytest.raises(ReleaseError, match="one operation at a time"):
        write_release(tmp_path / "bulk", [spec.build(spec.quick, Timing())], description(LOG))


def test_a_release_appears_whole_or_does_not_appear(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="one seed for each member"):
        write_release(tmp_path / "half", trained_members(LOG, 1), description(LOG))
    assert list(tmp_path.iterdir()) == []


def test_a_manifest_from_another_version_is_explained(copy: Path) -> None:
    content = (copy / "manifest.json").read_bytes().replace(b'"detector"', b'"network"')
    (copy / "manifest.json").write_bytes(content)
    (copy / "manifest.sha256").write_text(f"{sha256(content).hexdigest()}  manifest.json\n", encoding="utf-8")
    with pytest.raises(ReleaseError, match="network"):
        ReleasedModel.open(copy)


def reference(name: str, low: float, high: float) -> DriftReference:
    span = Span(low=0, high=1)
    column = ColumnReference(edges=(), shares=(1,), seen=Span(low=low, high=high), worst=0)
    return DriftReference(
        stretch_minutes=DAY,
        score_mean=span,
        alert_rate=span,
        unknown_rate=span,
        late_rate=span,
        columns={name: column},
    )


@pytest.mark.parametrize("column", ["usd", "payee_sent_last_usd"])
def test_a_usual_operation_carries_no_warnings(release: Path, column: str) -> None:
    model = replace(ReleasedModel.open(release), reference=reference(column, 0, 20))
    answer = model.assess(*case(a_known_payer()))
    assert math.isnan(answer.inputs["payee_sent_last_usd"])  # it has never paid: missing is not out of range
    assert answer.warnings == ()


@pytest.mark.parametrize(
    ("changes", "warning"),
    [
        ({"currency_received": UNKNOWN}, "unknown_currency"),
        ({"payment_format": UNKNOWN}, "unknown_payment_format"),
        ({"usd_cents": 10**12}, "outside_training_range"),
    ],
)
def test_what_the_model_never_saw_is_warned(release: Path, changes: dict[str, int], warning: str) -> None:
    model = replace(ReleasedModel.open(release), reference=reference("usd", 0, 20))
    operation, view = case(a_known_payer())
    assert model.assess(replace(operation, **changes), view).warnings == (warning,)


def test_two_accounts_without_a_past_are_warned(release: Path) -> None:
    operation, _ = case(a_known_payer())
    assert "no_history" in ReleasedModel.open(release).assess(operation, NoHistory(END)).warnings


def test_seeds_that_disagree_about_the_alert_are_warned(release: Path) -> None:
    model = ReleasedModel.open(release)
    answer = model.assess(*case(a_known_payer()))
    between = sum(answer.interval) / 2
    policy = model.manifest.policy.model_copy(update={"threshold": between})
    doubtful = replace(model, manifest=model.manifest.model_copy(update={"policy": policy}))
    assert "threshold_inside_interval" in doubtful.assess(*case(a_known_payer())).warnings


def test_the_reference_travels_with_the_release(tmp_path: Path) -> None:
    written = reference("usd", 0, 20)
    write_release(tmp_path / "with", trained_members(LOG, 1), description(LOG, seeds=(0,)), written)
    assert ReleasedModel.open(tmp_path / "with").reference == written
