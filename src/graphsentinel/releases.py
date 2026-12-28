"""Writes and opens released models. A release that does not match its manifest is never loaded."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final, Self

import numpy as np
from pydantic import ValidationError

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.detectors import Detector, OnlineDetector
from graphsentinel.contracts.events import UNKNOWN, Operation
from graphsentinel.contracts.history import Direction, HistoryView
from graphsentinel.contracts.monitoring import ColumnReference, DriftReference
from graphsentinel.contracts.releases import Assessment, ReleaseManifest
from graphsentinel.errors import UserError
from graphsentinel.provenance import packages

MANIFEST: Final = "manifest.json"
SEAL: Final = "manifest.sha256"  # the manifest cannot name itself; `sha256sum --check` understands this file
REFERENCE: Final = "drift_reference.json"


class ReleaseError(UserError, ValueError):
    """The folder is not a release that can be trusted."""


def write_release(
    folder: Path,
    detectors: Sequence[Detector[Any]],
    description: Mapping[str, object],
    reference: DriftReference | None = None,
) -> ReleaseManifest:
    """Save one folder per seed, the drift reference and a manifest with the SHA-256 of every file.

    The folder appears whole or it does not appear, and it is never written over.
    """
    if not all(isinstance(detector, OnlineDetector) for detector in detectors):
        raise ReleaseError("only a detector that can score one operation at a time can be released")
    if folder.exists():
        raise ReleaseError(f"{folder} already exists, and a release is never written over another one")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".unfinished-") as unfinished:
        draft = Path(unfinished) / folder.name
        draft.mkdir()
        members = tuple(f"member-{number}" for number in range(len(detectors)))
        for member, detector in zip(members, detectors, strict=True):
            detector.save(draft / member)
        if reference is not None:
            (draft / REFERENCE).write_text(reference.model_dump_json(indent=2), encoding="utf-8")
        manifest = ReleaseManifest.model_validate(
            {**description, "members": members, "files": _digests(draft), "packages": packages()}
        )
        content = manifest.model_dump_json(indent=2).encode()
        (draft / MANIFEST).write_bytes(content)
        (draft / SEAL).write_bytes(_seal(content))
        draft.rename(folder)
    return manifest


def _seal(manifest: bytes) -> bytes:
    return f"{sha256(manifest).hexdigest()}  {MANIFEST}\n".encode()


def _digests(folder: Path) -> dict[str, str]:
    """Return the SHA-256 of every file but the manifest and its seal."""
    found: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_file() and name not in {MANIFEST, SEAL}:
            with path.open("rb") as file:
                found[name] = file_digest(file, "sha256").hexdigest()
    return found


def _checked_manifest(folder: Path) -> ReleaseManifest:
    """Read the manifest of a folder that holds exactly the files that it names, and as they were."""
    path = folder / MANIFEST
    try:
        content, seal = path.read_bytes(), (folder / SEAL).read_bytes()
        if seal != _seal(content):
            raise ReleaseError(f"{path} is not the one that was released")
        manifest = ReleaseManifest.model_validate_json(content)
    except OSError as error:
        raise ReleaseError(f"{error.filename} cannot be read: {error.strerror}") from error
    except ValidationError as error:
        raise ReleaseError(f"this version cannot read {path}: {error}") from error
    found, named = _digests(folder), manifest.files
    wrong = sorted(name for name in {*found, *named} if found.get(name) != named.get(name))
    if wrong:
        raise ReleaseError(f"{folder} does not match its manifest: {', '.join(wrong)}")
    return manifest


@dataclass(frozen=True, slots=True)
class ReleasedModel:
    """The seeds of one released detector, with its calibration."""

    manifest: ReleaseManifest
    members: tuple[OnlineDetector, ...]
    reference: DriftReference | None = None

    @classmethod
    def open(cls, folder: Path) -> Self:
        manifest = _checked_manifest(folder)
        spec = DETECTORS.load(manifest.detector)
        members = [spec.load(folder / member) for member in manifest.members]
        online = tuple(member for member in members if isinstance(member, OnlineDetector))
        if len(online) != len(members):
            raise ReleaseError(f"{folder}: {manifest.detector} cannot score one operation at a time")
        saved = folder / REFERENCE
        reference = DriftReference.model_validate_json(saved.read_bytes()) if saved.exists() else None
        return cls(manifest, online, reference)

    def assess(self, operation: Operation, view: HistoryView) -> Assessment:
        logits = np.array([member.logit(operation, view) for member in self.members])
        calibration = self.manifest.calibration
        every = calibration.probabilities(logits)
        low, high = float(every.min()), float(every.max())
        inputs = self.members[0].inputs(operation, view)
        return Assessment(
            probability=float(calibration.probabilities(logits.mean(keepdims=True))[0]),
            interval=(low, high),
            logits=tuple(logits.tolist()),
            inputs=inputs,
            warnings=self._warnings(operation, view, inputs, low, high),
        )

    def _warnings(
        self, operation: Operation, view: HistoryView, inputs: Mapping[str, float], low: float, high: float
    ) -> tuple[str, ...]:
        columns = self.reference.columns if self.reference else dict[str, ColumnReference]()
        checks = {
            "unknown_currency": UNKNOWN in {operation.currency_paid, operation.currency_received},
            "unknown_payment_format": operation.payment_format == UNKNOWN,
            "no_history": all(
                view.last(account, direction) is None
                for account in (operation.payer, operation.payee)
                for direction in Direction
            ),
            "outside_training_range": any(
                not math.isnan(value) and not columns[name].seen.contains(value)
                for name, value in inputs.items()
                if name in columns
            ),
            "threshold_inside_interval": low < self.manifest.policy.threshold <= high,
        }
        return tuple(name for name, found in checks.items() if found)

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        """Average the contributions of the seeds, in units of the uncalibrated logit."""
        rows = [member.contributions(operation, view) for member in self.members]
        return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
