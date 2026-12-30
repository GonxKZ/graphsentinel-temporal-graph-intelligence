"""Opens the test period once: only for a file that was locked, committed and never answered before."""

import shutil
import subprocess
from collections.abc import Iterable, Iterator
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from graphsentinel.contracts.releases import Commit, Sha256
from graphsentinel.contracts.timing import Strict
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.plan import EXPERIMENTS, Place, checked
from graphsentinel.evaluation.results import ExperimentResult

FINAL: Final = "final"  # the area of the experiments that read the test
_LOCK: Final = f"{EXPERIMENTS}/lock.json"


class LockError(ExperimentError):
    """The test period stays closed."""


class Entry(Strict):
    file: str  # from the root of the repository
    sha256: Sha256
    commit: Commit  # that already held the file
    locked_on: date
    reason: str | None  # why the test had to be opened again; the first time there is none


class Lock(Strict):
    entries: tuple[Entry, ...] = ()


def lock(root: Path, reason: str | None = None) -> tuple[Entry, ...]:
    """Write down the hash of every final experiment that is new, and return the new entries.

    What was locked stays there. Once there is something, adding more needs a reason.
    """
    held = _read(root)
    known = {(one.file, one.sha256) for one in held.entries}
    files = [
        f"{EXPERIMENTS}/{FINAL}/{path.name}" for path in sorted((root / EXPERIMENTS / FINAL).glob("*.toml"))
    ]
    new = [(file, digest) for file in files if (file, digest := _digest(root / file)) not in known]
    if not new:
        raise LockError(f"there is nothing new in {EXPERIMENTS}/{FINAL} to lock")
    for file, _ in new:
        checked(Place.of(root / file))  # once it is locked, nobody can put it right
    if held.entries and not reason:
        raise LockError("something is already locked: say why more is needed with `--reason`")
    if unsaved := _unsaved(root, *(file for file, _ in new)):
        raise LockError(f"commit it before it is locked: {', '.join(unsaved)}")
    commit = _git(root, "rev-parse", "HEAD").strip()
    today = datetime.now(UTC).date()
    entries = tuple(
        Entry(file=file, sha256=digest, commit=commit, locked_on=today, reason=reason) for file, digest in new
    )
    whole = Lock(entries=(*held.entries, *entries))
    (root / _LOCK).write_text(whole.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return entries


def allowed(place: Place, others: Iterable[Place], results: Path) -> str:
    """Return the commit that locked this experiment, or refuse to open the test for it.

    The others are those that it compares itself with. They are scored too, so they have to be locked,
    but they may already have an answer.
    """
    root = place.root
    if not (root / _LOCK).exists():
        raise LockError(
            f"nothing is locked: commit {place.file} and then use `graphsentinel experiments lock`"
        )
    files = {one.file: _digest(one.path) for one in (place, *others)}
    if unsaved := _unsaved(root, *files, _LOCK):
        raise LockError(f"the test is not opened with changes that are in no commit: {', '.join(unsaved)}")
    held = {(one.file, one.sha256) for one in _read(root).entries}
    for file, digest in files.items():
        if (file, digest) not in held:
            raise LockError(f"{file} is not in {_LOCK} as it is now: `graphsentinel experiments lock`")
    for path in sorted(results.rglob("*.json")):
        if path == results / place.area / f"{place.name}.json" or files[place.file] in _answered(path):
            raise LockError(f"the test was already opened for {place}: the answer is in {path}")
    return _git(root, "log", "-1", "--format=%H", "--", _LOCK).strip()


def _answered(path: Path) -> Iterator[str]:
    """Give the hash of the file that a result answers, if it is the result of an experiment."""
    try:
        yield ExperimentResult.model_validate_json(path.read_bytes()).file_sha256
    except ValidationError:
        return


def _read(root: Path) -> Lock:
    path = root / _LOCK
    if not path.exists():
        return Lock()
    try:
        return Lock.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise LockError(f"{path} is not a lock: {error}") from error


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _unsaved(root: Path, *files: str) -> list[str]:
    """List those that have changed since the last commit, and those that are in none."""
    changed = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *files).splitlines()
    held = _git(root, "ls-files", "--", *files).splitlines()
    return sorted({line[3:] for line in changed} | {one for one in files if one not in held})


def _git(root: Path, *arguments: str) -> str:
    program = shutil.which("git")
    if program is None:
        raise LockError("without Git nobody can tell what was locked before the test")
    done = subprocess.run([program, *arguments], cwd=root, capture_output=True, text=True, check=False)
    if done.returncode:
        raise LockError(f"Git cannot tell what was locked before the test: {done.stderr.strip()}")
    return done.stdout
