"""Where a number comes from: the command, the commit, the versions and the machine."""

import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Final, Self

from graphsentinel.contracts.runs import Hardware, Provenance
from graphsentinel.errors import UserError

VARIABLE: Final = "GRAPHSENTINEL_COMMIT"  # what `git describe` said to whoever built the image


class ProvenanceError(UserError):
    """Nobody knows from which commit this code comes."""


@dataclass(frozen=True, slots=True)
class CodeVersion:
    commit: str
    dirty: bool  # the code had changes that are not in that commit


def code_version(package: Path = Path(__file__).parent) -> CodeVersion | None:
    """Ask Git, or read what was said when the image was built. None when nobody knows."""
    if _git(package, "ls-files", "--error-unmatch", "."):  # or it is installed inside another repository
        commit = _git(package, "rev-parse", "HEAD").strip()
        return CodeVersion(commit, dirty=bool(_git(package, "status", "--porcelain", "--", *_CODE)))
    said = os.environ.get(VARIABLE, "")
    if not said:
        return None
    whole = re.fullmatch(r"([0-9a-f]{40})(-dirty)?", said)
    if whole is None:
        raise ProvenanceError(f"{VARIABLE} has to be a whole commit, and it is {said!r}")
    return CodeVersion(whole[1], dirty=whole[2] is not None)


# What decides a result. The results of one run are new files too, and they do not change the next one.
_CODE: Final = (":/src", ":/pyproject.toml", ":/uv.lock")


def _git(folder: Path, *arguments: str) -> str:
    """Return what Git answers, or nothing when there is no Git or no repository."""
    program = shutil.which("git")
    if program is None:
        return ""
    done = subprocess.run([program, *arguments], cwd=folder, capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else ""


def packages() -> dict[str, str]:
    """Versions of Python and of the direct dependencies that are installed, also those of the extras."""
    found = {"python": platform.python_version()}
    for requirement in metadata.requires("graphsentinel") or ():
        name = re.split(r"[^\w.-]", requirement, maxsplit=1)[0]
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue  # an extra that was not asked for
    return found


def hardware() -> Hardware:
    """Describe what this process can use of the machine."""
    model = re.search(r"model name\s*: (.+)", Path("/proc/cpuinfo").read_text(encoding="utf-8"))
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return Hardware(
        cpu=model[1] if model else platform.machine(),
        threads=len(os.sched_getaffinity(0)),
        memory_gb=round(memory / 1e9, 1),
        gpu=_gpu(),
    )


def _gpu() -> str | None:
    """Name the first NVIDIA card that is not hidden, as its driver calls it. PyTorch is not needed."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
        return None
    for card in sorted(Path("/proc/driver/nvidia/gpus").glob("*/information")):
        model = re.search(r"Model:\s*(.+)", card.read_text(encoding="utf-8"))
        if model:
            return model[1].strip()
    return None


def _command() -> str:
    """Return what was typed, without the name of the user, which the path of a home folder carries."""
    name, *arguments = sys.argv
    home = f"{Path.home()}/"
    return shlex.join([Path(name).name, *(one.replace(home, "~/") for one in arguments)])


@dataclass(frozen=True, slots=True)
class Clock:
    """Starts with the work, when the code is still the one that is running, and stops with it."""

    _provenance: Provenance
    _started: float

    @classmethod
    def start(cls) -> Self:
        code = code_version()
        if code is None:
            raise ProvenanceError(f"a result needs its commit: run it from a checkout, or set {VARIABLE}")
        provenance = Provenance(
            command=_command(),
            commit=code.commit,
            dirty=code.dirty,
            packages=packages(),
            hardware=hardware(),
            started_at=datetime.now(UTC),
            seconds=0,
        )
        return cls(provenance, time.perf_counter())

    def stop(self) -> Provenance:
        return self._provenance.model_copy(update={"seconds": time.perf_counter() - self._started})
