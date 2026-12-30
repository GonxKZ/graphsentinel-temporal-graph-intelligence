"""Brings the original files. Nobody reads one that is not what the catalogue says."""

import logging
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Final
from urllib.request import (
    HTTPDefaultErrorHandler,
    HTTPErrorProcessor,
    HTTPRedirectHandler,
    HTTPSHandler,
    OpenerDirector,
    UnknownHandler,
)

from pydantic import Field, StringConstraints

from graphsentinel.contracts.releases import Sha256
from graphsentinel.contracts.timing import Strict
from graphsentinel.data import UNFINISHED, DataError

_BLOCK: Final = 1024 * 1024
_logger = logging.getLogger(__name__)

# A file below some folder. What has changed is deleted, so nobody may name a file that is anywhere else.
type Inside = Annotated[str, StringConstraints(pattern=r"^\w[\w.-]*(/\w[\w.-]*)*$")]


class RemoteFile(Strict):
    path: Inside  # among the downloads
    url: Annotated[str, StringConstraints(pattern=r"^https://")]
    size: int = Field(gt=0)  # bytes
    sha256: Sha256 | None = None  # None: nobody here has had this file, so only its size can be checked


def obtain(file: RemoteFile, downloads: Path) -> Path:
    """Return where the file is, and download it first if it is missing. An altered one is deleted."""
    path = downloads / file.path
    if path.exists():
        _check(path, file)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=UNFINISHED) as unfinished:
        draft = Path(unfinished) / path.name
        _download(file, draft)
        _check(draft, file)
        return draft.rename(path)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _check(path: Path, file: RemoteFile) -> None:
    size = path.stat().st_size
    if size == file.size and file.sha256 in {None, digest(path)}:
        return
    path.unlink()
    told = f"{size:,} bytes instead of {file.size:,}" if size != file.size else "another SHA-256"
    raise DataError(f"{file.path} is not the file of the catalogue: it has {told}. It has been deleted")


def _download(file: RemoteFile, path: Path) -> None:
    _logger.info("Downloading %s, %.1f MB", file.path, file.size / 1e6)
    left = file.size + 1  # one byte too many is enough to know that it is another file
    try:
        with _https().open(file.url, timeout=60) as answer, path.open("wb") as copy:
            while block := answer.read(min(left, _BLOCK)):
                left -= copy.write(block)
    except (OSError, HTTPException) as error:
        raise DataError(f"{file.url} cannot be downloaded: {error}") from error


def _https() -> OpenerDirector:
    """Open HTTPS and nothing else, also when a server redirects to another address."""
    opener = OpenerDirector()
    for handler in (
        HTTPSHandler(),
        HTTPRedirectHandler(),
        HTTPErrorProcessor(),
        HTTPDefaultErrorHandler(),
        UnknownHandler(),
    ):
        opener.add_handler(handler)
    return opener
