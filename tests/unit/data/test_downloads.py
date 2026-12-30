"""An original file is downloaded once, and nobody reads one that is not what the catalogue says."""

import io
from collections.abc import Callable, Mapping
from email.message import Message
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO
from urllib.request import HTTPSHandler, Request
from urllib.response import addinfourl

import pytest

from graphsentinel.data import DataError
from graphsentinel.data.downloads import RemoteFile, obtain

CONTENT = b"txId,class\n1,unknown\n"
ADDRESS = "https://example.org/classes.csv"
FILE = RemoteFile(path="net/classes.csv", url=ADDRESS, size=len(CONTENT), sha256=sha256(CONTENT).hexdigest())

type Page = tuple[int, bytes | BinaryIO, Mapping[str, str]]
type Serve = Callable[[Mapping[str, Page]], list[str]]


class Answer(addinfourl):
    msg = "said by the test"  # what `urllib` tells of an error


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Serve:
    """Stand for the network, and only for it: what comes from an address, and the addresses asked for."""

    def start(pages: Mapping[str, Page]) -> list[str]:
        asked: list[str] = []

        def answer(_: HTTPSHandler, request: Request) -> addinfourl:
            asked.append(request.full_url)
            code, body, headers = pages[request.full_url]
            message = Message()
            for name, value in headers.items():
                message[name] = value
            content = io.BytesIO(body) if isinstance(body, bytes) else body
            return Answer(content, message, request.full_url, code)

        monkeypatch.setattr(HTTPSHandler, "https_open", answer)
        return asked

    return start


def _files(folder: Path) -> list[str]:
    return [str(path.relative_to(folder)) for path in folder.rglob("*") if not path.is_dir()]


def test_a_missing_file_is_downloaded_once(tmp_path: Path, serve: Serve) -> None:
    asked = serve({ADDRESS: (200, CONTENT, {})})
    for _ in range(2):
        assert obtain(FILE, tmp_path / "downloads").read_bytes() == CONTENT
    assert asked == [ADDRESS]
    assert _files(tmp_path) == ["downloads/net/classes.csv"]


def test_a_copy_that_was_already_there_is_used_through_a_link(tmp_path: Path, serve: Serve) -> None:
    asked = serve({})
    (tmp_path / "net").mkdir()
    (tmp_path / "mine.csv").write_bytes(CONTENT)
    (tmp_path / FILE.path).symlink_to(tmp_path / "mine.csv")
    assert obtain(FILE, tmp_path).read_bytes() == CONTENT
    assert asked == []


def test_an_altered_copy_is_deleted_and_what_it_was_a_link_to_is_not(tmp_path: Path, serve: Serve) -> None:
    asked = serve({ADDRESS: (200, CONTENT, {})})
    (tmp_path / "net").mkdir()
    (tmp_path / "mine.csv").write_bytes(CONTENT.replace(b"1", b"2"))
    (tmp_path / FILE.path).symlink_to(tmp_path / "mine.csv")
    with pytest.raises(DataError, match=r"net/classes\.csv .*deleted"):
        obtain(FILE, tmp_path)
    assert asked == []  # the person decides whether to download it again
    assert _files(tmp_path) == ["mine.csv"]


@pytest.mark.parametrize(
    "body", [CONTENT[:-1], CONTENT.replace(b"1", b"2"), b""], ids=["cut", "altered", "empty"]
)
def test_a_download_that_is_not_the_file_leaves_nothing_behind(
    body: bytes, tmp_path: Path, serve: Serve
) -> None:
    serve({ADDRESS: (200, body, {})})
    with pytest.raises(DataError, match=r"classes\.csv"):
        obtain(FILE, tmp_path)
    assert _files(tmp_path) == []


def test_a_server_that_never_stops_cannot_fill_the_disk(tmp_path: Path, serve: Serve) -> None:
    class Endless(io.BytesIO):
        sent = 0

        def read(self, size: int | None = -1, /) -> bytes:
            assert size is not None
            self.sent += size
            assert 0 <= size <= self.sent <= FILE.size + 1, "it reads more than it needs"
            return b"x" * size

    body = Endless()
    serve({ADDRESS: (200, body, {})})
    with pytest.raises(DataError, match=r"classes\.csv"):
        obtain(FILE, tmp_path)
    assert body.sent == FILE.size + 1
    assert _files(tmp_path) == []


def test_a_redirect_is_followed_to_https(tmp_path: Path, serve: Serve) -> None:
    there = "https://storage.example.org/1"
    asked = serve({ADDRESS: (302, b"", {"Location": there}), there: (200, CONTENT, {})})
    assert obtain(FILE, tmp_path).read_bytes() == CONTENT
    assert asked == [ADDRESS, there]


@pytest.mark.parametrize(
    ("there", "told"),
    [
        ("http://nobody.invalid/1", "unknown url type: http"),
        ("ftp://nobody.invalid/1", "unknown url type: ftp"),
        ("file:///etc/passwd", "not allowed"),
    ],
)
def test_a_redirect_to_anything_else_is_refused(there: str, told: str, tmp_path: Path, serve: Serve) -> None:
    serve({ADDRESS: (302, b"", {"Location": there})})
    with pytest.raises(DataError, match=rf"classes\.csv cannot be downloaded: .*{told}"):
        obtain(FILE, tmp_path)
    assert _files(tmp_path) == []


def test_an_error_of_the_server_is_told_with_the_address(tmp_path: Path, serve: Serve) -> None:
    serve({ADDRESS: (404, b"", {})})
    with pytest.raises(DataError, match=r"https://example\.org/classes\.csv cannot be downloaded: .*404"):
        obtain(FILE, tmp_path)


@pytest.mark.parametrize("change", [{"url": "http://example.org/classes.csv"}, {"path": "../classes.csv"}])
def test_the_catalogue_takes_neither_other_folders_nor_addresses_that_can_be_changed_on_the_way(
    change: dict[str, str],
) -> None:
    (field,) = change
    with pytest.raises(ValueError, match=field):
        RemoteFile.model_validate(FILE.model_dump() | change)


def test_a_file_that_nobody_has_seen_is_only_checked_by_its_size(tmp_path: Path, serve: Serve) -> None:
    unseen = FILE.model_copy(update={"sha256": None})
    serve({ADDRESS: (200, CONTENT[::-1], {})})
    assert obtain(unseen, tmp_path).read_bytes() == CONTENT[::-1]
    serve({ADDRESS: (200, CONTENT[1:], {})})
    with pytest.raises(DataError, match=r"classes\.csv"):
        obtain(unseen, tmp_path / "other")
