"""Finds the links of the documents that lead nowhere inside the repository."""

import re
from collections.abc import Iterator, Mapping
from pathlib import PurePosixPath
from posixpath import normpath
from urllib.parse import unquote

LINK = re.compile(r"""!?\[[^\]]*\]\(\s*<?([^)\s>]+)|<(?:a|img|source)\b[^>]*?(?:href|src|srcset)="([^"]+)""")
CODE = re.compile(r"^(```|~~~).*?^\1|`[^`\n]+`", re.MULTILINE | re.DOTALL)
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$", re.MULTILINE)


def anchors(text: str) -> set[str]:
    """Return the anchors that GitHub gives to the headings of a document."""
    fenced = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
    found: dict[str, int] = {}
    names: set[str] = set()
    for title in HEADING.findall(fenced.sub("", text)):
        plain = re.sub(r"\[([^\]]*)\]\([^)]*\)|[`*]", r"\1", title)
        name = re.sub(r"[^\w\- ]", "", plain.lower()).replace(" ", "-")
        times = found.get(name, 0)
        found[name] = times + 1
        names.add(f"{name}-{times}" if times else name)
    return names


def broken_links(documents: Mapping[str, str], files: set[str]) -> Iterator[str]:
    """List the relative links of `documents` that have no file of the repository, or no heading, behind."""
    folders = {str(parent) for name in files for parent in PurePosixPath(name).parents}
    for name, text in documents.items():
        for markdown, html in LINK.findall(CODE.sub("", text)):
            target = markdown or html
            if re.match(r"[a-z][a-z0-9+.-]*:", target):
                continue
            path, _, anchor = unquote(target).partition("#")
            start = "" if path.startswith("/") else str(PurePosixPath(name).parent)
            place = normpath(f"{start}/{path}".lstrip("/")) if path else name
            exists = place in files or place in folders
            if not exists or (anchor and place in documents and anchor not in anchors(documents[place])):
                yield f"{name}: {target}"
