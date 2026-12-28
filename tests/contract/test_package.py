"""The code in the folder, the code in Git and the code in the built package have to be the same."""

import subprocess
import zipfile
from pathlib import Path

import pytest

from tests.support.repository import ROOT, git, tracked


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("data/downloads/elliptic.zip", True),
        ("data/tables/edges.csv", True),
        ("src/graphsentinel/data/sources/anything.py", False),
        ("src/graphsentinel/data/catalogue/anything.toml", False),
        ("tests/unit/data/test_anything.py", False),
    ],
)
def test_only_the_data_folder_of_the_root_is_ignored(path: str, ignored: bool) -> None:
    assert (git("check-ignore", "--no-index", "--quiet", path).returncode == 0) is ignored


def test_git_holds_every_module() -> None:
    package = ROOT / "src" / "graphsentinel"
    on_disk = {path.relative_to(ROOT).as_posix() for path in package.rglob("*.py")}
    assert on_disk == {path for path in tracked("src/graphsentinel") if path.endswith(".py")}


def test_the_built_package_carries_what_git_holds(tmp_path: Path) -> None:
    subprocess.run(["uv", "build", "--quiet", "--out-dir", tmp_path], cwd=ROOT, check=True)
    (wheel,) = tmp_path.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        carried = {name for name in archive.namelist() if name.startswith("graphsentinel/")}
    files = {name for name in carried if not name.endswith("/")}
    assert files == {path.removeprefix("src/") for path in tracked("src/graphsentinel")}
