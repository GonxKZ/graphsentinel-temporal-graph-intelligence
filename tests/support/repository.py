"""Questions about the repository itself: what Git holds and what it leaves out."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=False)


def held(*patterns: str) -> set[str]:
    """Return the files that Git holds or would take, relative to the root: all but the ignored ones."""
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *patterns)
    assert listed.returncode == 0, listed.stderr
    return set(listed.stdout.split("\0")) - {""}
