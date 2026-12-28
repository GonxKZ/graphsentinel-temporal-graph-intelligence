"""Questions about the repository itself: what Git holds and what it leaves out."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=False)


def tracked(*patterns: str) -> set[str]:
    """Return the files that Git holds, relative to the root of the repository."""
    listed = git("ls-files", "-z", "--", *patterns)
    assert listed.returncode == 0, listed.stderr
    return set(listed.stdout.split("\0")) - {""}
