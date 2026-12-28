"""The CI: nothing gets past `required`, and a release is what its tag, its package and its notes say."""

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.support.repository import ROOT, held

WORKFLOWS = {
    path: yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    for path in sorted(held(".github/workflows/*.yml"))
}
CI = ".github/workflows/ci.yml"
RELEASE = ".github/workflows/release.yml"

CHANGELOG = """# Changelog

## [Unreleased]

- What nobody has released yet.

## [0.2.0] - 2027-02-01

- What the second version brings.

## [0.1.0] - 2027-01-01

- What the first one brought.
"""


def accepts(script: str, folder: Path = ROOT, **variables: str) -> bool:
    """Run a step as GitHub does, and tell whether it lets the job go on."""
    program = ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script]
    environment = {"PATH": os.environ["PATH"], **variables}
    done = subprocess.run(program, cwd=folder, env=environment, capture_output=True, check=False)
    return done.returncode == 0


def test_required_waits_for_every_other_job() -> None:
    jobs = WORKFLOWS[CI]["jobs"]
    assert set(jobs["required"]["needs"]) == set(jobs) - {"required"}
    assert jobs["required"]["if"] == "always()"  # or GitHub skips it, and a skipped check lets everything in


@pytest.mark.parametrize(
    ("results", "accepted"),
    [
        ("success success success", True),
        ("success failure success", False),
        ("success success cancelled", False),
        ("skipped success success", False),
        ("", False),
    ],
)
def test_required_accepts_nothing_but_success(results: str, accepted: bool) -> None:
    (step,) = WORKFLOWS[CI]["jobs"]["required"]["steps"]
    assert accepts(step["run"], RESULTS=results) is accepted


def test_security_and_integration_are_part_of_it() -> None:
    called = {job["uses"] for job in WORKFLOWS[CI]["jobs"].values() if "uses" in job}
    assert called == {"./.github/workflows/security.yml", "./.github/workflows/integration.yml"}


@pytest.mark.parametrize("path", WORKFLOWS)
def test_no_job_can_write_by_default_or_run_for_hours(path: str) -> None:
    workflow = WORKFLOWS[path]
    assert workflow["permissions"] == {"contents": "read"}
    for name, job in workflow["jobs"].items():
        assert "uses" in job or job["timeout-minutes"] <= 10, name


def test_the_ci_gives_every_order_of_the_readme() -> None:
    blocks = re.findall(r"^```bash\n(.*?)^```", (ROOT / "README.md").read_text(encoding="utf-8"), re.M | re.S)
    told = {line.partition("  #")[0].strip() for block in blocks for line in block.splitlines()}
    told = {order for order in told if order and not order.startswith(("git clone ", "cd "))}
    steps = [
        step for flow in WORKFLOWS.values() for job in flow["jobs"].values() for step in job.get("steps", [])
    ]
    given = {line.strip() for step in steps for line in step.get("run", "").splitlines()}
    assert "make demo" in told
    assert told - given == set()


@pytest.mark.parametrize(
    ("tag", "notes"), [("v0.2.0", "- What the second version brings."), ("v0.1.0", None), ("v0.2", None)]
)
def test_a_release_needs_its_package_and_its_notes(tag: str, notes: str | None, tmp_path: Path) -> None:
    steps = WORKFLOWS[RELEASE]["jobs"]["publish"]["steps"]
    (script,) = (step["run"] for step in steps if "CHANGELOG.md" in step.get("run", ""))
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "graphsentinel-0.2.0-py3-none-any.whl").touch()
    assert accepts(script, tmp_path, TAG=tag) is (notes is not None)
    if notes:
        assert (tmp_path / "notes.md").read_text(encoding="utf-8").strip() == notes
