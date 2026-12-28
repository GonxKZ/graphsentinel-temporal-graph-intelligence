"""Every command that is found answers `--help` at once, without loading what it will need to work."""

import json
import pkgutil
import subprocess
import sys

import pytest

from graphsentinel import commands

NAMES = [module.name for module in pkgutil.iter_modules(commands.__path__) if module.name[0] != "_"]
PROGRAM = """
import json, sys
from graphsentinel.cli import main
try:
    main([sys.argv[1], "--help"])
except SystemExit as end:
    print(json.dumps({"code": end.code, "modules": sorted(sys.modules)}))
"""


@pytest.mark.parametrize("name", NAMES)
def test_its_help_loads_nothing_heavy(name: str) -> None:
    done = subprocess.run([sys.executable, "-c", PROGRAM, name], capture_output=True, text=True, check=True)
    *shown, last = done.stdout.splitlines()
    answer = json.loads(last)
    assert answer["code"] == 0
    assert shown[0].startswith(f"usage: graphsentinel {name}")
    assert not {"numpy", "polars", "scipy", "sklearn", "torch", "xgboost"} & set(answer["modules"])
