"""Which parts of the package may import which others, read from the `import` lines of every module."""

import ast
import json
import subprocess
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

from graphsentinel.data.synthetic import synthetic_events
from tests.support.releases import released
from tests.support.repository import ROOT

SERVED = {"graphsentinel.nn", "graphsentinel.detectors", "graphsentinel.evaluation", "torch"}
FORBIDDEN = {
    "graph": {"graphsentinel.nn", "graphsentinel.detectors"},  # it knows the past, not the models
    "nn": {"graphsentinel.detectors"},
    "signals": {"graphsentinel.store", "graphsentinel.service"},
    "explain": {"graphsentinel.store", "graphsentinel.service"},
    "monitoring": {"graphsentinel.store", "graphsentinel.service"},
    "store": SERVED,  # a tree and a network are served with the same code, and trees without PyTorch
    "service": SERVED,
    "console": SERVED,
}


def imports(path: Path, folder: Path) -> set[str]:
    """Return what a module imports, by its full name, also inside functions and only for the types."""
    package = ".".join(("graphsentinel", *path.relative_to(folder).parent.parts))
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {one.name for one in node.names}
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            found |= {f"{source}.{one.name}" for one in node.names}
    return found


def allowed_in_contracts(name: str) -> bool:
    return name.split(".")[0] in {"numpy", "pydantic", *sys.stdlib_module_names} or inside(
        name, "graphsentinel.contracts"
    )


def inside(name: str, package: str) -> bool:
    return f"{name}.".startswith(f"{package}.")


def broken(folder: Path) -> Iterator[str]:
    """List every import that a rule forbids, in the package that is in `folder`."""
    for path in sorted(folder.rglob("*.py")):
        module = path.relative_to(folder)
        for name in sorted(imports(path, folder)):
            wrong = any(inside(name, one) for one in FORBIDDEN.get(module.parts[0], ()))
            wrong |= module.parts[0] == "contracts" and not allowed_in_contracts(name)
            wrong |= inside(name, "torch_geometric") and module != Path("nn/_pyg.py")
            if wrong:
                yield f"{module} imports {name}"


def test_no_module_imports_what_it_should_not_know() -> None:
    assert list(broken(ROOT / "src" / "graphsentinel")) == []


@pytest.mark.parametrize(
    ("module", "line", "name"),
    [
        ("contracts/events.py", "import polars", "polars"),
        ("contracts/events.py", "from graphsentinel.graph import memory", "graphsentinel.graph.memory"),
        ("contracts/events.py", "from ..settings import read", "graphsentinel.settings.read"),
        ("graph/shape.py", "import graphsentinel.nn.layers", "graphsentinel.nn.layers"),
        ("nn/training.py", "from graphsentinel import detectors", "graphsentinel.detectors"),
        ("signals/risk.py", "from ..store import history", "graphsentinel.store.history"),
        ("explain/rankers/random.py", "from ...service import cases", "graphsentinel.service.cases"),
        ("monitoring/drift.py", "import graphsentinel.store", "graphsentinel.store"),
        ("store/history.py", "def f():\n    import torch.nn", "torch.nn"),
        (
            "service/routes/cases.py",
            "from graphsentinel.evaluation import costs",
            "graphsentinel.evaluation.costs",
        ),
        (
            "console/pages.py",
            "from graphsentinel.detectors.tgn import SPEC",
            "graphsentinel.detectors.tgn.SPEC",
        ),
        ("nn/layers/gin.py", "from torch_geometric.nn import GINConv", "torch_geometric.nn.GINConv"),
    ],
)
def test_a_module_that_breaks_a_rule_is_named(module: str, line: str, name: str, tmp_path: Path) -> None:
    path = tmp_path / module
    path.parent.mkdir(parents=True)
    path.write_text(f"{line}\n", encoding="utf-8")
    assert list(broken(tmp_path)) == [f"{module} imports {name}"]


def test_what_the_rules_allow_is_not_named(tmp_path: Path) -> None:
    for module, line in (
        ("contracts/events.py", "import json\nimport numpy as np\nfrom .labels import Labels"),
        ("nn/_pyg.py", "from torch_geometric.nn import GINConv"),
        ("graph/trees.py", "import torch"),
        ("service/analysis.py", "from graphsentinel import releases, signals"),
        ("detectors/tgn.py", "from graphsentinel.nn import training"),
        ("explain/networks.py", "from graphsentinel.nn import graphs"),
    ):
        path = tmp_path / module
        path.parent.mkdir(parents=True)
        path.write_text(f"{line}\n", encoding="utf-8")
    assert list(broken(tmp_path)) == []


def test_serving_trees_never_loads_pytorch_and_talks_to_nobody(tmp_path: Path) -> None:
    log = synthetic_events(0, events=3000).log
    program = """
import json, sys

def refuse(event, _):
    if event.startswith("socket."):
        raise PermissionError(event)

sys.addaudithook(refuse)
from pathlib import Path
from graphsentinel.contracts.events import Operation
from graphsentinel.explain.occlusion import explain
from graphsentinel.graph.empty import NoHistory
from graphsentinel.releases import ReleasedModel
model = ReleasedModel.open(Path(sys.argv[1]))
explain(model, Operation(1, 0, 1, 100, 1, 1, 1), NoHistory(1))
print(json.dumps(sorted(sys.modules)))
"""
    folder = released(log, tmp_path / "release")
    done = subprocess.run([sys.executable, "-c", program, folder], capture_output=True, text=True, check=True)
    loaded = set(json.loads(done.stdout))
    assert "xgboost" in loaded
    assert "torch" not in loaded
