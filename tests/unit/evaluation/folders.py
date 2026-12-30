"""A small experiment over synthetic transactions, in a folder of the test."""

from pathlib import Path

from graphsentinel.settings import data_root

SMALL = """
dataset = "synthetic_transactions"
seeds = [0, 1]
label_delay = 1
strata = ["neighbours", "stretch"]

[[variant]]
name = "neighbours"
detector = "transaction_boosting"
timing = { moment = "close" }
params = { hops = 1, trees = { trees = 10, depth = 3, threads = 1 } }

[[variant]]
name = "alone"
detector = "transaction_boosting"
params = { hops = 0, trees = { trees = 10, depth = 3, threads = 1 } }

[[comparison]]
name = "edges"
question = "Do the neighbours help?"
variant = "neighbours"
against = "alone"
"""


def experiment(root: Path, name: str = "area/small", text: str = SMALL) -> Path:
    path = root / "experiments" / f"{name}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def trainings() -> set[str]:
    """Name the runs that are already done."""
    return {one.name for one in (data_root() / "runs").glob("*") if not one.name.startswith(".")}
