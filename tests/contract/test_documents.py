"""What the documents say of the program is what the program does."""

import re
from pathlib import Path

import numpy as np

from graphsentinel.components import DATASETS
from graphsentinel.contracts.datasets import LoadOptions, World
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from tests.contract.test_workflows import WORKFLOWS
from tests.support.repository import ROOT


def spanish(value: float | np.int_, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def known(world: World) -> tuple[str, str]:
    targets, illicit = world.labels.select(np.arange(len(world)))
    share = 100 * len(targets) / len(world)
    return f"{spanish(len(targets))} ({spanish(share, 1)} %)", spanish(illicit.sum())


def test_the_card_of_the_synthetic_data_counts_what_the_code_makes() -> None:
    data = synthetic_events(SEED)
    log, attempts = data.log, data.truth.attempts
    _, companions = np.unique(log.time, return_counts=True)
    rows = {
        "Operaciones": spanish(len(log)),
        "De blanqueo": f"{len(attempts.event)}, en {len(attempts.kind)} esquemas",
        "Pagos trampa": spanish(data.trap.sum()),
        "Con clase conocida": known(log)[0],
        "De blanqueo, entre las conocidas": known(log)[1],
        "Comparten minuto con otra": spanish(companions[companions > 1].sum()),
        "De una cuenta consigo misma": spanish((log.payer == log.payee).sum()),
    }
    source = DATASETS.load("synthetic_events")
    for name, period in zip(
        ("Validación 1", "Validación 2", "Prueba"), (*source.validation, *source.test), strict=True
    ):
        spans = ((period.train_start, period.train_end), (period.score_start, period.score_end))
        days = [((start - START) // DAY + 1, (end - START) // DAY) for start, end in spans]
        told = [f"{first} a {last}" if first < last else f"{first}" for first, last in days]
        guilty = [log.labels.select(log.between(*span))[1].sum() for span in spans]
        rows[name] = " | ".join([*told, *map(spanish, guilty)])

    graph = DATASETS.load("synthetic_transactions").load(LoadOptions(root=Path()))
    assert isinstance(graph, TransactionGraph)
    rows |= {
        "Transacciones": spanish(len(graph)),
        "Aristas": spanish(len(graph.spent)),
        "Con clase conocida entre ellas": known(graph)[0],
        "Ilícitas, entre las conocidas": known(graph)[1],
    }
    card = (ROOT / "docs/datos/sinteticos.md").read_text(encoding="utf-8")
    assert [row for name, value in rows.items() if (row := f"| {name} | {value} |") not in card] == []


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
