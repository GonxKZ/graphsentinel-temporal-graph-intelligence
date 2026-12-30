"""The tables and figures of the documents are what the results say, and what nobody may publish stays out."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from graphsentinel.components import DATASETS
from graphsentinel.contracts.runs import Table
from graphsentinel.contracts.timing import Period
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.metrics import METRICS
from graphsentinel.evaluation.report import Report
from graphsentinel.evaluation.results import ExperimentResult
from graphsentinel.evaluation.runner import Runner
from graphsentinel.evaluation.tables import FIGURES, TABLES, as_table
from graphsentinel.evaluation.wording import ANSWER, METRIC, cell, measure, number, when
from graphsentinel.provenance import Clock
from tests.unit.evaluation.folders import SMALL, experiment


@pytest.fixture(scope="module")
def answered(tmp_path_factory: pytest.TempPathFactory) -> ExperimentResult:
    """Run the small experiment once for all the tests of this module."""
    root = tmp_path_factory.mktemp("answered")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GRAPHSENTINEL_DATA", str(root / "data"))
        return Runner().run(experiment(root), lambda _: None)[0]


@pytest.fixture
def repository(tmp_path: Path, answered: ExperimentResult) -> Path:
    """A repository with that result, a table and a document without marks."""
    experiment(tmp_path)
    keep(tmp_path, "area/small", answered)
    keep(tmp_path, "area/latency", table(("clients", "p95_ms"), [(1, 12.5), (4, 30.25)]))
    document(tmp_path, "Nothing yet.")
    return tmp_path


def keep(root: Path, name: str, result: ExperimentResult | Table) -> None:
    path = root / "results" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(), encoding="utf-8")


def table(columns: tuple[str, ...], rows: list[tuple[Any, ...]]) -> Table:
    return Table(name="latency", provenance=Clock.start().stop(), columns=columns, rows=tuple(rows))


def document(root: Path, *asked: str) -> Path:
    path = root / "docs" / "resultados" / "small.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    marks = "\n\n".join(f"Before.\n\n<!-- report: {one} -->\n<!-- /report -->\n\nAfter." for one in asked)
    path.write_text(f"# Results\n\n{marks}\n", encoding="utf-8")
    return path


ALL = (
    "summary area/small metrics=average_precision,brier",
    "windows area/small",
    "seeds area/small metric=f1",
    "card area/small variant=neighbours",
    "strata area/small by=stretch",
    "strata area/small by=neighbours variants=alone",
    "comparisons area/small",
    "table area/latency",
    "table area/small columns=variant,seed,hops,average_precision",
    "over-time area/small file=figuras/small-over-time.svg",
    "estimates area/small file=figuras/small-estimates.svg",
    "differences area/small file=figuras/small-differences.svg",
    "lines area/small x=hops y=average_precision,roc_auc file=figuras/small-hops.svg",
    "lines area/latency x=clients y=p95_ms title=Latencia_por_cliente file=figuras/small-latency.svg",
)


def test_every_kind_is_written_and_then_nothing_is_wrong(repository: Path) -> None:
    path = document(repository, *ALL)
    assert {one.split()[0] for one in ALL} == {*TABLES, *FIGURES}
    assert len(Report(repository).wrong()) == len(ALL)
    changed = Report(repository).write()
    assert changed[0] == path
    assert len(changed) == 1 + sum("file=" in one for one in ALL)
    assert Report(repository).wrong() == []
    assert Report(repository).write() == []
    text = path.read_text(encoding="utf-8")
    assert text.count("Before.") == text.count("After.") == len(ALL)
    assert "| `neighbours` | pasos 5–6 y 7–8 |" in text


def test_the_tables_say_what_the_result_says(repository: Path, answered: ExperimentResult) -> None:
    path = document(repository, "seeds area/small variants=alone", "comparisons area/small")
    Report(repository).write()
    text = path.read_text(encoding="utf-8")
    alone = next(one for one in answered.variants if one.variant == "alone")
    cells = [*alone.by_seed, alone.ensemble]
    row = " | ".join(number(card.metrics["average_precision"]) for card in cells)
    assert f"| `alone` | pasos 5–6 | {row} |" in text
    (asked,) = answered.comparisons
    assert (
        f"| Do the neighbours help? | `neighbours` gana a `alone` | {ANSWER[asked.answer]} | AP ↑ | " in text
    )
    assert f"| {number(asked.difference, signed=True)} [" in text


def test_the_windows_of_the_test_are_never_averaged(answered: ExperimentResult) -> None:
    assert "| `alone` | pasos 5–6 y 7–8 |" in TABLES["summary"](answered)
    text = TABLES["summary"](answered.model_copy(update={"partition": "test"}))
    assert "| `alone` | pasos 5–6 |" in text
    assert "| `alone` | pasos 7–8 |" in text


def test_a_single_seed_has_no_deviation(answered: ExperimentResult) -> None:
    alone = tuple(one.model_copy(update={"by_seed": one.by_seed[:1]}) for one in answered.variants)
    assert " ± " in TABLES["windows"](answered)
    assert "±" not in TABLES["windows"](answered.model_copy(update={"variants": alone}))


def test_a_table_changed_by_hand_is_found(repository: Path) -> None:
    path = document(repository, "windows area/small", "comparisons area/small")
    Report(repository).write()
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("| `alone` | 0,", "| `alone` | 1,", 1), encoding="utf-8")
    assert Report(repository).wrong() == [f"{path}: windows area/small"]
    assert Report(repository).write() == [path]
    assert path.read_text(encoding="utf-8") == text


def test_a_result_that_changes_is_found(repository: Path, answered: ExperimentResult) -> None:
    document(repository, "windows area/small", "estimates area/small file=small.svg")
    Report(repository).write()
    (first, *rest) = answered.estimates
    keep(
        repository,
        "area/small",
        answered.model_copy(update={"estimates": (first.model_copy(update={"value": 0.5}), *rest)}),
    )
    (found,) = Report(repository).wrong()
    assert found.endswith("estimates area/small file=small.svg")


def test_a_figure_changed_by_hand_is_found(repository: Path) -> None:
    path = document(repository, "differences area/small file=small.svg")
    Report(repository).write()
    figure = path.parent / "small.svg"
    text = figure.read_text(encoding="utf-8")
    assert "<svg " in text
    figure.write_text(text.replace("<g ", "<g opacity='0' ", 1), encoding="utf-8")
    assert len(Report(repository).wrong()) == 1
    figure.unlink()
    assert len(Report(repository).wrong()) == 1


def test_a_result_whose_question_has_changed_is_refused(repository: Path) -> None:
    experiment(repository, text=SMALL.replace("hops = 1", "hops = 2"))
    with pytest.raises(ExperimentError, match="no longer asks"):
        Report(repository)


@pytest.mark.parametrize(
    ("asked", "message"),
    [
        ("magic area/small", "no 'magic'"),
        ("windows", "kind and a result"),
        ("windows area/missing", "no results/area/missing.json"),
        ("windows area/small colour=red", "colour"),
        ("windows area/small metric=magic", "magic"),
        ("windows area/small variants=nobody", "no variant called nobody"),
        ("strata area/small by=degree", "not split by degree"),
        ("windows area/latency", "not the result of an experiment"),
        ("table area/latency columns=p99_ms", "no column 'p99_ms'"),
        ("estimates area/small", "needs `file=<name>.svg`"),
        ("estimates area/small file=small.png", "needs `file=<name>.svg`"),
        ("estimates area/small file=../../../small.svg", "out of the repository"),
        ("estimates area/small file=/small.svg", "out of the repository"),
        ("lines area/small x=start y=f1 by=average_precision file=a.svg", "cannot be told apart"),
        ("comparisons area/small family=h9", "nothing to put"),
        ("differences area/small family=h9 file=a.svg", "one scale"),
        ("estimates area/small metric=roc_auc file=a.svg", "has no interval"),
        ("over-time area/small metric=f1_over_time file=a.svg", "no step or day defines f1_over_time"),
    ],
)
def test_a_mark_that_asks_for_something_else_is_refused(asked: str, message: str, repository: Path) -> None:
    document(repository, asked)
    with pytest.raises(ExperimentError, match=message):
        Report(repository).write()


def test_a_file_that_is_not_a_result_is_refused(repository: Path) -> None:
    (repository / "results" / "area" / "broken.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ExperimentError, match="neither the result of an experiment nor a table"):
        Report(repository)


def test_a_document_that_is_not_there_is_named(repository: Path) -> None:
    with pytest.raises(ExperimentError, match=r"nothing\.md: No such file"):
        Report(repository).write([repository / "nothing.md"])


def test_a_folder_without_documents_is_not_a_repository_where_all_is_right(tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match="no documents here"):
        Report(tmp_path).wrong()


def test_a_mark_that_nobody_closes_is_refused(repository: Path) -> None:
    path = document(repository, "windows area/small", "comparisons area/small")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("<!-- /report -->\n", "", 1), encoding="utf-8")
    with pytest.raises(ExperimentError, match="nothing closes `windows"):
        Report(repository).write()


@pytest.mark.parametrize(
    ("columns", "row", "allowed"),
    [
        (("dataset", "transaction", "ap"), ("synthetic_transactions", 7, 0.5), True),
        (("dataset", "transaction", "ap"), ("private", 7, 0.5), False),
        (("dataset", "Payer account", "ap"), ("private", 7, 0.5), False),
        (("dataset", "tx_id", "ap"), ("private", 7, 0.5), False),
        (("dataset", "valid", "ap"), ("private", 7, 0.5), True),
        (("transaction", "ap"), (7, 0.5), False),  # nobody knows whose they are
        (("dataset", "transactions", "ap"), ("private", 203769, 0.5), True),  # it counts them
    ],
)
def test_rows_leave_this_machine_only_if_their_licence_lets_them(
    columns: tuple[str, ...],
    row: tuple[Any, ...],
    allowed: bool,
    repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = DATASETS.load("synthetic_transactions")
    private = replace(source, publication=replace(source.publication, licence="CC BY-NC-ND 4.0", rows=False))

    def load(name: str) -> Any:
        return private if name == "private" else source

    monkeypatch.setattr("graphsentinel.evaluation.report.DATASETS", SimpleNamespace(load=load))
    keep(repository, "area/cases", table(columns, [row]))
    document(repository, "table area/cases")
    if allowed:
        assert len(Report(repository).write()) == 1
        return
    with pytest.raises(ExperimentError, match=r"cases\.json"):
        Report(repository)


def test_a_training_is_a_row_with_all_that_was_measured(answered: ExperimentResult) -> None:
    found = as_table(answered)
    assert len(found.rows) == 8
    first = dict(zip(found.columns, found.rows[0], strict=True))
    by_hand = answered.variants[0].by_seed[0].metrics["average_precision"]
    assert (first["variant"], first["start"], first["seed"], first["hops"]) == ("neighbours", 5, 0, 1)
    assert first["average_precision"] == by_hand
    assert "trees" not in found.columns  # it holds several settings, and a cell only one


def test_a_parameter_that_is_true_or_false_is_told_with_a_word(answered: ExperimentResult) -> None:
    runs = [one.model_copy(update={"params": {"memory": one.seed == 0}}) for one in answered.runs]
    found = as_table(answered.model_copy(update={"runs": tuple(runs)}))
    place = found.columns.index("memory")
    assert [row[place] for row in found.rows[:2]] == ["sí", "no"]


def test_every_metric_has_a_name_in_spanish() -> None:
    assert set(METRIC) == {*METRICS, "expected_share_illicit"}
    assert len(set(METRIC.values())) == len(METRIC)


def test_numbers_are_written_as_in_spanish() -> None:
    assert [number(1234.5678, 2), number(-0.0004), number(-0.0126), number(0.5, signed=True)] == [
        "1.234,57",
        "0,000",
        "−0,013",
        "+0,500",
    ]
    assert [cell(one) for one in (None, 12500, 0.0001234, 1234.6, 0.0, "a|\n b")] == [
        "—",
        "12.500",
        "0,000123",
        "1.235",
        "0",
        "a\\| b",  # neither a bar nor a new line breaks the table
    ]
    assert [measure("share_illicit", 0.0151), measure("illicit", 93), measure("brier", None)] == [
        "1,5 %",
        "93",
        "—",
    ]


def test_windows_are_named_by_their_steps_or_by_their_days() -> None:
    def scoring(start: int, end: int) -> Period:
        return Period(train_start=100, train_end=start, score_start=start, score_end=end)

    assert when(scoring(105, 106), daily=False) == "paso 105"
    assert when(scoring(105, 107), daily=False) == "pasos 105–106"
    assert when(scoring(105, 107), scoring(107, 109), daily=False) == "pasos 105–106 y 107–108"
    days = [scoring(100 + 1440 * day, 100 + 1440 * (day + 1)) for day in (4, 5, 6)]
    assert when(days[0], daily=True) == "día 5"  # counted from the first one of the data
    assert when(*days, daily=True) == "días 5, 6 y 7"
    assert when(scoring(100 + 1440, 100 + 3 * 1440), daily=True) == "días 2–3"


def test_the_command_tells_what_is_wrong(
    repository: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from graphsentinel.cli import main

    path = document(repository, "windows area/small")
    monkeypatch.chdir(repository)
    (repository / "README.md").write_text("# Nothing\n", encoding="utf-8")
    assert main(["report", "--check"]) == 1
    assert "windows area/small: it is not what the results say" in capsys.readouterr().err
    assert main(["report", str(path)]) == 0
    assert main(["report", "--check"]) == 0
    assert json.loads((repository / "results/area/small.json").read_text(encoding="utf-8"))["dataset"]
