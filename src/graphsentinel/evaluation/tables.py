"""Every table and every figure that a document may ask for.

What each function takes after the result are the options of its mark, and all of them are text.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import groupby
from typing import Any, Final

import numpy as np

from graphsentinel.components import DATASETS
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.runs import RunRecord, Table
from graphsentinel.contracts.timing import Period
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.drawings import Drawing, Intervals, Lines, Row, Stroke
from graphsentinel.evaluation.results import ExperimentResult, MetricEstimate, VariantResult
from graphsentinel.evaluation.wording import (
    ANSWER,
    EXPECTS,
    METRIC,
    between,
    cell,
    first,
    group,
    measure,
    number,
    titled,
    when,
)

_YES: Final = {True: "sí", False: "no"}


def _grid(header: Sequence[str], rows: Iterable[Sequence[str]], names: int = 1) -> str:
    """Write a table in Markdown. After the first `names` columns there are numbers."""
    rule = ["---"] * names + ["---:"] * (len(header) - names)
    lines = [header, rule, *rows]
    if not lines[2:]:
        raise ExperimentError("there is nothing to put in the table")
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def _named(metrics: str) -> list[str]:
    names = metrics.split(",")
    if missing := [one for one in names if one not in METRIC]:
        raise ExperimentError(f"nobody measures {', '.join(missing)}")
    return names


def _asked(result: ExperimentResult, variants: str) -> list[VariantResult]:
    """Return the windows of the variants that the mark names, or all of them, in the order of the file."""
    known = {one.variant for one in result.variants}
    wanted = variants.split(",") if variants else known
    if missing := set(wanted) - known:
        raise ExperimentError(f"there is no variant called {', '.join(sorted(missing))}")
    return [one for one in result.variants if one.variant in wanted]


def _daily(result: ExperimentResult) -> bool:
    return DATASETS.load(result.dataset).world is EventLog


def _together(result: ExperimentResult, variants: str) -> Iterator[tuple[str, list[VariantResult]]]:
    """Join the windows of the validation, which repeat a question. Those of the test are never averaged."""
    for name, windows in groupby(_asked(result, variants), key=lambda one: one.variant):
        if result.partition == "validation":
            yield name, list(windows)
        else:
            yield from ((name, [one]) for one in windows)


def _estimate(
    result: ExperimentResult, metric: str, windows: Sequence[VariantResult]
) -> MetricEstimate | None:
    spans = {_span(one.period) for one in windows}
    for one in result.estimates:
        same = (one.variant, one.metric) == (windows[0].variant, metric)
        if same and spans.issuperset(map(_span, one.periods)):
            return one
    return None


def _span(period: Period) -> tuple[int, int]:
    """Name a window by what it scores."""
    return period.score_start, period.score_end


def _summary(result: ExperimentResult, metrics: str = "average_precision", variants: str = "") -> str:
    """Give the mean of windows and seeds, with its interval where there is one."""
    daily, names, rows = _daily(result), _named(metrics), list[list[str]]()
    for name, windows in _together(result, variants):
        row = [f"`{name}`", when(*(one.period for one in windows), daily=daily)]
        for metric in names:
            means = [np.mean(found) for one in windows if (found := _values(one, metric))]
            text = measure(metric, float(np.mean(means)) if means else None)
            if known := _estimate(result, metric, windows):
                text = f"{text} {between(known.interval)}"
            if 0 < len(means) < len(windows):  # the first one has no earlier one to calibrate with
                text = f"{text} ({len(means)} ventana{'s' if means[1:] else ''} de {len(windows)})"
            row.append(text)
        rows.append(row)
    return _grid(["Variante", "Puntúa", *map(titled, names)], rows, names=2)


def _values(one: VariantResult, metric: str) -> list[float]:
    return [card.metrics[metric] for card in one.by_seed if metric in card.metrics]


def _windows(result: ExperimentResult, metric: str = "average_precision", variants: str = "") -> str:
    """Give the mean of the seeds in each window, and how much they differ."""
    windows, daily, (metric,) = _asked(result, variants), _daily(result), _named(metric)
    header = dict(sorted((_span(one.period), when(one.period, daily=daily)) for one in windows))
    rows: list[list[str]] = []
    for name in dict.fromkeys(one.variant for one in windows):
        found = {_span(one.period): _values(one, metric) for one in windows if one.variant == name}
        rows.append([f"`{name}`", *(_spread(metric, found.get(span, [])) for span in header)])
    return _grid([titled(metric), *header.values()], rows)


def _spread(metric: str, values: Sequence[float]) -> str:
    if len(values) < 2:
        return measure(metric, values[0] if values else None)
    return f"{measure(metric, float(np.mean(values)))} ± {measure(metric, float(np.std(values, ddof=1)))}"


def _seeds(result: ExperimentResult, metric: str = "average_precision", variants: str = "") -> str:
    """Give what each seed got, and what the mean of their logits gets, which is what a release says."""
    windows, daily, (metric,) = _asked(result, variants), _daily(result), _named(metric)
    records = _records(result)
    seeds = sorted({records[run].seed for one in windows for run in one.runs})
    rows: list[list[str]] = []
    for one in windows:
        trained = dict.fromkeys(records[run].seed for run in one.runs)
        found = {seed: card.metrics.get(metric) for seed, card in zip(trained, one.by_seed, strict=True)}
        said = [*(found.get(seed) for seed in seeds), one.ensemble.metrics.get(metric)]
        told = [f"`{one.variant}`", when(one.period, daily=daily)]
        rows.append([*told, *(measure(metric, value) for value in said)])
    header = ["Variante", "Puntúa", *(f"Semilla {seed}" for seed in seeds), "Las semillas juntas"]
    return _grid(header, rows, names=2)


def _records(result: ExperimentResult) -> dict[str, RunRecord]:
    return {one.run_sha256: one for one in result.runs}


def _card(result: ExperimentResult, variant: str, metrics: str = "") -> str:
    """Give what the seeds are worth together, metric by metric."""
    windows, daily = _asked(result, variant), _daily(result)
    names = _named(metrics) if metrics else [one for one in METRIC if one in windows[-1].ensemble.metrics]
    rows = [
        [titled(name), *(measure(name, one.ensemble.metrics.get(name)) for one in windows)] for name in names
    ]
    return _grid([f"`{variant}`", *(when(one.period, daily=daily) for one in windows)], rows)


def _strata(
    result: ExperimentResult, by: str, metrics: str = "targets,illicit,average_precision", variants: str = ""
) -> str:
    """Give what the seeds are worth together in each group."""
    daily, names, rows = _daily(result), _named(metrics), list[list[str]]()
    for one in _asked(result, variants):
        for name, found in _groups(one, by).items():
            told = group(name)
            if by == "stretch":
                told = f"{'día' if daily else 'paso'} {first(one.period, daily=daily) + int(name) - 1}"
            values = [measure(metric, found.get(metric)) for metric in names]
            rows.append([f"`{one.variant}`", when(one.period, daily=daily), told, *values])
    return _grid(["Variante", "Puntúa", "Grupo", *map(titled, names)], rows, names=3)


def _groups(one: VariantResult, by: str) -> Mapping[str, Mapping[str, float]]:
    if by not in one.ensemble.strata:
        raise ExperimentError(f"the targets are not split by {by}. Add it to `strata` in the experiment")
    return one.ensemble.strata[by]


def _comparisons(result: ExperimentResult, family: str = "") -> str:
    rows: list[list[str]] = []
    for one in result.comparisons:
        asked = one.asked
        if family and asked.family != family:
            continue
        alone = isinstance(asked.against, float)
        against = cell(asked.against) if alone else f"`{asked.against}`"
        margin = f" por más de {cell(asked.margin)}" if asked.margin else ""
        rows.append(
            [
                cell(asked.question),
                f"`{asked.variant}` {EXPECTS[asked.expects][alone]} {against}{margin}",
                ANSWER[one.answer],
                titled(asked.metric),
                f"{number(one.difference, signed=True)} {between(one.interval, signed=True)}",
                "< 0,001" if one.adjusted_p_value < 0.001 else number(one.adjusted_p_value),
                "{} de {}".format(*one.periods_won),
                number(one.detectable),
            ]
        )
    header = [
        "Pregunta",
        "Se espera",
        "Respuesta",
        "Métrica",
        "Diferencia e intervalo del 95 %",
        "p corregida",
        "Se cumple en",
        "Se habría visto desde",
    ]
    return _grid(header, rows, names=4)


def _table(result: ExperimentResult | Table, columns: str = "") -> str:
    table = as_table(result)
    wanted = columns.split(",") if columns else list(table.columns)
    places = [_column(table, name) for name in wanted]
    return _grid(wanted, [[cell(row[place]) for place in places] for row in table.rows])


def _column(table: Table, name: str) -> int:
    if name not in table.columns:
        raise ExperimentError(f"{table.name} has no column {name!r}, but {', '.join(table.columns)}")
    return table.columns.index(name)


def as_table(result: ExperimentResult | Table) -> Table:
    """Give one row for each training of an experiment, with its parameters and everything measured."""
    if isinstance(result, Table):
        return result
    records, found = _records(result), list[dict[str, Any]]()
    for one in result.variants:
        trained: dict[int, RunRecord] = {}  # with `refit = "every_step"`, the first one of each seed
        for run in one.runs:
            trained.setdefault(records[run].seed, records[run])
        for record, card in zip(trained.values(), one.by_seed, strict=True):
            row: dict[str, Any] = {"variant": one.variant, "start": one.period.score_start}
            row |= {"seed": record.seed, "epochs": record.epochs, "parameters": record.parameters}
            simple = {
                name: _YES[value] if isinstance(value, bool) else value
                for name, value in record.params.items()
                if not isinstance(value, dict | list)
            }
            for more in (card.metrics, record.diagnostics, simple):
                row |= {name: value for name, value in more.items() if name not in row}
            found.append(row)
    columns = tuple(dict.fromkeys(name for row in found for name in row))
    rows = tuple(tuple(row.get(name) for name in columns) for row in found)
    return Table(name=result.experiment, provenance=result.runs[0].provenance, columns=columns, rows=rows)


def _over_time(result: ExperimentResult, metric: str = "average_precision", variants: str = "") -> Drawing:
    """Draw a metric step by step or day by day, over the share of illicit targets."""
    daily, (metric,) = _daily(result), _named(metric)
    lines, context = dict[str, list[Stroke]](), dict[tuple[int, int], Stroke]()
    for one in _asked(result, variants):
        start = first(one.period, daily=daily) - 1
        points = {start + int(name): found for name, found in _groups(one, "stretch").items()}
        stroke = [(float(at), found[metric]) for at, found in points.items() if metric in found]
        if stroke:
            lines.setdefault(one.variant, []).append(stroke)
        context[_span(one.period)] = [
            (float(at), found["share_illicit"]) for at, found in points.items() if "share_illicit" in found
        ]
    if not lines:
        raise ExperimentError(f"no step or day defines {metric}")
    x = "Día" if daily else "Paso"
    share = {METRIC["share_illicit"]: [one for one in context.values() if one]}
    return Lines(
        title=f"{METRIC[metric]} en cada {x.lower()}",
        x=x,
        panels={"": lines},
        context=share if metric in {"average_precision", "f1"} else {},
    )


def _estimates(result: ExperimentResult, metric: str = "average_precision", variants: str = "") -> Drawing:
    """Draw what each variant is worth, with its interval."""
    daily, (metric,), rows = _daily(result), _named(metric), list[Row]()
    for name, windows in _together(result, variants):
        if known := _estimate(result, metric, windows):
            alone = "" if result.partition == "validation" else f", {when(windows[0].period, daily=daily)}"
            rows.append(Row(f"{name}{alone}", known.value, known.interval))
    if not rows:
        raise ExperimentError(f"{metric} has no interval: it is in no comparison")
    return Intervals(title=f"{METRIC[metric]} de cada variante, con su intervalo del 95 %", rows=rows)


def _differences(result: ExperimentResult, family: str = "") -> Drawing:
    """Draw what each side of the comparisons has over the other. A hollow dot is a tie."""
    chosen = [one for one in result.comparisons if not family or one.asked.family == family]
    metrics = {one.asked.metric for one in chosen}
    if len(metrics) != 1:
        raise ExperimentError("a figure has one scale. Choose a `family` whose questions share their metric")
    rows = [
        Row(
            f"{one.asked.variant} frente a {_side(one.asked.against)}",
            one.difference,
            one.interval,
            seen=one.answer != "cannot_tell",
        )
        for one in chosen
    ]
    return Intervals(
        title=f"Diferencia de {METRIC[metrics.pop()]}, con su intervalo del 95 %",
        rows=rows,
        bar=("iguales", 0),
    )


def _side(against: str | float) -> str:
    return against if isinstance(against, str) else number(against)


def _lines(result: ExperimentResult | Table, x: str, y: str, by: str = "", title: str = "") -> Drawing:
    """Draw some columns against another one. The rows that share a point are averaged."""
    table = as_table(result)
    across, split = _column(table, x), _column(table, by) if by else None
    panels: dict[str, dict[str, list[Stroke]]] = {}
    for measured in y.split(","):
        place, points = _column(table, measured), dict[str, dict[float, list[float]]]()
        for row in table.rows:
            at, value = row[across], row[place]
            if isinstance(at, int | float) and isinstance(value, int | float):
                name = measured if split is None else f"{by.replace('_', ' ')} {cell(row[split])}"
                points.setdefault(name, {}).setdefault(float(at), []).append(float(value))
        panels[METRIC.get(measured, measured)] = {
            name: [[(at, float(np.mean(found[at]))) for at in sorted(found)]]
            for name, found in points.items()
        }
    return Lines(title=title.replace("_", " ") or table.name, x=x, panels=panels, context={})


TABLES: Final[Mapping[str, Callable[..., str]]] = {
    "summary": _summary,
    "windows": _windows,
    "seeds": _seeds,
    "card": _card,
    "strata": _strata,
    "comparisons": _comparisons,
    "table": _table,
}
FIGURES: Final[Mapping[str, Callable[..., Drawing]]] = {
    "over-time": _over_time,
    "estimates": _estimates,
    "differences": _differences,
    "lines": _lines,
}
