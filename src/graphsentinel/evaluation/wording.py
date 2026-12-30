"""How a result is told in the documents, which are in Spanish."""

from collections.abc import Mapping
from math import floor, log10
from typing import Final

from graphsentinel.contracts.timing import Period
from graphsentinel.evaluation.blocks import DAY
from graphsentinel.evaluation.metrics import METRICS, QUEUES, RATIOS

METRIC: Final[Mapping[str, str]] = {
    "average_precision": "AP",
    "normalized_average_precision": "AP normalizada",
    "roc_auc": "ROC-AUC",
    "f1": "F1",
    "macro_f1": "Macro-F1",
    **{f"precision_at_{size}": f"P@{size}" for size in QUEUES},
    **{f"precision_at_{size}_low": f"P@{size}, como poco" for size in QUEUES},
    **{f"precision_at_{size}_high": f"P@{size}, como mucho" for size in QUEUES},
    **{f"recall_at_{size}": f"R@{size}" for size in QUEUES},
    **{f"coverage_at_{size}": f"Con clase en las {size} primeras" for size in QUEUES},
    "brier": "Brier",
    "brier_skill": "Mejora de Brier",
    "ece": "ECE",
    **{f"cost_per_thousand_{ratio}": f"Coste por mil, {ratio} a 1" for ratio in RATIOS},
    **{f"relative_cost_{ratio}": f"Coste relativo, {ratio} a 1" for ratio in RATIOS},
    "average_precision_over_time": "AUT de la AP",
    "f1_over_time": "AUT del F1",
    "targets": "Casos",
    "labelled": "Con clase",
    "illicit": "Ilícitas",
    "alerts": "Avisos",
    "share_illicit": "Proporción de ilícitas",
    "expected_share_illicit": "Proporción que parece haber",
}
ANSWER: Final = {"yes": "Sí", "no": "No", "cannot_tell": "No se distinguen"}
EXPECTS: Final = {  # from another variant, and from a number
    "better": ("gana a", "pasa de"),
    "not_worse": ("no pierde con", "no baja de"),
    "worse": ("pierde con", "no llega a"),
}
_WORDS: Final = {
    "yes": "sí",
    "no": "no",
    "seen": "vistas",
    "new": "nuevas",
    "held_out": "apartadas",
    "none": "ninguno",
    "other": "otros",
}
_WHOLE: Final = {"targets", "labelled", "illicit", "alerts"}
_PART: Final = ("share_illicit", "coverage_at", "expected_share")


def number(value: float, digits: int = 3, *, signed: bool = False) -> str:
    """Write 1.234,5 and −0,012."""
    rounded = round(value, digits) + 0.0  # so that there is no −0
    text = f"{rounded:{'+' if signed else ''},.{digits}f}"
    return text.translate(str.maketrans(",.-", ".,−"))


def measure(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric in _WHOLE:
        return number(value, 0)
    if metric.startswith(_PART):
        return f"{number(100 * value, 1)} %"
    return number(value, 0 if metric.startswith("cost_per_thousand") else 3)


def cell(value: str | float | None) -> str:
    """Write whatever a table holds. A number that is not whole keeps three figures."""
    match value:
        case None:
            return "—"
        case str():
            return " ".join(value.split()).replace("|", "\\|")
        case int():
            return number(value, 0)
        case _:
            return number(value, max(0, 2 - floor(log10(abs(value)))) if value else 0)


def titled(metric: str) -> str:
    """Name a metric and tell which way is better."""
    arrow = {"high": " ↑", "low": " ↓", None: ""}[METRICS[metric].better if metric in METRICS else None]
    return METRIC[metric] + arrow


def between(interval: tuple[float, float], *, signed: bool = False) -> str:
    low, high = (number(one, signed=signed) for one in interval)
    return f"[{low}; {high}]"


def group(name: str) -> str:
    return _WORDS.get(name, f"`{name}`" if "_" in name else name.replace("or more", "o más"))


def first(period: Period, *, daily: bool) -> int:
    """Number the first step or day of a window. Days are counted from the first one of the data."""
    return (period.score_start - period.train_start) // DAY + 1 if daily else period.score_start


def when(*periods: Period, daily: bool) -> str:
    """Name what some windows score: «paso 5», «pasos 5–6 y 7–8», «días 7, 8 y 9»."""
    told: list[str] = []
    for period in periods:
        start = first(period, daily=daily)
        length = -(-(period.score_end - period.score_start) // DAY) if daily else period.score_end - start
        told.append(f"{start}" if length == 1 else f"{start}–{start + length - 1}")
    name = "día" if daily else "paso"
    if told[1:]:
        return f"{name}s {', '.join(told[:-1])} y {told[-1]}"
    return f"{name}s {told[0]}" if "–" in told[0] else f"{name} {told[0]}"
