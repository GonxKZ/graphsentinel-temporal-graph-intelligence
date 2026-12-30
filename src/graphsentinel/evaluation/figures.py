"""Draws the figures of the documents with matplotlib, which is in the group `figures`."""

# Matplotlib says nothing of the types of its keyword arguments.
# pyright: reportUnknownMemberType=false

from collections.abc import Iterator
from io import StringIO
from typing import Any, Final, Literal

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.drawings import Drawing, Intervals, Lines, Stroke
from graphsentinel.evaluation.wording import between, number

# In this order they can be told apart without seeing red or green. The last three are pale on white: that
# is why every line has its name, and its numbers are in a table.
COLOURS: Final = ("#257de0", "#f47230", "#00b894", "#f2a600")
CONTEXT: Final = "#9c9c9c"
SURFACE, INK, SOFT, GROUND, GRID = "#ffffff", "#191919", "#666666", "#c2c2c2", "#e7e7e7"
WIDTH: Final = 7.2  # inches
_STYLE: Final[dict[Any, Any]] = {
    "font.size": 9,
    "svg.fonttype": "path",  # it looks the same whatever letters the reader has
    "svg.hashsalt": "graphsentinel",  # two equal drawings are the same file
}


def svg(drawing: Drawing) -> str:
    with matplotlib.rc_context(_STYLE):
        figure = Figure(facecolor=SURFACE, layout="constrained")
        if isinstance(drawing, Lines):
            _lines(figure, drawing)
        else:
            _intervals(figure, drawing)
        figure.suptitle(drawing.title, x=0.01, ha="left", color=INK, fontsize=10.5, fontweight="semibold")
        text = StringIO()
        figure.savefig(text, format="svg", metadata={"Date": None, "Creator": None})
    return "".join(f"{line.rstrip()}\n" for line in text.getvalue().splitlines())


class _Spanish(ScalarFormatter):
    """Write the marks of a scale with a comma, and all with the decimals that the finest one needs."""

    def __call__(self, x: float, pos: int | None = None) -> str:
        return super().__call__(x, pos).replace(".", ",")


def _lines(figure: Figure, drawing: Lines) -> None:
    names = list(dict.fromkeys(name for panel in drawing.panels.values() for name in panel))
    # With small multiples any colour may be next to any other, and only three are safe like that.
    most = len(COLOURS) if len(drawing.panels) == 1 else len(COLOURS) - 1
    if len(names) > most:
        raise ExperimentError(f"{len(names)} lines cannot be told apart. Choose {most} or fewer")
    colours = dict(zip(names, COLOURS, strict=False))
    figure.set_size_inches(WIDTH, 3.1)
    for place, (measure, lines) in enumerate(drawing.panels.items()):
        axis = figure.add_subplot(1, len(drawing.panels), place + 1)
        _frame(axis, "y")
        axis.set_title(measure, loc="left", color=SOFT, fontsize=9)
        axis.set_xlabel(drawing.x, color=SOFT)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        for name, strokes in () if place else drawing.context.items():
            _strokes(axis, name, strokes, CONTEXT, dots=0)
        for name, strokes in lines.items():
            _strokes(axis, name, strokes, colours[name], dots=6)
        axis.set_ylim(min(0, axis.get_ylim()[0]))
        if not place and len(names) + len(drawing.context) > 1:
            handles, labels = axis.get_legend_handles_labels()
            figure.legend(
                handles, labels, loc="outside lower left", ncols=len(labels), frameon=False, labelcolor=SOFT
            )


def _strokes(axis: Axes, name: str, strokes: list[Stroke], colour: str, *, dots: int) -> None:
    for place, stroke in enumerate(strokes):
        axis.plot(
            [x for x, _ in stroke],
            [y for _, y in stroke],
            color=colour,
            linewidth=1.5,
            solid_capstyle="round",
            marker="o",
            markersize=dots,
            markeredgecolor=SURFACE,
            label=f"_{name}" if place else name,  # the legend leaves out what begins like this
        )


def _intervals(figure: Figure, drawing: Intervals) -> None:
    figure.set_size_inches(WIDTH, 1.1 + 0.3 * len(drawing.rows))
    axis = figure.add_subplot()
    _frame(axis, "x")
    if drawing.bar is not None:
        name, value = drawing.bar
        axis.axvline(value, color=SOFT, linewidth=1.1, linestyle=(0, (6, 4)))
        above = axis.annotate(
            name, (value, 1), (0, 2), xycoords=("data", "axes fraction"), textcoords="offset points"
        )
        above.set(ha="center", color=SOFT, fontsize=8)
    for place, row in enumerate(drawing.rows):
        axis.plot(row.interval, (place, place), color=COLOURS[0], linewidth=1.5, solid_capstyle="round")
        axis.plot(
            row.value,
            place,
            marker="o",
            markersize=7,
            color=COLOURS[0] if row.seen else SURFACE,
            markeredgecolor=COLOURS[0],
            markeredgewidth=1.5,
        )
    axis.set_yticks(range(len(drawing.rows)), [row.name for row in drawing.rows], color=INK)
    axis.set_ylim(len(drawing.rows) - 0.5, -0.5)
    told = axis.secondary_yaxis("right")
    told.set_yticks(range(len(drawing.rows)), list(_told(drawing)), color=INK)
    told.spines["right"].set_visible(False)
    told.tick_params(length=0)


def _told(drawing: Intervals) -> Iterator[str]:
    signed = drawing.bar is not None
    for row in drawing.rows:
        yield f"{number(row.value, signed=signed)}  {between(row.interval, signed=signed)}"


def _frame(axis: Axes, grid: Literal["x", "y"]) -> None:
    """Leave the ground line and a faint grid. Only the data may be loud."""
    axis.set_facecolor(SURFACE)
    axis.set_axisbelow(True)
    for side in ("top", "left", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GROUND)
    axis.tick_params(length=0, labelcolor=SOFT)
    axis.grid(axis=grid, color=GRID, linewidth=0.75)
    for scale in (axis.xaxis, axis.yaxis):
        scale.set_major_formatter(_Spanish(useOffset=False))
