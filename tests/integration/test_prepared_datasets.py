"""From the original files to the detectors: with invented files here, and with the real ones if asked.

`pytest -m slow -s tests/integration/test_prepared_datasets.py` reads the tables that `graphsentinel data
prepare elliptic ibm_hi_small ibm_li_small` leaves in `GRAPHSENTINEL_DATA`, and takes up to 4 GB of memory.
"""

import shutil
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from graphsentinel.cli import main
from graphsentinel.components import DATASETS
from graphsentinel.contracts.arrays import Columns, Ints
from graphsentinel.contracts.datasets import AnyDatasetSpec, LoadOptions, World
from graphsentinel.contracts.detectors import Detector, TrainingWindow
from graphsentinel.contracts.events import Attempts, Currency, EventLog, Vocabulary
from graphsentinel.contracts.timing import Period, Timing
from graphsentinel.data import elliptic, ibm, tables
from graphsentinel.data.synthetic import DAY, START, SyntheticEvents, synthetic_events, synthetic_transactions
from graphsentinel.detectors._boosting import TreeSettings
from graphsentinel.detectors.event_boosting import EventBoosting, EventBoostingParams
from graphsentinel.detectors.transaction_boosting import TransactionBoosting, TransactionBoostingParams
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table
from graphsentinel.settings import data_root
from tests.contract.test_documents import spanish
from tests.support.ranking import average_precision
from tests.support.repository import ROOT
from tests.unit.data.invented import FIRST_NAME, Bank, coins

FIRST_DAY: Final = 27_699_840  # 1 September 2022, 00:00 UTC, in minutes since 1970
DOLLARS: Final = Vocabulary(
    currencies=(Currency(name="US Dollar", minor_units=100, usd_cents=1.0),),
    payment_formats=("W", "X", "Y", "Z"),
)


def _known_operations() -> SyntheticEvents:
    """Take the operations of the demonstration to September 2022, and pay all of them in dollars."""
    data = synthetic_events(9)
    dollars = np.ones(len(data.log), dtype=np.int64)
    log = replace(
        data.log,
        time=data.log.time - START + FIRST_DAY,
        currency_paid=dollars,
        currency_received=dollars,
        vocabulary=DOLLARS,
    )
    return replace(data, log=log)


def _as_ibm_writes(data: SyntheticEvents) -> Bank:
    log, attempts = data.log, data.truth.attempts
    laundering = np.isin(np.arange(len(log)), attempts.event)
    lines: list[str] = []
    for event in range(len(log)):
        said = log.operation(event)
        when = datetime.fromtimestamp(said.minute * 60, UTC)
        ends = ",".join(f"{account % 7:03d},S{account:06d}" for account in (said.payer, said.payee))
        amount = f"{said.usd_cents // 100}.{said.usd_cents % 100:02d},US Dollar"
        how = DOLLARS.payment_formats[said.payment_format - 1]
        lines.append(f"{when:%Y/%m/%d %H:%M},{ends},{amount},{amount},{how},{int(laundering[event])}")
    schemes: list[str] = []
    for number, kind in enumerate(attempts.kind):
        name = kind.upper().replace("_", "-")
        members = [lines[int(event)] for event in attempts.event[attempts.attempt == number]]
        schemes += [f"BEGIN LAUNDERING ATTEMPT - {name}", *members, f"END LAUNDERING ATTEMPT - {name}", ""]
    holders = [
        f"Bank {account % 7},{account % 7},S{account:06d},{int(owner):09d},Person {int(owner)}"
        for account, owner in enumerate(data.truth.owner)
    ]
    return Bank(lines, holders, schemes)


def _prepare(files: Bank, folder: Path, monkeypatch: pytest.MonkeyPatch) -> EventLog:
    """Convert these files with the command, as if the catalogue described them."""
    described = files.publish(folder / "downloads", DOLLARS)
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(folder))
    monkeypatch.setattr(ibm, "catalogue", lambda: described)
    assert main(["data", "prepare", "ibm_hi_small"]) == 0
    return DATASETS.load("ibm_hi_small").load(LoadOptions(folder / "tables"))


def _history(log: EventLog, events: int) -> Columns:
    """What each of the first operations could see on its arrival."""
    targets = np.arange(events)
    return history_table(log, targets, HistoryColumns(), log.time[targets])


def _said(log: EventLog, names: Ints, crimes: Ints) -> Ints:
    """Write one row for each operation, with the names of its accounts, sorted by what they say."""
    guilty = np.isin(np.arange(len(log)), crimes).astype(np.int64)
    rows = np.column_stack(
        [log.time, names[log.payer], names[log.payee], log.usd_cents, log.payment_format, guilty]
    )
    return rows[np.lexsort(rows.T)]


def _schemes(log: EventLog, attempts: Attempts) -> list[tuple[str, list[int], list[int]]]:
    found: list[tuple[str, list[int], list[int]]] = []
    for number, kind in enumerate(attempts.kind):
        events = attempts.event[attempts.attempt == number]
        found.append((kind, sorted(log.time[events].tolist()), sorted(log.usd_cents[events].tolist())))
    return found


def test_operations_written_as_ibm_writes_them_come_back_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known = _known_operations()
    log = _prepare(_as_ibm_writes(known), tmp_path, monkeypatch)
    root = tmp_path / "tables"
    truth = ibm.truth("ibm_hi_small", root)
    # Two things change: the order inside a minute, and the number of each account.
    written = tables.read(root / "ibm_hi_small", "accounts", ["number"])["number"]
    names = written.str.strip_prefix("S").cast(pl.Int64).to_numpy()
    crimes = np.flatnonzero(log.labels.select(np.arange(len(log)))[1])
    every = np.arange(known.log.accounts)
    np.testing.assert_array_equal(
        _said(log, names, crimes), _said(known.log, every, known.truth.attempts.event)
    )
    np.testing.assert_array_equal(crimes, np.sort(truth.attempts.event))
    assert _schemes(log, truth.attempts) == _schemes(known.log, known.truth.attempts)
    np.testing.assert_array_equal(truth.owner, np.unique(known.truth.owner[names], return_inverse=True)[1])


@pytest.mark.parametrize("day", [2, 5, 8])
def test_nothing_written_later_in_the_original_file_changes_what_was_known(
    day: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _as_ibm_writes(_known_operations())
    before = _prepare(files, tmp_path / "one", monkeypatch)

    def turned(line: str) -> str:
        """From noon on, who paid is paid, and the amount has a nine in front."""
        when, one, first, two, second, amount, *rest = line.split(",")
        if when < f"2022/09/{day:02d} 12:00":
            return line
        more = f"9{amount}"
        return ",".join([when, two, second, one, first, more, rest[0], more, *rest[2:]])

    later = replace(
        files,
        operations=[turned(line) for line in files.operations],
        attempts=[turned(line) if line.startswith("2022") else line for line in files.attempts],
    )
    after = _prepare(later, tmp_path / "other", monkeypatch)
    events = int(np.searchsorted(before.time, FIRST_DAY + (day - 1) * DAY + 720))
    assert events > 2000
    assert (before.usd_cents[events:] != after.usd_cents[events:]).any()
    np.testing.assert_array_equal(_history(before, events), _history(after, events))


def test_transactions_written_as_elliptic_writes_them_come_back_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known = synthetic_transactions(1, steps=49, size=60, columns=165)
    described = coins(known).publish(tmp_path / "downloads")
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path))
    monkeypatch.setattr(elliptic, "catalogue", lambda: described)
    assert main(["data", "prepare", "elliptic"]) == 0
    root = tmp_path / "tables"
    graph = elliptic.load(LoadOptions(root, retrospective=True))
    names = tables.read(root / "elliptic", "transactions", ["tx_id"])["tx_id"].to_numpy() - FIRST_NAME
    np.testing.assert_array_equal(graph.time, known.time[names])
    np.testing.assert_array_equal(graph.columns, known.columns[names])
    for said, expected in zip(
        graph.labels.select(np.arange(len(graph))),
        known.labels.take(names).select(np.arange(len(graph))),
        strict=True,
    ):
        np.testing.assert_array_equal(said, expected)
    edges = np.column_stack([names[graph.spent], names[graph.spender]])
    expected_edges = np.column_stack([known.spent, known.spender])
    np.testing.assert_array_equal(edges[np.lexsort(edges.T)], expected_edges[np.lexsort(expected_edges.T)])


# From here on, with the real files. ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real() -> Path:
    """Return the folder with the tables of the real files."""
    root = data_root() / "tables"
    missing = [
        name
        for name in ("elliptic", "ibm_hi_small", "ibm_li_small")
        if not (root / name / tables.MANIFEST).exists()
    ]
    if missing:
        pytest.skip(f"{root} lacks tables: `graphsentinel data prepare {' '.join(missing)}`")
    return root


def _share(part: int, whole: int) -> str:
    return f"{spanish(part)} ({spanish(100 * part / whole, 1)} %)"


def _windows(world: World, spec: AnyDatasetSpec, first: int, unit: int) -> list[str]:
    """Say of each period from when to when it learns and scores, and how many known targets there are."""
    rows: list[str] = []
    for period in (*spec.validation, *spec.test):
        spans = ((period.train_start, period.train_end), (period.score_start, period.score_end))
        told = [f"{(start - first) // unit + 1} a {(end - first) // unit}" for start, end in spans]
        for start, end in spans:
            illicit = world.labels.select(world.between(start, end))[1]
            told += [spanish(illicit.sum()), spanish((~illicit).sum())]
        rows.append(" | ".join(told))
    return rows


def _missing(card: str, rows: Mapping[str, str]) -> str:
    """Return the rows that the card does not have, written as it should."""
    said = (ROOT / "docs/datos" / card).read_text(encoding="utf-8")
    return "\n".join(row for name, value in rows.items() if (row := f"| {name} | {value} |") not in said)


@pytest.mark.slow
def test_the_card_of_elliptic_counts_what_is_in_its_tables(real: Path) -> None:
    graph, spec = elliptic.load(LoadOptions(real)), DATASETS.load("elliptic")
    everything = np.arange(len(graph))
    known, illicit = graph.labels.select(everything)
    said = np.isin(everything, known)
    sizes = np.unique(graph.time, return_counts=True)[1]
    first, last = graph.spent, graph.spender
    rows = {
        "Transacciones": spanish(len(graph)),
        "Aristas": spanish(len(first)),
        "Pasos": f"{len(sizes)}, de {spanish(sizes.min())} a {spanish(sizes.max())} transacciones",
        "Ilícitas": spanish(illicit.sum()),
        "Lícitas": spanish((~illicit).sum()),
        "Sin clase": _share(len(graph) - len(known), len(graph)),
        "No gastan de ninguna otra del conjunto": _share(len(graph) - len(np.unique(last)), len(graph)),
        "Aristas entre dos con clase": _share(int((said[first] & said[last]).sum()), len(first)),
        "Aristas entre pasos distintos": spanish((graph.time[first] != graph.time[last]).sum()),
    }
    names = (*(f"Validación {i}" for i in range(1, 5)), "Prueba 1", "Prueba 2")
    rows |= dict(zip(names, _windows(graph, spec, 1, 1), strict=True))
    missing = _missing("elliptic.md", rows)
    assert not missing, missing
    # The card also says that each step is one piece without cycles.
    links = sparse.coo_array((np.ones(len(first)), (first, last)), shape=(len(graph), len(graph)))
    assert connected_components(links, connection="weak")[0] == len(sizes)
    assert connected_components(links, connection="strong")[0] == len(graph)
    assert (first != last).all()


@pytest.mark.slow
def test_the_card_of_amlworld_counts_what_is_in_its_tables(real: Path) -> None:
    both: list[dict[str, str]] = []
    windows: dict[str, str] = {}
    for name, title, periods in (
        ("ibm_hi_small", "HI-Small", ("validación 1", "validación 2", "prueba")),
        ("ibm_li_small", "LI-Small", ("calibración", "prueba")),
    ):
        log, truth = ibm.load(name, LoadOptions(real)), ibm.truth(name, real)
        counts = tables.manifest(real / name).counts
        repeated = int(tables.read(real / name, "operations").is_duplicated().sum())
        numbers = tables.read(real / name, "accounts", ["number"])["number"]
        busiest = np.bincount(np.concatenate([log.payer, log.payee[~log.self_transfer]])).max()
        illicit = log.labels.select(np.arange(len(log)))[1]
        crimes = int(illicit.sum())
        batches, wires, reinvested = (
            log.payment_format == log.vocabulary.payment_format(said)
            for said in ("ACH", "Wire", "Reinvestment")
        )
        exchanged = log.currency_paid != log.currency_received
        weekend, week = (
            illicit[log.between(FIRST_DAY + first * DAY, FIRST_DAY + end * DAY)].mean()
            for first, end in ((2, 4), (4, 8))
        )
        both.append(
            {
                "Operaciones en el fichero": spanish(len(log) + counts["operations set aside"]),
                "Apartadas, del día 11 en adelante": spanish(counts["operations set aside"]),
                "Operaciones en las tablas": spanish(len(log)),
                "De blanqueo": f"{spanish(crimes)}, 1 de cada {spanish(len(log) / crimes)}",
                "De una cuenta consigo misma": _share(int(log.self_transfer.sum()), len(log)),
                "Iguales a otra": spanish(repeated),
                "Cuentas que operan": spanish(log.accounts),
                "Números de cuenta que se repiten en otro banco": spanish(len(numbers) - numbers.n_unique()),
                "Titulares": spanish(len(np.unique(truth.owner))),
                "Operaciones de la cuenta más activa": spanish(busiest),
                "Intentos de blanqueo": spanish(counts["attempts"]),
                "Intentos apartados, porque empiezan después": spanish(counts["attempts set aside"]),
                "Blanqueo que es de algún intento": _share(len(truth.attempts.event), crimes),
                "Operaciones por ACH": _share(int(batches.sum()), len(log)),
                "Blanqueo por ACH": _share(int(illicit[batches].sum()), crimes),
                "Blanqueo por Wire o Reinvestment": spanish(illicit[wires | reinvested].sum()),
                "Operaciones que cambian de moneda": _share(int(exchanged.sum()), len(log)),
                "Blanqueo que cambia de moneda": spanish(illicit[exchanged].sum()),
                "De blanqueo los días 3 y 4, sábado y domingo": f"{spanish(100 * weekend, 2)} %",
                "De blanqueo los días 5 a 8, de lunes a jueves": f"{spanish(100 * week, 2)} %",
            }
        )
        found = _windows(log, DATASETS.load(name), FIRST_DAY, DAY)
        windows |= dict(zip((f"{title}, {period}" for period in periods), found, strict=True))
    one, other = both
    missing = _missing("ibm-aml.md", {name: f"{one[name]} | {other[name]}" for name in one} | windows)
    assert not missing, missing


BANKS: Final = pytest.mark.parametrize("name", ["ibm_hi_small", "ibm_li_small"])


@pytest.mark.slow
@BANKS
def test_the_order_of_the_original_files_leaves_no_trace(
    name: str, real: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known, originals = ibm.catalogue(), data_root() / "downloads"
    variant = known.variants[name]
    parts = {"operations": variant.operations, "accounts": variant.accounts}
    for file in parts.values():
        (tmp_path / file.path).parent.mkdir(exist_ok=True)
        lines = pl.read_lines(originals / file.path)
        rows = lines[1:].sample(fraction=1, shuffle=True, seed=0)
        pl.concat([lines[:1], rows]).write_csv(
            tmp_path / file.path, include_header=False, quote_style="never"
        )
    shutil.copy(originals / variant.attempts.path, tmp_path / variant.attempts.path)
    unnamed = {part: file.model_copy(update={"sha256": None}) for part, file in parts.items()}
    variants = {name: variant.model_copy(update=unnamed)}
    monkeypatch.setattr(ibm, "catalogue", lambda: known.model_copy(update={"variants": variants}))
    ibm.prepare(name, tmp_path, tmp_path / "tables")
    for file in parts.values():
        (tmp_path / file.path).unlink()  # pytest keeps the folder, and this is more than half a gigabyte
    ours, theirs = (tables.manifest(root / name) for root in (tmp_path / "tables", real))
    assert ours.sources != theirs.sources
    assert ours.tables == theirs.tables


@pytest.mark.slow
@pytest.mark.parametrize("name", ["elliptic", "ibm_hi_small", "ibm_li_small"])
def test_the_place_inside_a_minute_or_a_step_says_nothing_of_the_class(name: str, real: Path) -> None:
    spec = DATASETS.load(name)
    world: World = spec.load(LoadOptions(real)).before(spec.test[0].score_start)
    first, end = (np.searchsorted(world.time, world.time, side=side) for side in ("left", "right"))
    # From 0 to 1, because the number of the place also says how crowded the minute is, and laundering is
    # rarer in the crowded ones.
    place = (np.arange(len(world)) - first + 0.5) / (end - first)
    known, illicit = world.labels.select(np.arange(len(world)))
    share = illicit.mean()
    for scores, which in ((-place[known], "first"), (place[known], "last")):
        precision = average_precision(illicit, scores)
        print(
            f"{name}: average precision {precision:.6f} with the {which} in front, and a share of {share:.6f}"
        )
        assert precision == pytest.approx(share, rel=0.1)


@pytest.mark.slow
@pytest.mark.parametrize("day", [3, 6, 8])
def test_no_history_column_of_the_whole_log_depends_on_what_came_later(day: int, real: Path) -> None:
    log = ibm.load("ibm_hi_small", LoadOptions(real))
    cut = FIRST_DAY + day * DAY - 720  # noon
    before = log.before(cut)
    # From the cut on, every operation is turned around, moved to the cut itself and made enormous.
    later = log.time >= cut
    altered = replace(
        log,
        time=np.minimum(log.time, cut),
        payer=np.where(later, log.payee, log.payer),
        payee=np.where(later, log.payer, log.payee),
        usd_cents=np.where(later, 10**12, log.usd_cents),
    )
    # The last ones would be the first to notice it. The others are there in case it reaches further back.
    sample = np.random.default_rng(day).choice(len(before) - 100_000, 100_000, replace=False)
    targets = np.concatenate([np.sort(sample), np.arange(len(before) - 100_000, len(before))])
    whole, prefix, other = (
        history_table(world, targets, HistoryColumns(), log.time[targets]) for world in (log, before, altered)
    )
    np.testing.assert_array_equal(prefix, whole)
    np.testing.assert_array_equal(other, whole)


@pytest.mark.slow
@BANKS
def test_the_rates_of_the_first_four_days_hold_for_the_next_four(name: str, real: Path) -> None:
    vocabulary = ibm.catalogue().vocabulary
    days = pl.col("minute").is_between(FIRST_DAY + 4 * DAY, FIRST_DAY + 8 * DAY, closed="left")
    rows = tables.read(real / name, "operations").filter(days)
    errors: dict[str, float] = {}
    for currency in vocabulary.currencies:
        if currency.usd_cents is None or currency.name == "US Dollar":
            continue
        units, cents = 0, 0
        for side, other in (("paid", "received"), ("received", "paid")):
            exchanges = rows.filter(
                pl.col(f"currency_{side}") == currency.name, pl.col(f"currency_{other}") == "US Dollar"
            )
            units += int(exchanges[f"amount_{side}"].cast(pl.Int128).sum())
            cents += int(exchanges[f"amount_{other}"].cast(pl.Int128).sum())
        errors[currency.name] = abs(units * currency.usd_cents / cents - 1)
    worst = max(errors, key=lambda currency: errors[currency])
    print(f"{name}: the worst rate is that of {worst}, wrong by {errors[worst]:.2e}")
    assert len(errors) == 14
    assert errors[worst] < 1e-4


@pytest.mark.slow
def test_the_original_names_give_the_same_log_once_they_are_numbered(real: Path) -> None:
    log = ibm.load("ibm_hi_small", LoadOptions(real))
    said = log.vocabulary
    numbers: dict[tuple[int, str], int] = {}  # each account as it appears, which is what the store does
    payers: list[int] = []
    payees: list[int] = []
    for batch in ibm.raw("ibm_hi_small", real, int(log.time[-1]) + 1):
        events = slice(len(payers), len(payers) + len(batch.minute))
        for bank, number, ours in (
            (batch.payer_bank, batch.payer_number, payers),
            (batch.payee_bank, batch.payee_number, payees),
        ):
            names = zip(bank.tolist(), number, strict=True)
            ours += [numbers.setdefault(name, len(numbers)) for name in names]
        amounts = zip(batch.amount_paid.tolist(), batch.currency_paid, strict=True)
        found = {
            "time": batch.minute.tolist(),
            "usd_cents": [said.usd_cents(amount, currency) for amount, currency in amounts],
            "currency_paid": [said.currency(name) for name in batch.currency_paid],
            "currency_received": [said.currency(name) for name in batch.currency_received],
            "payment_format": [said.payment_format(name) for name in batch.payment_format],
        }
        for column, values in found.items():
            np.testing.assert_array_equal(getattr(log, column)[events], values)
    # The accounts have other numbers, and always the same one for the same account.
    ours, theirs = np.array(payers + payees), np.concatenate([log.payer, log.payee])
    assert len(np.unique(theirs * log.accounts + ours)) == len(numbers) == log.accounts


def _precision[W: World](detector: Detector[W], world: W, period: Period, delay: int) -> float:
    """Learn when training ends, without the classes that were still to be known, and score what follows.

    Both tests that call it grow their trees with one thread. The figure is then the same every time, and
    on a busy machine several threads lose their time waiting for each other.
    """
    window = TrainingWindow(period.train_start, period.train_end, period.train_end - delay)
    detector.fit(world.before(period.train_end), window, seed=0)
    seen = world.before(period.score_end)
    targets, illicit = seen.labels.select(seen.between(period.score_start, period.score_end))
    return average_precision(illicit, detector.logits(seen, targets))


@pytest.mark.slow
def test_boosting_does_on_elliptic_what_can_be_done_without_looking_ahead(real: Path) -> None:
    params, means = TransactionBoostingParams(hops=0, trees=TreeSettings(threads=1)), list[float]()
    for retrospective, delay in ((False, 0), (False, 1), (True, 1)):
        graph = elliptic.load(LoadOptions(real, retrospective=retrospective))
        found = [
            _precision(TransactionBoosting(params, Timing()), graph, period, delay)
            for period in DATASETS.load("elliptic").validation
        ]
        means.append(float(np.mean(found)))
        columns, periods = len(graph.names), ", ".join(f"{precision:.3f}" for precision in found)
        print(f"elliptic: average precision {means[-1]:.3f} ({periods}), {columns} columns, delay {delay}")
    at_once, late, looking_ahead = means
    assert 0.78 <= at_once <= 0.85  # a range that was measured without any delay
    assert late < at_once
    assert looking_ahead > 0.9


class _WithoutHistory(EventBoosting):
    """Learns only from what the operation says about itself."""

    def _rows(self, data: EventLog, targets: Ints) -> Columns:
        rows = super()._rows(data, targets)
        rows[:, HistoryColumns().names.index("self_transfer") + 1 :] = np.nan
        return rows


@pytest.mark.slow
def test_boosting_does_on_amlworld_what_can_be_done_by_counting(real: Path) -> None:
    log = ibm.load("ibm_hi_small", LoadOptions(real))
    period = DATASETS.load("ibm_hi_small").validation[1]
    trees = TreeSettings(trees=600, learning_rate=0.03, licit_fraction=0.1, threads=1)
    params = EventBoostingParams(trees=trees)
    alone, counting = (
        _precision(detector(params, Timing()), log, period, delay=DAY)
        for detector in (_WithoutHistory, EventBoosting)
    )
    print(f"ibm_hi_small: average precision {counting:.3f}, and {alone:.3f} without the history")
    assert 0.48 <= counting <= 0.62
    assert alone <= 0.08
