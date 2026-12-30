"""How much memory the history of a large log takes: a table that does not fit is a table that nobody has."""

import json
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.graph.columns import DAY, HistoryColumns
from graphsentinel.graph.history import history_table
from tests.support.repository import ROOT

EVENTS, TARGETS, LIMIT = 4_000_000, 1_200_000, 4e9  # those of the training days of HI-Small, more or less


def large_log(events: int) -> EventLog:
    """Eight days among accounts of very different size, one for every eight operations."""
    rng = np.random.default_rng(0)
    accounts = events // 8

    def account() -> Ints:
        return (rng.random(events) ** 3 * accounts).astype(np.int64)

    def code(last: int) -> Ints:
        return rng.integers(1, last + 1, events)

    time = np.sort(rng.integers(0, 8 * DAY, events))
    payer, payee = account(), account()
    loop = rng.random(events) < 0.1
    payee[loop] = payer[loop]
    known = Labels(rng.random(events) < 0.001, time)
    cents = np.exp(rng.normal(10, 3, events)).astype(np.int64)
    return EventLog(
        time, payer, payee, cents, code(15), code(15), code(7), known, accounts,
        Vocabulary(currencies=(), payment_formats=()),
    )  # fmt: skip


def last_targets(log: EventLog, count: int) -> Ints:
    return np.arange(len(log) - count, len(log), dtype=np.int64)


def peak(log: EventLog, targets: Ints) -> int:
    tracemalloc.start()
    try:
        history_table(log, targets, HistoryColumns(), log.time[targets])
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_twentieth_of_the_log_takes_a_twentieth_of_the_memory() -> None:
    log = large_log(EVENTS // 20)
    every = peak(log, last_targets(log, TARGETS // 20))
    assert every < (LIMIT - 5e8) / 20  # the interpreter and the log itself take the rest


def test_asking_about_a_few_accounts_does_not_pay_for_the_others() -> None:
    log = large_log(EVENTS // 20)
    few, every = (peak(log, last_targets(log, count)) for count in (20, TARGETS // 20))
    assert few < every / 10


MEASURE = """
import json, resource, sys, time
from tests.unit.graph.test_history_size import EVENTS, TARGETS, large_log, last_targets
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table
log = large_log(EVENTS)
targets = last_targets(log, TARGETS)
started = time.perf_counter()
table = history_table(log, targets, HistoryColumns(), log.time[targets])
seconds = time.perf_counter() - started
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
print(json.dumps({"shape": table.shape, "seconds": seconds, "peak": peak}))
"""


def megahertz() -> float:
    """Say how fast the processor goes, without which a time means nothing."""
    clocks = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")
    return float(np.median([int(clock.read_text()) for clock in clocks] or [0])) / 1000


@pytest.mark.slow
def test_the_history_of_the_large_log_fits_in_four_gigabytes(capsys: pytest.CaptureFixture[str]) -> None:
    done = subprocess.run(
        [sys.executable, "-c", MEASURE], cwd=ROOT, capture_output=True, text=True, check=True
    )
    found = json.loads(done.stdout)
    with capsys.disabled():
        print(f"\n{found['seconds']:.0f} s and {found['peak'] / 1e9:.2f} GB, at {megahertz():.0f} MHz")
    assert found["shape"] == [TARGETS, 39]
    assert found["peak"] < LIMIT
