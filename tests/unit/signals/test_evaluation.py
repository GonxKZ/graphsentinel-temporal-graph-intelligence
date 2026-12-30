"""Signals against what happened later: in small worlds by hand, and in others where the answer is planted."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.events import Attempts, EventLog, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.contracts.timing import Period
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.signals.accounts import account_risks
from graphsentinel.signals.evaluation import (
    DERIVED,
    FELL_BEFORE,
    HALF_LIVES,
    Outcome,
    average_precision,
    both_ends,
    by_holder,
    choose_settings,
    choose_threshold,
    compare,
    fit_relation,
    found_among,
    group_scores,
    outcome,
    relation_columns,
    signals,
    unseen,
)
from graphsentinel.signals.risk import only
from tests.support.ranking import average_precision as plain_average_precision
from tests.unit.signals.worlds import ACCOUNTS, scored

type Row = tuple[int, int, int, bool | None]  # minute, payer, payee and whether it is laundering, if known

NOBODY = Attempts(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), ())


def log_of(rows: list[Row], accounts: int = ACCOUNTS) -> EventLog:
    minute, payer, payee = np.array([row[:3] for row in rows], dtype=np.int64).reshape(-1, 3).T
    ones = np.ones(len(rows), dtype=np.int64)
    return EventLog(
        time=minute,
        payer=payer,
        payee=payee,
        usd_cents=100 * ones,
        currency_paid=ones,
        currency_received=ones,
        payment_format=ones,
        labels=Labels.from_optional([row[3] for row in rows], minute),
        accounts=accounts,
        vocabulary=Vocabulary(currencies=(), payment_formats=()),
    )


operations = st.lists(
    st.tuples(
        st.integers(0, 20),
        st.integers(0, ACCOUNTS - 1),
        st.integers(0, ACCOUNTS - 1),
        st.sampled_from([False, False, True, None]),
    ),
    min_size=1,
    max_size=15,
).map(lambda rows: sorted(rows, key=lambda row: row[0]))


@settings(deadline=None)
@given(operations, st.booleans())
def test_the_truth_of_a_stretch_is_the_one_found_by_hand(rows: list[Row], pairs: bool) -> None:
    classes: dict[tuple[int, ...], set[bool | None]] = {}
    for minute, payer, payee, illicit in rows:
        if 5 <= minute < 15:
            for one in [(payer, payee)] if pairs else {(payer,), (payee,)}:
                classes.setdefault(one, set()).add(illicit)
    assume(any(True in seen for seen in classes.values()))
    found = outcome(log_of(rows), NOBODY, 5, 15, pairs=pairs)
    told = {tuple(map(int, ends)): bool(one) for ends, one in zip(found.ends, found.guilty, strict=True)}
    assert told == {one: True in seen for one, seen in classes.items() if True in seen or None not in seen}


def test_a_stretch_where_nobody_launders_has_nobody_to_foresee() -> None:
    with pytest.raises(ValueError, match="nobody is known to launder"):
        outcome(log_of([(5, 0, 1, False), (6, 1, 2, None)]), NOBODY, 0, 10)


def test_those_who_launder_together_are_a_single_case() -> None:
    log = log_of(
        [
            (1, 0, 1, True),
            (2, 1, 2, True),  # shares an account with the first
            (3, 3, 4, True),  # shares nothing, but is of the same attempt
            (4, 5, 6, True),
            (5, 7, 8, False),
        ],
        accounts=9,
    )
    attempts = Attempts(np.array([0, 2]), np.array([0, 0]), ("chain",))
    block = outcome(log, attempts, 0, 10).block
    assert len(set(block[:5])) == 1
    assert len(set(block[5:7])) == 1
    assert len(set(block)) == 4  # and each of the licit ones is on its own
    alone = outcome(log, NOBODY, 0, 10).block
    assert (alone[0] == alone[2], alone[0] == alone[3], alone[3] == alone[4]) == (True, False, True)


def test_an_attempt_is_not_the_account_of_its_number() -> None:
    log = log_of(
        [(1, 0, 1, True), (2, 1, 2, True), (3, 3, 4, True), (4, 5, 6, True), (5, 7, 8, False)], accounts=9
    )
    # There is also an account 5, and it is of the other scheme.
    attempts = Attempts(np.array([0, 2]), np.array([5, 5]), ("chain",) * 6)
    block = outcome(log, attempts, 0, 10).block
    assert len(set(block[:5])) == 1
    assert len(set(block)) == 4


def test_the_schemes_may_name_operations_that_the_log_does_not_have_yet() -> None:
    log = log_of([(1, 0, 1, True), (2, 1, 2, True), (3, 3, 4, True)])
    attempts = Attempts(np.array([0, 2, 3, 9]), np.array([0, 0, 0, 0]), ("chain",))
    assert len(set(outcome(log, attempts, 0, 10).block)) == 1


@settings(deadline=None)
@given(
    st.lists(
        st.tuples(st.booleans(), st.sampled_from([0.0, 0.1, 0.2, 0.7]), st.integers(0, 3)),
        min_size=1,
        max_size=12,
    )
)
def test_the_average_precision_is_the_usual_one_also_when_entities_are_drawn_again(
    rows: list[tuple[bool, float, int]],
) -> None:
    guilty, risk = np.array([row[0] for row in rows]), np.array([row[1] for row in rows])
    times = np.array([row[2] for row in rows])
    assume(guilty.any())
    assert average_precision(guilty, risk) == pytest.approx(plain_average_precision(guilty, risk))
    drawn = average_precision(guilty, risk, times.astype(np.float64))
    if np.any(times[guilty]):
        expected = plain_average_precision(np.repeat(guilty, times), np.repeat(risk, times))
        assert drawn == pytest.approx(expected)
    else:
        assert np.isnan(drawn)


def test_between_equals_chance_decides_who_is_found() -> None:
    guilty = np.array([True, False, True, False, True])
    risk = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    orders = [list(one) for one in permutations(range(5)) if all(np.diff(risk[list(one)]) <= 0)]
    for size in range(6):
        by_hand = np.mean([guilty[one[:size]].sum() / 3 for one in orders])
        assert found_among(guilty, risk, size) == pytest.approx(by_hand)


def test_only_scores_of_days_that_the_model_had_not_seen_are_accepted() -> None:
    first = Period(train_start=0, train_end=10, score_start=10, score_end=20)
    second = Period(train_start=0, train_end=20, score_start=20, score_end=30)
    early, late = scored((10, 0, 1, 1, 0.5)), scored((0, 1, 2, 1, 0.1), (25, 1, 2, 1, 0.9))
    late = replace(late, event=np.array([20, 21]))
    with pytest.raises(ValueError, match="already knows the answer"):
        unseen([(first, early), (second, late)])
    joined = unseen([(second, only(late, np.array([False, True]))), (first, early)])
    assert joined.event.tolist() == [10, 21]
    assert joined.probability.tolist() == [0.5, 0.9]
    with pytest.raises(ValueError, match="the same operation"):
        unseen([(first, early), (first, early)])


def test_a_holder_adds_up_all_of_its_accounts() -> None:
    log, owner = (
        log_of([(1, 0, 1, True), (2, 2, 3, False), (3, 4, 0, False)]),
        np.array([0, 0, 1, 1, 2, 2, 2]),
    )
    events = scored((1, 0, 1, 1, 0.8), (2, 2, 3, 1, 0.1), (3, 4, 0, 1, 0.6))
    of_holders, theirs = by_holder(log, events, owner)
    assert of_holders.accounts == 3
    assert account_risks(theirs, 3, 10, RiskSettings()).events.tolist() == [2, 1, 1]
    assert outcome(of_holders, NOBODY, 0, 10).guilty.tolist() == [True, False, False]


def planted(seed: int, risky_when: Ints) -> tuple[EventLog, ScoredEvents, Outcome]:
    """Every account moves its own money once a day, and forty of them launder on the seventh.

    Those forty had a high risk on the days `risky_when`. Another forty had it on the rest of the days.
    """
    rng = np.random.default_rng(seed)
    day, account = np.divmod(np.arange(7 * 400), 400)
    guilty, risky = account < 40, np.isin(day, risky_when)
    high = (guilty & risky) | ((account >= 40) & (account < 80) & ~risky)
    risk = np.where(high, rng.beta(4, 4, len(day)), rng.beta(1, 30, len(day)))
    minute = day * DAY + rng.integers(0, DAY, len(day))
    order = np.argsort(minute, kind="stable")
    rows = zip(minute[order], account[order], (guilty & (day == 6))[order], strict=True)
    log = log_of([(int(when), int(who), int(who), bool(crime)) for when, who, crime in rows], accounts=400)
    events = log.between(0, 6 * DAY)
    past = ScoredEvents(
        event=events,
        minute=log.time[events],
        payer=log.payer[events],
        payee=log.payee[events],
        usd_cents=log.usd_cents[events],
        probability=risk[order][events],
    )
    return log, past, outcome(log, NOBODY, 6 * DAY, 7 * DAY)


def test_the_derived_risk_wins_only_when_its_lead_is_not_luck() -> None:
    log, past, found = planted(0, np.array([4, 5]))
    settings = RiskSettings(half_life_minutes=DAY)
    risks = signals(log, past, found.ends, 6 * DAY, settings, label_delay=DAY)
    assert set(risks) == {DERIVED, "highest", "latest", FELL_BEFORE}
    told = compare(found, risks, draws=200)
    by_name = {one.signal: one for one in told.verdicts}
    assert (told.entities, told.guilty, told.looked) == (400, 40, 0)  # nobody had fallen before
    assert (by_name[DERIVED].lead, by_name[DERIVED].interval) == (0, (0, 0))
    for name, risk in risks.items():
        assert by_name[name].average_precision == pytest.approx(plain_average_precision(found.guilty, risk))
        assert by_name[name].interval[0] <= by_name[name].lead <= by_name[name].interval[1]
    assert by_name["highest"].interval[0] > 0  # it does not know that the risk of the others is old
    noise = {name: np.random.default_rng(place).random(400) for place, name in enumerate(risks)}
    low, high = compare(found, noise, draws=200).verdicts[1].interval
    assert low < 0 < high


def test_the_same_number_of_entities_is_looked_at_with_every_signal() -> None:
    guilty = np.array([True, True, False, False, False, True])
    found = Outcome(np.arange(6)[:, None], guilty, np.arange(6))
    fell = np.array([1.0, 0, 1, 0, 0, 0])
    told = compare(found, {DERIVED: np.linspace(1, 0, 6), FELL_BEFORE: fell}, draws=10)
    assert told.looked == 2
    assert [one.found for one in told.verdicts] == pytest.approx([2 / 3, 1 / 3])


def test_a_scheme_is_drawn_whole_or_not_at_all() -> None:
    guilty = np.arange(40) < 10
    found = Outcome(np.arange(40)[:, None], guilty, np.where(guilty, 0, 1))
    other = np.random.default_rng(0).random(40)
    told = compare(found, {DERIVED: guilty.astype(np.float64), FELL_BEFORE: other}, draws=200).verdicts[1]
    # Each block comes out once and the lead is the one of all, or only the guilty do and nobody errs.
    assert told.interval == (0, pytest.approx(told.lead))


@pytest.mark.parametrize("above", [2, 3])
def test_the_interval_leaves_out_five_draws_in_a_hundred(above: int) -> None:
    # Without the innocents that one of the rules puts first there is no lead: 13 or 4 draws in a hundred.
    guilty, wrong = np.arange(20) == 0, np.zeros(20)
    wrong[0], wrong[1 : above + 1] = 0.5, 1
    found, right = Outcome(np.arange(20)[:, None], guilty, np.arange(20)), guilty.astype(np.float64)
    ahead = compare(found, {DERIVED: right, FELL_BEFORE: wrong}).verdicts[1]
    behind = compare(found, {DERIVED: wrong, FELL_BEFORE: right}).verdicts[1]
    assert ahead.interval[0] == 0 < ahead.lead
    assert behind.lead < 0 == behind.interval[1]


def test_a_half_life_is_changed_only_when_the_days_can_tell_them_apart() -> None:
    log, past, found = planted(1, np.array([5]))
    choice = choose_settings(log, past, found, 6 * DAY, RiskSettings(), draws=200)
    assert choice.told_apart
    assert choice.settings.half_life_minutes == HALF_LIVES[0]
    assert len(choice.tried) == 9
    assert choice.settings == max(choice.tried, key=lambda one: one[1])[0]

    noise = replace(past, probability=np.random.default_rng(0).random(len(past.event)))
    choice = choose_settings(log, noise, found, 6 * DAY, RiskSettings(group_threshold=0.2), draws=200)
    assert not choice.told_apart
    assert (choice.settings.half_life_minutes, choice.settings.prior_events) == (3 * DAY, 5)
    assert choice.settings.group_threshold == 0.2  # the rest is not touched


def test_the_groups_are_judged_with_the_attempts_half_seen() -> None:
    events = scored(
        (1, 0, 1, 1, 0.9),  # the attempt goes 0, 1, 2, 3 and has not ended yet
        (2, 1, 2, 1, 0.6),
        (3, 2, 3, 1, 0.2),
        (3, 3, 9, 1, 0.3),  # everyday life of its last account
        (4, 7, 8, 1, 0.7),  # a false alarm
        (50, 3, 4, 1, 0.9),
    )
    attempts = Attempts(np.array([10, 11, 12, 15]), np.array([0, 0, 0, 0]), ("chain",))
    half, all_of_it, nothing = group_scores(events, attempts, 50, RiskSettings(), (0.5, 0.2, 0.95))
    assert (half.attempts, half.groups, half.alien) == (1, 2, 1)
    assert (half.found, half.clean) == (pytest.approx(2 / 3), 1)
    assert half.both == pytest.approx(2 * (2 / 3) / (2 / 3 + 1))
    assert (all_of_it.found, all_of_it.clean) == (1, 3 / 4)
    assert all_of_it.both == pytest.approx(2 * 0.75 / 1.75)
    assert (nothing.found, nothing.clean, nothing.both, nothing.groups, nothing.alien) == (0, 0, 0, 0, 0)
    assert choose_threshold([half, all_of_it, nothing]) is all_of_it
    with pytest.raises(ValueError, match="no attempt had 3"):
        group_scores(events, attempts, 3, RiskSettings())


def test_between_equal_thresholds_the_one_that_shows_less_is_chosen() -> None:
    events = scored((1, 0, 1, 1, 0.9), (2, 1, 2, 1, 0.9), (3, 2, 3, 1, 0.9))
    attempts = Attempts(np.array([10, 11, 12]), np.zeros(3, dtype=np.int64), ("chain",))
    low, high = group_scores(events, attempts, 50, RiskSettings(), (0.2, 0.5))
    assert low.both == high.both
    assert choose_threshold([low, high]) is choose_threshold([high, low]) is high


def test_an_attempt_takes_the_group_that_holds_most_of_it_and_the_cleanest_of_those() -> None:
    events = scored(
        (1, 0, 1, 1, 0.9),
        (2, 1, 2, 1, 0.9),
        (3, 2, 3, 1, 0.0),  # the link that was missed cuts the attempt in two
        (4, 3, 4, 1, 0.9),
        (5, 4, 5, 1, 0.9),
        (6, 0, 6, 1, 0.9),  # and the first half drags a stranger
    )
    attempts = Attempts(np.array([10, 11, 12, 13, 14]), np.zeros(5, dtype=np.int64), ("chain",))
    (told,) = group_scores(events, attempts, 50, RiskSettings(), (0.5,))
    assert (told.found, told.clean, told.groups) == (2 / 5, 1, 2)


def test_a_relation_only_knows_the_payments_that_came_before() -> None:
    pays, returns = (0, 1, False), (1, 0, False)
    log = log_of([(9, *pays), (10, *pays), (15, *returns), (19, *pays), (20, *pays)])
    ends, risk = np.array([[1, 0], [0, 1], [2, 3]]), np.array([0.5, 0.2, 0.1, 0.9, 0, 0, 0])
    found = relation_columns(log, risk, ends, now=20, minutes=10)
    np.testing.assert_allclose(np.expm1(found[:, 2]), [1, 2, 0], atol=1e-12)
    np.testing.assert_allclose(np.expm1(found[:, 3]), [1, 2, 0], atol=1e-12)  # a dollar each
    np.testing.assert_allclose(found[:, 0], np.log([0.2 / 0.8, 1, 1 / 9]))
    np.testing.assert_allclose(both_ends(risk, ends), [0.6, 0.6, 0.91])


def test_the_regression_finds_the_weights_that_were_planted() -> None:
    rng = np.random.default_rng(0)
    columns: Floats = rng.normal(size=(40_000, 2))
    guilty = rng.random(len(columns)) < 1 / (1 + np.exp(-(columns @ [1.5, -0.5] - 2)))
    fitted = fit_relation(columns, guilty)
    assert fitted.weights == pytest.approx((1.5, -0.5, -2), abs=0.06)
    assert fitted.risk(columns).mean() == pytest.approx(guilty.mean(), abs=1e-3)
    apart = fit_relation(np.array([[-1.0], [1.0]]), np.array([False, True]))
    assert abs(apart.weights[0]) < 3  # two cases never promise a certainty


@pytest.mark.parametrize("seed", range(4))
def test_nothing_from_the_question_on_moves_a_signal(seed: int) -> None:
    log = synthetic_events(seed, accounts=60, events=400, days=4).log
    now, rng = START + 2 * DAY, np.random.default_rng(seed)
    later, illicit = log.time >= now, rng.random(len(log)) < 0.1
    risk = rng.random(len(log))

    def told(classes: list[bool], probability: Floats) -> dict[str, Floats]:
        world = log.with_labels(Labels.from_optional(classes, log.time))
        past = ScoredEvents(np.arange(len(log)), log.time, log.payer, log.payee, log.usd_cents, probability)
        ends = np.arange(log.accounts)[:, None]
        return signals(world, past, ends, now, RiskSettings(), label_delay=0)

    honest = told(illicit.tolist(), risk)
    changed = told((illicit | later).tolist(), np.where(later, 1.0, risk))
    assert honest[FELL_BEFORE].any()
    for name, found in honest.items():
        np.testing.assert_array_equal(found, changed[name])
