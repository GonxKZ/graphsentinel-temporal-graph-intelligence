"""The catalogue says what every original file and every column is, and nobody writes that anywhere else."""

from datetime import date

import pytest

from graphsentinel.data import elliptic, ibm
from graphsentinel.data.catalogue import Scale


def test_the_columns_of_elliptic_are_split_as_its_card_says() -> None:
    columns = elliptic.catalogue().columns
    assert list(columns) == [f"f{i}" for i in range(2, 167)]
    later = [name for name, column in columns.items() if column.available == "retrospective"]
    assert later == [f"f{i}" for i in (*range(23, 95), *range(131, 167))]
    # 51 columns; those of the blocks are known on arrival, and still they are a date.
    given = [name for name, column in columns.items() if column.available == "arrival" and column.by_default]
    assert given == [f"f{i}" for i in (*range(2, 23), *range(95, 101), *range(107, 131))]


def test_what_nobody_has_identified_is_not_given_a_meaning() -> None:
    columns = elliptic.catalogue().columns
    unknown = [name for name, column in columns.items() if column.meaning is None]
    assert unknown == [f"f{i}" for i in (4, 8, 16, *range(113, 119), *range(149, 155))]


def test_the_twelve_columns_with_a_known_scale_give_back_their_unit() -> None:
    columns = elliptic.catalogue().columns
    scales = {name: column.original for name, column in columns.items() if column.original is not None}
    assert list(scales) == [f"f{i}" for i in (2, 3, 5, 6, 7, 9, 10, 12, 15, 17, 18, 20)]
    assert Scale(unit="BTC", mean=3, deviation=2).value(0.5) == 4


def test_the_small_variants_of_amlworld_end_where_their_card_says() -> None:
    # Tables that are already made do not look at the catalogue again. Whoever changes these days, or the
    # columns that Elliptic computed later, has to raise `Manifest.version` too.
    variants = ibm.catalogue().variants
    ends = {name: variant.end for name, variant in variants.items() if variant.tried}
    assert ends == {"ibm_hi_small": date(2022, 9, 11), "ibm_li_small": date(2022, 9, 11)}


def test_the_rates_are_the_round_ones_of_the_simulator() -> None:
    # The files do not give them. They come out of the exchanges, and all but that of bitcoin are round.
    found = {
        currency.name: 1 / currency.usd_cents
        for currency in ibm.catalogue().vocabulary.currencies
        if currency.usd_cents is not None and currency.name != "Bitcoin"
    }
    assert found == pytest.approx(
        {
            "Australian Dollar": 1.4128,
            "Brazil Real": 5.6465,
            "Canadian Dollar": 1.3193,
            "Euro": 0.8534,
            "Mexican Peso": 21.1431,
            "Ruble": 77.804,
            "Rupee": 73.444,
            "Saudi Riyal": 3.7511,
            "Shekel": 3.377,
            "Swiss Franc": 0.915,
            "UK Pound": 0.7742,
            "US Dollar": 1,
            "Yen": 105.4,
            "Yuan": 6.6976,
        },
        rel=1e-7,
    )


def test_only_the_small_variants_of_amlworld_have_been_tried() -> None:
    variants = ibm.catalogue().variants
    assert [name for name, variant in variants.items() if variant.tried] == ["ibm_hi_small", "ibm_li_small"]
    assert [name for name, variant in variants.items() if not variant.tried] == [
        "ibm_hi_medium",
        "ibm_hi_large",
    ]
