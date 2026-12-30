"""The catalogue says what every original file and every column is, and nobody writes that anywhere else."""

import pytest

from graphsentinel.data import ibm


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
