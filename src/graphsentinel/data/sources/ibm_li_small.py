"""AMLworld, small, in the variant with less laundering: one operation in two thousand."""

from graphsentinel.data.ibm import september, source

SOURCE = source(
    "ibm_li_small",
    # Nothing is chosen with it, because the recipe comes from HI-Small. It is there to calibrate the test.
    validation=(september(6, 8),),
    test=(september(8, 10),),
)
