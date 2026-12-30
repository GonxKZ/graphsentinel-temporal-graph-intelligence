"""AMLworld, small, in the variant with more laundering: one operation in a thousand."""

from graphsentinel.data.ibm import september, source

SOURCE = source(
    "ibm_hi_small",
    validation=(september(4, 6), september(6, 8)),
    test=(september(8, 10),),
)
