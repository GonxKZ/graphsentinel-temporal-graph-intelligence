"""How long a case takes depends on a machine that is often busy: Hypothesis only has to look for faults."""

from hypothesis import settings

settings.register_profile("graph", deadline=None)
settings.load_profile("graph")
