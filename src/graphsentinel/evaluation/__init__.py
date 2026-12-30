"""Judges detectors over time: metrics, intervals, controls and experiments that run from a file."""

from graphsentinel.errors import UserError


class ExperimentError(UserError, ValueError):
    """An experiment asks for something that cannot be done, or that must not be."""
