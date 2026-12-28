"""The root of the errors that whoever runs the program can fix."""


class UserError(Exception):
    """Something outside the code is wrong. The command line shows the message without a traceback."""
