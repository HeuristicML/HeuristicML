"""Participant data errors cross the trusted scorer boundary as EX_DATAERR."""

import os
import sys
from contextlib import contextmanager
from tokenize import TokenError


class InvalidPredictionError(ValueError):
    """Invalid participant output, never a failure of the reference or metric."""


@contextmanager
def scoring():
    try:
        yield
    except InvalidPredictionError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(os.EX_DATAERR) from exc


def array_header(stream):
    """Decode only a prediction header. Reference loading never uses this function."""
    from numpy.lib import format as fmt

    try:
        version = fmt.read_magic(stream)
        if version == (1, 0):
            return fmt.read_array_header_1_0(stream)
        if version == (2, 0):
            return fmt.read_array_header_2_0(stream)
    except (
        ValueError,
        TypeError,
        EOFError,
        SyntaxError,
        TokenError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise InvalidPredictionError("Malformed NumPy prediction header") from exc
    raise InvalidPredictionError("Expected NumPy format v1 or v2")
