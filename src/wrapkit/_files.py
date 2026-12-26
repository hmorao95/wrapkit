"""This module tries a file operation again while Windows refuses it because the file is in use."""

from __future__ import annotations  # For postponed evaluation of annotations

import random  # For the jitter that keeps two waiting threads apart
import sys  # For telling whether this is Windows
import time  # For the waits between attempts
from typing import TYPE_CHECKING  # For the type-only import below

if TYPE_CHECKING:
    from collections.abc import Callable  # For the type of the operation

_WINDOWS = sys.platform == "win32"

# The longest wait after each refused attempt, in seconds: 0.93 in all. A file
# is in use for as long as another thread takes to read it, mostly a few
# milliseconds; an antivirus or backup program can keep it longer.
_WAITS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, *(0.1,) * 8)


def retry_while_in_use[**P, T](
    action: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """
    This function runs a file operation, again for up to a second while Windows refuses it.

    Windows does not replace or delete a file that another thread or program
    has open, not even one open for reading, and does not open a file at the
    moment it is replaced. Each is a ``PermissionError`` that soon passes.
    Other systems allow all three, so there a ``PermissionError`` is about
    access rights and is raised at once, as is any other error everywhere.

    It sleeps between attempts, so it blocks the event loop of an async caller.

    Args:
        action (Callable[P, T]): The operation, such as the ``replace`` method
            of a temp file's path. It must be safe to run again after it
            failed.
        *args (P.args): Its arguments.
        **kwargs (P.kwargs): Its keyword arguments.

    Returns:
        T: What the operation returns.

    Raises:
        PermissionError: If Windows still refuses the last attempt.
    """  # ruff: ignore[extraneous-docstring-exception] - the last call of action raises it
    for wait in _WAITS if _WINDOWS else ():
        try:
            return action(*args, **kwargs)
        except PermissionError:
            time.sleep(wait * random.uniform(0.5, 1.0))  # ruff: ignore[suspicious-non-cryptographic-random-usage] - jitter, not cryptography
    return action(*args, **kwargs)
