"""
This module holds the file operations that need care on Windows.

:func:`retry_while_in_use` tries an operation again while Windows refuses it
because the file is in use, and :func:`write_atomic` writes a file in full or
not at all.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import contextlib  # For keeping the first error when the cleanup fails too
import os  # For opening the temp file on POSIX and looking at a target
import random  # For the jitter that keeps two waiting threads apart
import secrets  # For the names of temp files
import stat  # For telling a folder or a read-only file at the target
import sys  # For telling whether this is Windows
import time  # For the waits between attempts
from typing import TYPE_CHECKING  # For the type-only import below

if TYPE_CHECKING:
    from collections.abc import Callable  # For the type of the operation
    from pathlib import Path  # For the type of a file's path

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

    Windows gives the same error for a file it will never replace. It is
    raised at once too where the cause is a folder of that name or a read-only
    file. A file whose access rights forbid it cannot be told from one in use,
    and takes the whole second.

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
        PermissionError: If Windows still refuses the last attempt, or will
            refuse every one.
    """
    for wait in _WAITS if _WINDOWS else ():
        try:
            return action(*args, **kwargs)
        except PermissionError as exc:
            if _never_replaced(exc):
                raise
            time.sleep(wait * random.uniform(0.5, 1.0))  # ruff: ignore[suspicious-non-cryptographic-random-usage] - jitter, not cryptography
    return action(*args, **kwargs)


def _never_replaced(exc: PermissionError) -> bool:
    """
    This function tells whether Windows refused to replace a file for a reason that does not pass.

    Args:
        exc (PermissionError): The refusal.

    Returns:
        bool: ``True`` if the operation had a target (only a replacement has
        two file names) that is a folder or a read-only file.
    """
    if exc.filename2 is None:
        return False
    try:
        info = os.lstat(exc.filename2)
    except OSError:
        return False
    # Only Windows has file attributes, and only there is a file read-only
    # whatever the access rights are.
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISDIR(info.st_mode) or bool(attributes & stat.FILE_ATTRIBUTE_READONLY)


def write_atomic(path: Path, data: bytes) -> None:
    """
    This function writes a file through a temp file beside it, so a reader never sees it half written.

    An interrupted or failed write leaves no temp file and leaves ``path`` as
    it was. The temp file is created exclusively, under a random name and with
    mode ``0o600`` on POSIX (which ``path`` then has): it is never a file or
    link that someone else put there. A link at ``path`` is replaced, not
    followed. While Windows refuses to replace ``path``, because another
    thread or program has it open, the rename is tried again for up to a
    second (see :func:`retry_while_in_use`).

    ``tempfile.mkstemp`` is not used: in a folder where Windows refuses new
    files it tries two billion names. This function tries one, and its 48
    random bits are not taken.

    Args:
        path (Path): The file to write; its folder must exist.
        data (bytes): What it will hold.

    Raises:
        FileExistsError: If the temp file's name is taken.
        OSError: If the file cannot be written, or stays in use on Windows.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by the file operations
    temp = path.with_name(f"{path.name}.{secrets.token_urlsafe(6)}.tmp")
    try:
        # Opened inside the try, and on Windows by open alone: a Ctrl+C that
        # arrives when Python code has the descriptor and no file object yet
        # leaves the file open, and Windows does not delete an open file.
        opener = None if _WINDOWS else _open_private
        with open(temp, "xb", opener=opener) as stream:
            stream.write(data)
        retry_while_in_use(temp.replace, path)
    except FileExistsError:
        raise  # the temp name was taken: that file is not ours to delete
    except BaseException:
        # The error that stopped the write is the one to raise, Ctrl+C above
        # all, even if the temp file cannot be removed.
        with contextlib.suppress(OSError):
            retry_while_in_use(temp.unlink, missing_ok=True)
        raise


def _open_private(name: str, flags: int) -> int:
    """
    This function opens a new file that only its owner can read or write.

    Args:
        name (str): The file.
        flags (int): What ``open`` asks for; its mode ``"x"`` never opens a
            file or link that is already there.

    Returns:
        int: The file descriptor.
    """
    return os.open(name, flags, 0o600)
