"""
This module provides an on-disk JSON response cache with a freshness window.

Every wrapper's ``cache_dir`` argument defaults to :data:`DEFAULT_CACHE_DIR`,
which :func:`resolve_cache_dir` turns into ``~/.cache/<package>`` when the
client is built (never at import, so a changed home directory is honoured).
``None`` or ``""`` means no on-disk cache.

A :class:`DiskCache` stores one JSON file per request. The file name is a
SHA-256 digest of the endpoint and the sorted request parameters with the secret
ones left out, so a key never reaches a file name and two callers with
different keys share one cached answer. A caller that keys its entries
another way (a POST body, say) passes its own ``key`` to :meth:`DiskCache.get`
and :meth:`DiskCache.put`; :func:`cache_key` gives the default one.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import contextlib  # For keeping the first error when the cleanup fails too
import enum  # For the one-member DefaultCacheDir enum
import hashlib  # For the SHA-256 digest that names a cache file
import json  # For the key digest input and the cached answers
import os  # For opening the temp file descriptor (os.fdopen)
import re  # For the pattern a caller's cache key must match
import stat  # For telling a regular-file entry from a link, FIFO or directory
import tempfile  # For the exclusive temp file a put writes first
import time  # For the clock an entry's age is measured against
from pathlib import Path  # For the cache directory and entry paths
from typing import TYPE_CHECKING, Any  # For type hints

from wrapkit._files import (
    retry_while_in_use,  # For replacing an entry another thread is reading
)

if TYPE_CHECKING:
    import logging  # For the logger type hint
    from collections.abc import Iterable, Sequence  # For parameter type hints

__all__ = [
    "DEFAULT_CACHE_DIR",
    "CacheDir",
    "DefaultCacheDir",
    "DiskCache",
    "cache_key",
    "cache_path",
    "resolve_cache_dir",
]


class DefaultCacheDir(enum.Enum):
    """
    This class is the type of :data:`DEFAULT_CACHE_DIR`, the "use the default cache" marker.

    A one-member enum rather than a ready-made path, so that the directory is
    resolved when a client is constructed, not when a module is imported. Being
    an enum member, it is a distinct value type checkers can narrow on, and it
    can never be confused with ``None``, which means "no on-disk cache".
    """

    DEFAULT_CACHE_DIR = "DEFAULT_CACHE_DIR"

    def __repr__(self) -> str:
        """
        This method returns the public name, so signatures read ``cache_dir=DEFAULT_CACHE_DIR``.

        Returns:
            str: The literal ``"DEFAULT_CACHE_DIR"``.
        """
        return "DEFAULT_CACHE_DIR"


#: Default value of a ``cache_dir`` argument: cache in ``~/.cache/<package>``.
DEFAULT_CACHE_DIR = DefaultCacheDir.DEFAULT_CACHE_DIR

#: What a ``cache_dir`` argument accepts.
CacheDir = str | Path | DefaultCacheDir | None

# What a cache key may look like: it becomes a file name in the directory.
_KEY_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,199}")

# Device names Windows reserves in any folder, with or without an extension:
# a file named "NUL.json" there is the null device, not a file.
_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{port}{n}" for port in ("COM", "LPT") for n in "123456789"}
)


def resolve_cache_dir(value: CacheDir, package: str) -> Path | None:
    """
    This function turns a ``cache_dir`` argument into the cache directory to use, if any.

    Nothing is created here; :class:`DiskCache` creates the directory.

    Args:
        value (CacheDir): The value passed to a client constructor.
        package (str): Directory name under ``~/.cache`` for the default.

    Returns:
        Path | None: ``~/.cache/<package>`` under the *current* home directory
        for :data:`DEFAULT_CACHE_DIR`, ``None`` for ``None`` or any other falsy
        value (caching off), otherwise the given path.
    """
    if isinstance(value, DefaultCacheDir):
        return Path.home() / ".cache" / package
    return Path(value) if value else None


def cache_key(
    endpoint: str,
    params: Iterable[tuple[str, Any]] | None,
    *,
    hidden: Iterable[str] = (),
) -> str:
    """
    This function returns the default key of a request: a SHA-256 digest, in hex.

    The digest covers the endpoint and the sorted request parameters, with the
    secret ones left out.

    Args:
        endpoint (str): The path or URL being requested.
        params (Iterable[tuple[str, Any]] | None): Request parameters as
            (name, value) pairs.
        hidden (Iterable[str]): Names of secret parameters, left out of the
            digest so a key never influences (or reaches) the file name.

    Returns:
        str: The key, 64 hex digits.
    """
    skip = set(hidden)
    signature = sorted((str(k), str(v)) for k, v in params or () if k not in skip)
    blob = json.dumps([endpoint, signature], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _checked_key(key: str) -> str:
    """
    This function returns a caller's cache key once it is known to be a safe file name.

    Args:
        key (str): The key.

    Returns:
        str: The same key.

    Raises:
        ValueError: If the key is empty, longer than 200 characters, starts
            with a dot or holds anything but ASCII letters, digits, ``.``,
            ``_`` and ``-`` (it could then leave the cache directory); or if
            its part before the first dot is a Windows device name (``CON``,
            ``NUL``, ``COM1`` and the like, in any letter case).
    """
    if not _KEY_PATTERN.fullmatch(key):
        msg = (
            "A cache key must be 1 to 200 ASCII letters, digits, '.', '_' or '-',"
            f" not starting with '.'; got {key!r}."
        )
        raise ValueError(msg)
    if key.split(".", 1)[0].upper() in _WINDOWS_DEVICES:
        msg = f"A cache key cannot be a Windows device name such as CON or NUL; got {key!r}."
        raise ValueError(msg)
    return key


def cache_path(
    cache_dir: Path | None,
    endpoint: str,
    params: Iterable[tuple[str, Any]] | None,
    *,
    hidden: Iterable[str] = (),
    suffix: str = ".json",
) -> Path | None:
    """
    This function returns the cache file for a request, or ``None`` when caching is off.

    Args:
        cache_dir (Path | None): Cache directory, or ``None`` if caching is off.
        endpoint (str): The path or URL being requested.
        params (Iterable[tuple[str, Any]] | None): Request parameters as
            (name, value) pairs.
        hidden (Iterable[str]): Names of secret parameters, left out of the
            digest so a key never influences (or reaches) the file name.
        suffix (str): File-name extension.

    Returns:
        Path | None: The cache file path (named by :func:`cache_key`), or
        ``None`` if caching is disabled.
    """
    if not cache_dir:
        return None
    return cache_dir / f"{cache_key(endpoint, params, hidden=hidden)}{suffix}"


class DiskCache:
    """
    This class is a directory of cached JSON answers, each fresh for ``ttl_seconds``.

    Only successful answers should be stored: callers :meth:`put` after their
    own error checks. Reads and writes use UTF-8.
    """

    def __init__(
        self,
        directory: Path | None,
        ttl_seconds: float,
        *,
        hidden: Iterable[str] = (),
        logger: logging.Logger | None = None,
    ) -> None:
        """
        This method sets up the cache and creates its directory.

        Args:
            directory (Path | None): Cache directory, or ``None`` for a cache
                that never hits and never stores.
            ttl_seconds (float): How long an entry stays fresh; ``0`` (or
                less) means never.
            hidden (Iterable[str]): Secret parameter names left out of the key.
            logger (logging.Logger | None): Receives DEBUG lines for hits and
                expired entries.
        """
        self.directory = directory
        self.ttl_seconds = ttl_seconds
        self.hidden = tuple(hidden)
        self.logger = logger
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def key(self, endpoint: str, params: Sequence[tuple[str, Any]] | None) -> str:
        """
        This method returns the default key of a request (see :func:`cache_key`).

        Args:
            endpoint (str): The path or URL being requested.
            params (Sequence[tuple[str, Any]] | None): Request parameters.

        Returns:
            str: The key, with this cache's secret parameters left out.
        """
        return cache_key(endpoint, params, hidden=self.hidden)

    def path(
        self,
        endpoint: str,
        params: Sequence[tuple[str, Any]] | None,
        *,
        key: str | None = None,
    ) -> Path | None:
        """
        This method returns the cache file for a request (see :func:`cache_path`).

        Args:
            endpoint (str): The path or URL being requested.
            params (Sequence[tuple[str, Any]] | None): Request parameters.
            key (str | None): The entry's key, which names the file; the
                default key of ``endpoint`` and ``params`` when ``None``.

        Returns:
            Path | None: The cache file, or ``None`` if caching is disabled.

        Raises:
            ValueError: If ``key`` is not a safe file name (ASCII letters,
                digits, ``.``, ``_`` and ``-``, not starting with a dot, at
                most 200 characters).
        """  # ruff: ignore[extraneous-docstring-exception] - raised by _checked_key
        if key is None:
            return cache_path(self.directory, endpoint, params, hidden=self.hidden)
        name = _checked_key(key)
        return self.directory / f"{name}.json" if self.directory else None

    def get(
        self,
        endpoint: str,
        params: Sequence[tuple[str, Any]] | None,
        *,
        key: str | None = None,
    ) -> tuple[bool, Any]:
        """
        This method looks up a fresh cached answer.

        Args:
            endpoint (str): The path or URL being requested, also named in
                the DEBUG lines.
            params (Sequence[tuple[str, Any]] | None): Request parameters.
            key (str | None): The entry's key (see :meth:`path`); the default
                key of ``endpoint`` and ``params`` when ``None``.

        Returns:
            tuple[bool, Any]: ``(True, payload)`` on a fresh hit, otherwise
            ``(False, None)``. A JSON ``null`` payload is a valid hit; a file
            that cannot be decoded (say, a truncated write) is a miss, and so
            is an entry that is not a regular file (a symlink, FIFO or
            directory), which is never followed or opened. An entry whose file
            time is ahead of the clock is expired.
        """
        file = self.path(endpoint, params, key=key)
        if file is None:
            return False, None
        try:
            # lstat, not stat: a symlink at the entry name is not followed.
            info = file.lstat()
        except OSError:
            return False, None
        if not stat.S_ISREG(info.st_mode):
            # put only ever leaves a regular file here. Anything else was put
            # there by someone else; reading it could follow a link out of the
            # directory or block for good on a FIFO.
            self._debug("Cache entry unreadable, ignored: %s", endpoint)
            return False, None
        # Whole nanoseconds: in float seconds, a file written a moment ago can
        # look a hair ahead of the clock.
        age_ns = time.time_ns() - info.st_mtime_ns
        age = age_ns / 1e9
        # Fresh only while 0 <= age < TTL. A TTL of zero (or less) always
        # refetches, and a file time ahead of the clock cannot be trusted: such
        # an entry would otherwise stay fresh until the clock caught up.
        if age_ns < 0 or not age < self.ttl_seconds:
            self._debug("Cache expired: %s (age %.0fs)", endpoint, age)
            return False, None
        try:
            payload = json.loads(file.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            self._debug("Cache entry unreadable, ignored: %s", endpoint)
            return False, None
        self._debug("Cache hit: %s (age %.0fs)", endpoint, age)
        return True, payload

    def put(
        self,
        endpoint: str,
        params: Sequence[tuple[str, Any]] | None,
        payload: object,
        *,
        key: str | None = None,
    ) -> None:
        """
        This method stores an answer (a no-op when caching is off).

        The answer is written to a new temp file in the cache directory, which
        then replaces the entry, so a reader never sees a half-written entry
        and an interrupted write leaves none. The temp file is created
        exclusively, under a random name and with mode ``0o600`` on POSIX
        (which the entry keeps), so it is never a file or link someone else
        put there, nor the temp file of another put of the same key.

        Windows refuses to replace an entry that another thread or program
        has open. The put then tries again for up to a second.

        Args:
            endpoint (str): The path or URL that was requested.
            params (Sequence[tuple[str, Any]] | None): Request parameters.
            payload (object): A JSON-serialisable answer.
            key (str | None): The entry's key (see :meth:`path`); the default
                key of ``endpoint`` and ``params`` when ``None``.

        Raises:
            OSError: If the entry cannot be written, or stays in use on
                Windows. The earlier entry is then unchanged.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by the file operations
        file = self.path(endpoint, params, key=key)
        if file is None:
            return
        # Encode first: an answer JSON cannot encode raises before any file
        # exists.
        text = json.dumps(payload)
        # mkstemp opens with O_CREAT | O_EXCL (plus O_NOFOLLOW where the OS has
        # it) and mode 0o600, drawing a new random name if one is taken.
        fd, name = tempfile.mkstemp(
            dir=file.parent, prefix=f"{file.name}.", suffix=".tmp"
        )
        temp = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(text)
            # A rename replaces whatever sits at the entry name, a symlink
            # included, without following it.
            retry_while_in_use(temp.replace, file)
        except BaseException:
            # The error that stopped the write is the one to raise, Ctrl+C
            # above all, even if the temp file cannot be removed.
            with contextlib.suppress(OSError):
                retry_while_in_use(temp.unlink, missing_ok=True)
            raise

    def _debug(self, msg: str, *args: object) -> None:
        """
        This method logs at DEBUG on the configured logger, if any.

        Args:
            msg (str): The format string.
            *args (object): Its arguments.
        """
        if self.logger is not None:
            self.logger.debug(msg, *args)
