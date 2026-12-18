"""
HTTP helpers: retries with backoff, a request-rate throttle, a User-Agent.

:func:`request_with_retries` (``requests``, any method) and
:func:`arequest_with_retries` (``httpx``), with their GET shorthands
:func:`get_with_retries` and :func:`aget_with_retries`, retry rate limits
(429), server hiccups (500, 502, 503, 504) and transport failures (refused or
dropped connections, timeouts, truncated bodies). The wait doubles each time,
with jitter, capped at ``max_wait``. A ``Retry-After`` header in seconds on a
429 or 503 wins and is honoured in full up to ``max_retry_after``; a longer one
is not retried early: the answer is returned at once, so the client never comes
back before the server allows. Every other answer is returned at once, whatever
its status: the caller decides what an error looks like for its API.
:class:`RetryPolicy` changes these rules: the backoff's growth factor
(``growth``), ``Retry-After`` as a lower bound on the backoff rather than a
replacement (``retry_after_floor``) and the transport errors that are retried
(``transport_errors``, ``retry_certificate_errors``). A subclass that
overrides :meth:`RetryPolicy.wait` gives the backoff another shape.

Retry lines are logged at WARNING with only a caller-chosen label and a short
reason (``HTTP 503`` or the exception class name), never the URL, so a key in
the query string cannot leak through them. A caller can log its own line
instead (``on_retry``, which receives a :class:`RetryEvent`), can retry an
answer the status rules would return, such as an error reported inside a 200
answer (``retry_answer``), can see every answer, retried ones included,
to meter usage, say (``on_answer``), can log the request line before every
attempt (``before_attempt``), can hold a lock or other context manager around
each attempt's send but not its back-off (``attempt_guard``) and can report a ``Retry-After`` too long to wait
out in its own words (``on_give_up``, which receives a :class:`GiveUpEvent`).

Sessions that retry inside urllib3 (an ``HTTPAdapter`` with a ``Retry``) get
the same rules from :class:`ThrottledRetry`, which also makes every retry wait
on a :class:`Throttle`; :func:`adapter_session` builds such a session. Built
with :meth:`ThrottledRetry.from_args` instead, the retry keeps urllib3's own
rules (its backoff, its ``Retry-After`` handling, ``RetryError`` when retries
run out) and only adds the throttle; ``refused`` statuses are never retried.
:func:`gate_session` makes the retries of a session someone else built wait
on a throttle, keeping their settings, and :class:`RedirectGate` makes a
session wait on it before following a redirect.

A :class:`Throttle` keeps requests within a :class:`RateLimit`, sharing its
budget with every throttle of the same key; one built ``within`` another also
counts against the outer budget (an endpoint inside an API's). The client
classes declare such limits per endpoint with :class:`EndpointLimit`.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import random
import re
import ssl
import tempfile
import threading
import time
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import httpx
import requests

# urllib3's names as requests re-exports them: urllib3 is requests' dependency,
# not one of wrapkit's own.
from requests.adapters import HTTPAdapter, MaxRetryError, ResponseError, Retry

if TYPE_CHECKING:
    import logging
    from collections.abc import Callable, Collection, Mapping
    from types import TracebackType

    from urllib3.connectionpool import ConnectionPool
    from urllib3.response import BaseHTTPResponse

__all__ = [
    "ASYNC_RETRY_ERRORS",
    "RETRY_ERRORS",
    "AsyncThrottle",
    "EndpointLimit",
    "GiveUpEvent",
    "QuotaExhausted",
    "RateLimit",
    "RateLimitError",
    "RedirectGate",
    "RetryEvent",
    "RetryPolicy",
    "Throttle",
    "ThrottledRetry",
    "adapter_session",
    "aget_with_retries",
    "arequest_with_retries",
    "gate_session",
    "get_with_retries",
    "request_with_retries",
    "user_agent",
]

#: ``requests`` transport failures worth another try. Anything else, such as a
#: malformed URL, fails at once, and so does a failed certificate check (an
#: ``SSLError`` is a ``ConnectionError``; see :func:`_cannot_heal`).
RETRY_ERRORS: tuple[type[Exception], ...] = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)

#: ``httpx`` transport failures worth another try.
ASYNC_RETRY_ERRORS: tuple[type[Exception], ...] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


def _cannot_heal(exc: BaseException) -> bool:
    """
    Tell whether a transport error is a certificate failure a retry won't fix.

    ``requests`` and ``httpx`` wrap :class:`ssl.SSLCertVerificationError` a few
    layers deep (as an argument, a ``reason`` or the cause). Other SSL errors,
    such as a connection dropped mid-handshake, can be transient and are still
    retried.

    Args:
        exc (BaseException): The error a request raised.

    Returns:
        bool: ``True`` when a certificate check failed somewhere in the chain.
    """
    seen: set[int] = set()
    pending: list[object] = [exc]
    while pending:
        err = pending.pop()
        if not isinstance(err, BaseException) or id(err) in seen:
            continue
        seen.add(id(err))
        if isinstance(err, ssl.SSLCertVerificationError):
            return True
        pending.extend((err.__cause__, err.__context__, getattr(err, "reason", None)))
        pending.extend(err.args)
    return False


def _retryable(
    exc: BaseException,
    policy: RetryPolicy,
    default: tuple[type[BaseException], ...],
) -> bool:
    """
    Tell whether a transport error is worth another try under ``policy``.

    Args:
        exc (BaseException): The error a request raised.
        policy (RetryPolicy): The retry rules.
        default (tuple[type[BaseException], ...]): The errors retried when
            ``policy.transport_errors`` is ``None``.

    Returns:
        bool: ``True`` when ``exc`` is one of the errors retried and not a
        failed certificate check (unless the policy retries those too).
    """
    errors = default if policy.transport_errors is None else policy.transport_errors
    if not isinstance(exc, errors):
        return False
    return policy.retry_certificate_errors or not _cannot_heal(exc)


def _jitter() -> float:
    """
    Return a random factor that spreads retry waits by plus or minus 20%.

    Clients that failed together would otherwise retry together. Tests patch
    this (or pass ``jitter=False``) to get exact waits.

    Returns:
        float: A factor between 0.8 and 1.2.
    """
    return random.uniform(0.8, 1.2)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - jitter, not cryptography


#: A number of seconds followed by a unit word, such as ``"30 seconds"``,
#: ``"21724 sec"`` or ``"5s"``, which some servers send as ``Retry-After``.
_SECONDS_WITH_UNIT = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:s|secs?|seconds?)", re.IGNORECASE
)


def _parse_retry_after(header: str) -> float | None:
    """
    Read a ``Retry-After`` value given in seconds.

    Args:
        header (str): The header value.

    Returns:
        float | None: The seconds, or ``None`` for an HTTP date, a negative
        number, NaN, another unit or any other text.
    """
    text = header.strip()
    try:
        seconds = float(text)
    except ValueError:
        match = _SECONDS_WITH_UNIT.fullmatch(text)
        if match is None:
            return None
        seconds = float(match.group(1))
    return seconds if seconds >= 0 else None  # also None for NaN


@dataclass(frozen=True)
class RetryPolicy:
    """
    When to retry a request and how long to wait.

    For another shape of backoff, such as a linear ``backoff * attempt``,
    subclass it and override :meth:`wait` (and :meth:`retry_after`, to read
    ``Retry-After`` differently). The retry functions and
    :class:`ThrottledRetry` get every wait from :meth:`wait`, and every
    server wait from :meth:`retry_after` (through :meth:`gives_up` too),
    and from nothing else. A subclass that only overrides methods needs no
    ``@dataclass`` decorator; ``dataclasses.replace``, which
    :class:`~wrapkit.client.BaseClient` uses to apply its ``max_retries``
    option, keeps the subclass.

    Attributes:
        max_retries (int): Retries after the first attempt (``0`` disables
            retrying).
        statuses (frozenset[int]): HTTP statuses that are retried.
        retry_after_statuses (frozenset[int]): Statuses whose
            ``Retry-After`` header (in seconds) sets the wait.
        backoff (float): First wait in seconds, multiplied by ``growth`` for
            each further retry. Must not be negative.
        max_wait (float): Cap on any single backoff wait.
        max_retry_after (float): Longest server ``Retry-After`` that is waited
            out (it is not cut to ``max_wait``). A longer one ends the retries:
            :func:`get_with_retries` returns that answer at once.
        jitter (bool): Spread waits by plus or minus 20%.
        default_retry_after (float | None): The wait for a status in
            ``retry_after_statuses`` that came without a usable
            ``Retry-After``, treated as if the server had sent it (so one
            above ``max_retry_after`` ends the retries too). ``None``, the
            default, falls back to the backoff.
        growth (float): Factor between two backoff waits: the wait after
            failed attempt ``n`` is ``backoff * growth ** (n - 1)``, then
            jitter, then the ``max_wait`` cap. ``2.0`` doubles it; ``1.0``
            keeps it constant. Must be at least 1.
        retry_after_floor (bool): Treat a usable ``Retry-After`` (or
            ``default_retry_after``) as the shortest wait rather than the
            wait itself: the wait is the larger of the backoff wait and
            those seconds. A ``Retry-After`` above ``max_retry_after`` still
            ends the retries. ``False``, the default, waits the
            ``Retry-After`` alone.
        transport_errors (tuple[type[BaseException], ...] | None): Transport
            errors that are retried. ``None``, the default, means
            :data:`RETRY_ERRORS` for ``requests`` and
            :data:`ASYNC_RETRY_ERRORS` for ``httpx``; ``()`` retries none. A
            failed certificate check is never retried. Only the retry loops
            (:func:`request_with_retries` and its twins) read it;
            :class:`ThrottledRetry` leaves transport errors to urllib3.
        retry_certificate_errors (bool): Retry a failed certificate check
            like any other transport error in ``transport_errors`` (and, in
            :class:`ThrottledRetry`, like any other error urllib3 retries).
            ``False``, the default, raises it at once.
    """

    max_retries: int = 4
    statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504})
    retry_after_statuses: frozenset[int] = frozenset({429, 503})
    backoff: float = 1.0
    max_wait: float = 30.0
    max_retry_after: float = 120.0
    jitter: bool = True
    default_retry_after: float | None = None
    growth: float = 2.0
    retry_after_floor: bool = False
    transport_errors: tuple[type[BaseException], ...] | None = None
    retry_certificate_errors: bool = False

    def __post_init__(self) -> None:
        """
        Reject a shrinking backoff and a negative one.

        Raises:
            ValueError: If ``growth`` is below 1 or ``backoff`` is negative
                (NaN counts as either).
        """
        if not self.growth >= 1:
            msg = f"RetryPolicy.growth must be at least 1, got {self.growth!r}."
            raise ValueError(msg)
        if not self.backoff >= 0:
            msg = f"RetryPolicy.backoff must not be negative, got {self.backoff!r}."
            raise ValueError(msg)

    def retry_after(self, status: int | None, header: str | None) -> float | None:
        """
        Return the server's ``Retry-After`` in seconds, if it applies.

        A subclass may override it to read the header differently;
        :meth:`gives_up` and :meth:`wait` call it.

        Only statuses in ``retry_after_statuses`` count. A bare number of
        seconds is read, and so is one followed by a unit word for seconds
        (``"30 seconds"``, ``"21724 sec"``, ``"5s"``). HTTP-date values, other
        units, negative numbers and NaN are not usable; for those, and for a
        missing header, ``default_retry_after`` is returned.

        Args:
            status (int | None): The HTTP status, or ``None`` for a transport
                error.
            header (str | None): The ``Retry-After`` header, if any.

        Returns:
            float | None: Seconds the server asks for (or
            ``default_retry_after``), or ``None``.
        """
        if status not in self.retry_after_statuses:
            return None
        seconds = _parse_retry_after(header) if header else None
        return self.default_retry_after if seconds is None else seconds

    def gives_up(self, status: int | None, header: str | None) -> bool:
        """
        Tell whether the server asks for a longer wait than will be honoured.

        Args:
            status (int | None): The HTTP status.
            header (str | None): The ``Retry-After`` header, if any.

        Returns:
            bool: True when ``Retry-After`` exceeds ``max_retry_after``.
        """
        seconds = self.retry_after(status, header)
        return seconds is not None and seconds > self.max_retry_after

    def wait(
        self, attempt: int, status: int | None = None, retry_after: str | None = None
    ) -> float:
        """
        Return how long to wait after failed attempt ``attempt``.

        The only source of waits for the retry functions and
        :class:`ThrottledRetry`; a subclass may override it (see the class
        docstring).

        A ``Retry-After`` in seconds on a 429 or 503 (or
        ``default_retry_after`` when there is none) is returned as is, up to
        ``max_retry_after``; the backoff (``backoff * growth ** (attempt -
        1)``, with jitter) is capped at ``max_wait``. With
        ``retry_after_floor`` the larger of the two is returned, each under
        its own cap. HTTP-date ``Retry-After`` values are not parsed and fall
        back to the backoff.

        Args:
            attempt (int): The attempt that just failed, starting at 1.
            status (int | None): Its HTTP status, or ``None`` for a transport
                error.
            retry_after (str | None): Its ``Retry-After`` header, if any.

        Returns:
            float: Seconds to wait.
        """
        seconds = self.retry_after(status, retry_after)
        if seconds is not None and not self.retry_after_floor:
            return min(seconds, self.max_retry_after)
        factor = _jitter() if self.jitter else 1.0
        backoff = min(
            self.backoff * self.growth ** (attempt - 1) * factor, self.max_wait
        )
        if seconds is None:
            return backoff
        return max(backoff, min(seconds, self.max_retry_after))


class RateLimitError(ValueError):
    """A caller asked for a faster rate than the provider's limit allows."""


class QuotaExhausted(RuntimeError):  # ruff: ignore[error-suffix-on-exception-name] - reads as a state, like StopIteration
    """A provider's daily request quota is used up; no request was sent."""


@dataclass(frozen=True)
class RateLimit:
    """
    A provider's published request limit, enforced by :class:`Throttle`.

    The spacing between requests is the strictest of ``requests_per_second``,
    ``per_minute`` and ``per_hour`` (``per_hour=1000`` means one request every
    3.6 s), so no window can ever be exceeded. ``per_day`` is a rolling 24-hour
    count: when it is reached the throttle raises :class:`QuotaExhausted`
    instead of sleeping for hours.

    Attributes:
        requests_per_second (float | None): Fastest rate allowed.
        per_minute (int | None): Most requests in any 60 seconds.
        per_hour (int | None): Most requests in any hour.
        per_day (int | None): Most requests in any 24 hours.
        source (str): Where the limit is stated (a URL, a robots.txt
            ``Crawl-delay``, or "no published limit" for a chosen default).
    """

    requests_per_second: float | None = None
    per_minute: int | None = None
    per_hour: int | None = None
    per_day: int | None = None
    source: str = ""

    def __post_init__(self) -> None:
        """
        Reject non-positive limits.

        Raises:
            ValueError: If any given limit is zero or negative.
        """
        for name in ("requests_per_second", "per_minute", "per_hour", "per_day"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                msg = f"RateLimit.{name} must be positive, got {value!r}."
                raise ValueError(msg)

    @property
    def interval(self) -> float:
        """
        Minimum seconds between two requests (``0.0`` for no spacing).

        Returns:
            float: The strictest spacing implied by the per-second, per-minute
            and per-hour limits.
        """
        gaps = [0.0]
        if self.requests_per_second:
            gaps.append(1.0 / self.requests_per_second)
        if self.per_minute:
            gaps.append(60.0 / self.per_minute)
        if self.per_hour:
            gaps.append(3600.0 / self.per_hour)
        return max(gaps)

    def describe(self) -> str:
        """
        Return the limit in words, for README tables and error messages.

        Returns:
            str: For example ``"1 request every 2 s; 25 per day"``.
        """
        parts = []
        if self.interval:
            parts.append(f"1 request every {self.interval:g} s")
        if self.per_day:
            parts.append(f"{self.per_day} per day")
        text = "; ".join(parts) or "no limit"
        return f"{text} ({self.source})" if self.source else text


@dataclass(frozen=True)
class EndpointLimit:
    """
    The limit of one endpoint, declared in a client's ``rate_limits``.

    :class:`~wrapkit.client.BaseClient` and
    :class:`~wrapkit.client.AsyncBaseClient` build a :class:`Throttle` for
    each entry of their ``rate_limits`` table, on first use, and pick it by
    the request's URL (or by name, ``_send(throttle="name")``). A bare
    :class:`RateLimit` in the table means ``EndpointLimit(limit)``.

    Attributes:
        limit (RateLimit): The endpoint's published limit.
        key (str | None): The throttle key its budget is shared under.
            ``None`` derives one from the entry's name: the client's throttle
            key and the path for a path below the base URL
            (``"api.example.org/datasets/abc"``), the host for a scheme and
            host (``"files.example.org"``), the host and the path for a
            longer URL. Two entries with one key are one budget, so they
            must state the same limit.
        within (bool): Requests to the endpoint also count against the
            client's default throttle: they wait on the endpoint's budget
            first, then on the client's.
        match (bool): Chosen by the request's URL. ``False``: never chosen
            by URL, only by name (``_send(throttle="name")``), so the name
            may be any word (a JSON-RPC method's, say).
    """

    limit: RateLimit
    key: str | None = None
    within: bool = False
    match: bool = True


class _SharedState:
    """Request history shared by every throttle with the same key."""

    def __init__(self) -> None:
        """Start with no request recorded."""
        self.last: float | None = None
        self.lock = threading.Lock()
        # One daily ledger per key, so every client counts against one quota.
        self.ledger: _DayLedger | None = None
        # One asyncio lock per event loop, shared by every AsyncThrottle of
        # the key, so two clients in one loop cannot send at the same instant.
        self.async_locks: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}

    def async_lock(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        """
        Return the key's asyncio lock for ``loop``, creating it once.

        Args:
            loop (asyncio.AbstractEventLoop): The running loop.

        Returns:
            asyncio.Lock: The lock every throttle of this key uses in ``loop``.
        """
        with self.lock:
            entry = self.async_locks.get(id(loop))
            if entry is None or entry[0] is not loop:
                # Drop locks of closed loops so the map does not grow.
                self.async_locks = {
                    k: v for k, v in self.async_locks.items() if not v[0].is_closed()
                }
                entry = (loop, asyncio.Lock())
                self.async_locks[id(loop)] = entry
            return entry[1]


#: One state per throttle key, so every client of a provider in this process
#: (and every thread) draws on the same budget.
_SHARED: dict[str, _SharedState] = {}
_SHARED_LOCK = threading.Lock()


def _shared_state(key: str | None) -> _SharedState:
    """
    Return the state for ``key``, or a private one when ``key`` is ``None``.

    Args:
        key (str | None): Throttle key, usually the provider's host.

    Returns:
        _SharedState: The state to use.
    """
    if key is None:
        return _SharedState()
    with _SHARED_LOCK:
        return _SHARED.setdefault(key, _SharedState())


class _DayLedger:
    """
    Rolling 24-hour request count, kept on disk so it survives restarts.

    The file holds the epoch times of the requests of the last 24 hours. It is
    rewritten atomically after each request. Processes running at the same time
    do not lock it, so they can undercount; the in-process count stays exact.
    """

    def __init__(self, limit: int, path: Path | None) -> None:
        """
        Load the times still inside the window.

        Args:
            limit (int): Most requests in any 24 hours.
            path (Path | None): The ledger file, or ``None`` to keep the count
                in memory only.
        """
        self.limit = limit
        self.path = path
        self.times: list[float] = []
        if path is not None and path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.times = [float(t) for t in raw]
            except (ValueError, TypeError, OSError):
                self.times = []  # an unreadable ledger starts afresh
        self._prune()

    def _prune(self) -> None:
        """Drop times older than 24 hours."""
        cutoff = time.time() - _DAY
        self.times = [t for t in self.times if t > cutoff]

    def check(self) -> None:
        """
        Raise when the quota is used up.

        Raises:
            QuotaExhausted: If ``limit`` requests were made in the last 24 h.
        """
        self._prune()
        if len(self.times) >= self.limit:
            free_in = self.times[0] + _DAY - time.time()
            msg = (
                f"Daily quota of {self.limit} requests used up; the next "
                f"request is allowed in {free_in / 3600:.1f} h."
            )
            raise QuotaExhausted(msg)

    def record(self) -> None:
        """Add a request now and save the ledger."""
        self.times.append(time.time())
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self.times, fh)
        Path(tmp).replace(self.path)


_DAY = 86400.0


def _ledger_path(key: str | None, ledger_dir: Path | None) -> Path | None:
    """
    Return where a key's daily ledger lives.

    Args:
        key (str | None): Throttle key; without one the count stays in memory.
        ledger_dir (Path | None): Directory; ``~/.cache/wrapkit/rate_limits``
            when ``None``.

    Returns:
        Path | None: The ledger file, or ``None`` when there is no key.
    """
    if key is None:
        return None
    base = ledger_dir or Path.home() / ".cache" / "wrapkit" / "rate_limits"
    safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in key)
    return base / f"{safe}.json"


class Throttle:
    """
    Keep requests within a rate, and within a provider's limit if one is given.

    Call :meth:`wait` right before each network request (never for cache hits).
    The first request never waits.

    Without ``limit`` it keeps ``1 / requests_per_second`` seconds between
    requests, and ``None`` or ``0`` turns it off. With ``limit`` the provider's
    limit is a hard ceiling: ``requests_per_second`` may only slow it down,
    ``None`` or ``0`` means "as fast as the limit allows", and asking for more
    raises :class:`RateLimitError`. Throttles built with the same ``key`` share
    one request history in this process, across instances and threads.

    A throttle built ``within`` another (an endpoint's budget inside the
    API's) waits on its own budget first, then on the outer one, so the outer
    slot is taken closest to the send.
    """

    def __init__(
        self,
        requests_per_second: float | None = None,
        logger: logging.Logger | None = None,
        *,
        limit: RateLimit | None = None,
        key: str | None = None,
        ledger_dir: Path | None = None,
        within: Throttle | None = None,
    ) -> None:
        """
        Set the rate.

        Args:
            requests_per_second (float | None): The caller's rate; ``None`` or
                ``0`` for no throttle (or, with ``limit``, the limit's rate).
            logger (logging.Logger | None): Receives a DEBUG line per sleep.
            limit (RateLimit | None): The provider's limit, never exceeded.
            key (str | None): Shares the request history (and the daily
                ledger) with every throttle of the same key.
            ledger_dir (Path | None): Where daily ledgers are kept.
            within (Throttle | None): An outer throttle every request also
                waits on, after this one.

        Raises:
            RateLimitError: If ``requests_per_second`` is faster than
                ``limit`` allows.
        """
        asked = 1.0 / requests_per_second if requests_per_second else 0.0
        if limit is not None and asked and asked < limit.interval - 1e-9:
            msg = (
                f"requests_per_second={requests_per_second} exceeds the "
                f"provider's limit: {limit.describe()}."
            )
            raise RateLimitError(msg)
        self.limit = limit
        self.interval = max(asked, limit.interval if limit else 0.0)
        self.logger = logger
        self.within = within
        self._state = _shared_state(key)
        self._ledger = (
            self._shared_ledger(limit.per_day, _ledger_path(key, ledger_dir))
            if limit is not None and limit.per_day
            else None
        )

    def _shared_ledger(self, per_day: int, path: Path | None) -> _DayLedger:
        """
        Return the key's daily ledger, creating it on first use.

        Every throttle of a key counts against one ledger; if two of them
        state different daily limits, the stricter one applies.

        Args:
            per_day (int): Most requests in any 24 hours.
            path (Path | None): The ledger file.

        Returns:
            _DayLedger: The shared ledger.
        """
        with self._state.lock:
            ledger = self._state.ledger
            if ledger is None:
                ledger = self._state.ledger = _DayLedger(per_day, path)
            else:
                ledger.limit = min(ledger.limit, per_day)
            return ledger

    def _shortfall(self) -> float:
        """
        Return how long the next request must wait (``0.0`` for none).

        Returns:
            float: Seconds still to wait.
        """
        last = self._state.last
        if not self.interval or last is None:
            return 0.0
        return self.interval - (time.monotonic() - last)

    def _log(self, wait: float) -> None:
        """
        Log a sleep at DEBUG.

        Args:
            wait (float): The sleep in seconds.
        """
        if self.logger is not None:
            self.logger.debug("Throttling: sleeping %.3fs", wait)

    def _admit(self) -> None:
        """Record the request in the shared history and the daily ledger."""
        if self._ledger is not None:
            self._ledger.record()
        self._state.last = time.monotonic()

    def _check_quota(self) -> None:
        """
        Raise when this throttle's daily quota, or an outer one's, is used up.

        Records nothing. An inner throttle calls it on its ``within`` before
        taking its own slot, so a used-up outer quota costs no inner slot.

        Raises:
            QuotaExhausted: If a daily quota on the chain is used up.
        """  # ruff: ignore[docstring-extraneous-exception] - raised by the ledger
        if self._ledger is not None:
            with self._state.lock:
                self._ledger.check()
        if self.within is not None:
            self.within._check_quota()  # ruff: ignore[private-member-access] - another Throttle

    def wait(self) -> None:
        """
        Sleep just enough to respect the rate, then record the request.

        When a daily quota is used up, :class:`QuotaExhausted` propagates from
        the ledger and nothing is recorded or sent. With ``within``, the outer
        throttle is waited on after this one; a used-up quota of this
        throttle takes no outer slot or daily count.
        """
        if self.within is not None:
            self.within._check_quota()  # ruff: ignore[private-member-access] - another Throttle
        if self.interval or self._ledger is not None:
            with self._state.lock:
                if self._ledger is not None:
                    self._ledger.check()
                wait = self._shortfall()
                if wait > 0:
                    self._log(wait)
                    time.sleep(wait)
                self._admit()
        if self.within is not None:
            self.within.wait()


class AsyncThrottle(Throttle):
    """
    The async twin of :class:`Throttle`; its waits do not block the loop.

    One throttle can serve several event loops in turn (one ``asyncio.run`` per
    call, for example): its lock is made for the loop that is running, and
    shared by every throttle with the same key in that loop.
    """

    def __init__(
        self,
        requests_per_second: float | None = None,
        logger: logging.Logger | None = None,
        *,
        limit: RateLimit | None = None,
        key: str | None = None,
        ledger_dir: Path | None = None,
        within: AsyncThrottle | None = None,
    ) -> None:
        """
        Set the rate.

        Args:
            requests_per_second (float | None): As for :class:`Throttle`.
            logger (logging.Logger | None): Receives a DEBUG line per sleep.
            limit (RateLimit | None): The provider's limit, never exceeded.
            key (str | None): Shares the request history with every throttle
                of the same key.
            ledger_dir (Path | None): Where daily ledgers are kept.
            within (AsyncThrottle | None): An outer throttle every request
                also waits on, after this one.
        """
        super().__init__(
            requests_per_second,
            logger,
            limit=limit,
            key=key,
            ledger_dir=ledger_dir,
            within=within,
        )

    async def await_turn(self) -> None:
        """
        Sleep just enough to respect the rate; concurrent callers queue up.

        When a daily quota is used up, :class:`QuotaExhausted` propagates from
        the ledger and nothing is recorded or sent. With ``within``, the outer
        throttle is waited on after this one, as in :meth:`Throttle.wait`.
        """
        if self.within is not None:
            self.within._check_quota()  # ruff: ignore[private-member-access] - another Throttle
        if self.interval or self._ledger is not None:
            # The key's lock for this loop: every AsyncThrottle of the key
            # queues on it. A lock that once had a waiter belongs to that loop
            # for good.
            async with self._state.async_lock(asyncio.get_running_loop()):
                if self._ledger is not None:
                    self._ledger.check()
                wait = self._shortfall()
                if wait > 0:
                    self._log(wait)
                    await asyncio.sleep(wait)
                self._admit()
        if self.within is not None:
            await cast("AsyncThrottle", self.within).await_turn()


@dataclass(frozen=True)
class RetryEvent:
    """
    A retry about to happen, as passed to an ``on_retry`` callback.

    The retry loops build one before each wait and either log it (the default
    WARNING line, see :func:`request_with_retries`) or hand it to
    ``on_retry``.

    Attributes:
        method (str): The HTTP method, upper case.
        label (str): Secret-free name of the request (the loop's ``label``,
            else the URL).
        wait (float): Seconds until the retry.
        attempt (int): The attempt about to be made, starting at 2.
        attempts (int): Total attempts allowed.
        reason (str): Why the previous attempt failed, as the default line
            gives it: ``"HTTP 503"`` or the exception's class name.
        status (int | None): The failed attempt's HTTP status, or ``None``
            for a transport error.
        error (BaseException | None): The transport error, or ``None`` for
            an answer.
    """

    method: str
    label: str
    wait: float
    attempt: int
    attempts: int
    reason: str
    status: int | None = None
    error: BaseException | None = None


@dataclass(frozen=True)
class GiveUpEvent:
    """
    A ``Retry-After`` too long to wait out, as passed to ``on_give_up``.

    The retry functions build one when a server asks for a longer wait than
    ``max_retry_after`` and return its answer at once.

    Attributes:
        label (str): Secret-free name of the request.
        retry_after (str | None): The ``Retry-After`` header as received,
            or ``None`` when ``default_retry_after`` applied.
        seconds (float | None): The wait the policy read from it (or
            ``default_retry_after``).
        max_retry_after (float): The longest wait the policy honours.
    """

    label: str
    retry_after: str | None
    seconds: float | None
    max_retry_after: float


def _log_retry(logger: logging.Logger | None, event: RetryEvent) -> None:
    """
    Log at WARNING that a request is about to be retried.

    Args:
        logger (logging.Logger | None): Where to log, if anywhere.
        event (RetryEvent): The retry.
    """
    if logger is not None:
        logger.warning(
            "Retrying %s %s in %.1fs (attempt %d/%d): %s",
            event.method,
            event.label,
            event.wait,
            event.attempt,
            event.attempts,
            event.reason,
        )


def _announce_retry(
    logger: logging.Logger | None,
    on_retry: Callable[[RetryEvent], None] | None,
    event: RetryEvent,
) -> None:
    """
    Report a retry to ``on_retry``, or log the default line when there is none.

    Args:
        logger (logging.Logger | None): Receives the default line.
        on_retry (Callable[[RetryEvent], None] | None): The caller's callback.
        event (RetryEvent): The retry.
    """
    if on_retry is None:
        _log_retry(logger, event)
    else:
        on_retry(event)


def _log_gave_up(
    logger: logging.Logger | None, name: str, retry_after: str | None
) -> None:
    """
    Warn that a server's ``Retry-After`` is too long to wait out.

    Args:
        logger (logging.Logger | None): The logger; nothing is logged when
            ``None``.
        name (str): Secret-free name of the request.
        retry_after (str | None): The ``Retry-After`` header.
    """
    if logger is not None:
        logger.warning(
            "%s: server asks to retry after %ss, longer than the retry policy "
            "allows; not retrying",
            name,
            retry_after,
        )


def _received[RespT: (requests.Response, httpx.Response)](
    resp: RespT,
    attempt: int,
    name: str,
    started: float,
    logger: logging.Logger | None,
    on_answer: Callable[[RespT, int], None] | None,
) -> None:
    """
    Log an answer at DEBUG, then pass it to ``on_answer``.

    Args:
        resp (RespT): The answer.
        attempt (int): The attempt that got it, starting at 1.
        name (str): Secret-free name of the request.
        started (float): ``time.monotonic()`` when the attempt was sent.
        logger (logging.Logger | None): Receives the DEBUG line.
        on_answer (Callable[[RespT, int], None] | None): The caller's
            callback.
    """
    if logger is not None:
        logger.debug(
            "HTTP %s for %s in %.2fs",
            resp.status_code,
            name,
            time.monotonic() - started,
        )
    if on_answer is not None:
        on_answer(resp, attempt)


def _verdict[RespT: (requests.Response, httpx.Response)](
    resp: RespT,
    policy: RetryPolicy,
    attempt: int,
    name: str,
    logger: logging.Logger | None,
    retry_answer: Callable[[RespT, int], float | None] | None = None,
    on_give_up: Callable[[GiveUpEvent], None] | None = None,
) -> float | None:
    """
    Decide what follows an answer: return it, or wait and retry.

    Args:
        resp (RespT): The answer.
        policy (RetryPolicy): The retry rules.
        attempt (int): The attempt that got it, starting at 1.
        name (str): Secret-free name of the request, for log lines.
        logger (logging.Logger | None): Receives the "not retrying" warning.
        retry_answer (Callable[[RespT, int], float | None] | None): Asked
            first, while a retry is still allowed; a number of seconds
            retries after that wait (a negative one counts as 0), ``None``
            leaves the answer to the status rules.
        on_give_up (Callable[[GiveUpEvent], None] | None): Called instead
            of the "not retrying" warning.

    Returns:
        float | None: Seconds to wait before the retry, or ``None`` when the
        answer is final.
    """
    if attempt > policy.max_retries:
        return None
    if retry_answer is not None:
        pause = retry_answer(resp, attempt)
        if pause is not None:
            return max(pause, 0.0)
    if resp.status_code not in policy.statuses:
        return None
    header = resp.headers.get("Retry-After")
    if policy.gives_up(resp.status_code, header):
        if on_give_up is None:
            _log_gave_up(logger, name, header)
        else:
            seconds = policy.retry_after(resp.status_code, header)
            on_give_up(GiveUpEvent(name, header, seconds, policy.max_retry_after))
        return None
    return policy.wait(attempt, resp.status_code, header)


def request_with_retries(  # ruff: ignore[too-many-arguments] - keyword-only request options
    session: requests.Session,
    method: str,
    url: str,
    *,
    policy: RetryPolicy | None = None,
    throttle: Throttle | None = None,
    logger: logging.Logger | None = None,
    label: str | None = None,
    retry_answer: Callable[[requests.Response, int], float | None] | None = None,
    on_retry: Callable[[RetryEvent], None] | None = None,
    on_answer: Callable[[requests.Response, int], None] | None = None,
    on_give_up: Callable[[GiveUpEvent], None] | None = None,
    before_attempt: Callable[[int], None] | None = None,
    attempt_guard: Callable[[], contextlib.AbstractContextManager[object]]
    | None = None,
    **kwargs: Any,
) -> requests.Response:
    """
    Send a ``method`` request to ``url`` with ``session``, retrying transient failures.

    A ``GET`` goes through ``session.get`` and any other method through
    ``session.request``, so a test double that only defines ``get`` keeps
    working for GETs. Only retry methods the server treats as safe to repeat:
    a POST is retried like any other request.

    Before each retry wait, the line ``Retrying <METHOD> <label> in <wait>s
    (attempt <n>/<total>): <reason>`` is logged at WARNING on ``logger``,
    unless ``on_retry`` is given, which then receives the
    :class:`RetryEvent` instead.

    Args:
        session (requests.Session): The session to use.
        method (str): The HTTP method, such as ``"GET"`` or ``"POST"``
            (any case).
        url (str): The URL.
        policy (RetryPolicy | None): Retry rules; the default
            :class:`RetryPolicy` when ``None``.
        throttle (Throttle | None): Waited on before every attempt.
        logger (logging.Logger | None): Receives retry warnings and a DEBUG
            line per answer.
        label (str | None): Secret-free name of the request for log lines;
            the URL when ``None`` (only safe when the URL holds no key).
        retry_answer (Callable[[requests.Response, int], float | None] | None):
            Called with each answer and the attempt that got it (from 1)
            while a retry is still allowed, before the status rules. A
            number retries after that many seconds (the reason is ``HTTP
            <status>``); ``None`` leaves the answer to the status rules. For
            an API that reports throttling inside a 200 answer, say. With
            ``stream=True`` it must not read the body of an answer it lets
            through, or the caller gets it already read.
        on_retry (Callable[[RetryEvent], None] | None): Called before each
            retry wait instead of logging the WARNING line.
        on_answer (Callable[[requests.Response, int], None] | None): Called
            with every answer received and the attempt that got it (from
            1), those that are then retried included, before the retry
            decision (and before ``retry_answer``). Not called for a
            transport error.
        on_give_up (Callable[[GiveUpEvent], None] | None): Called instead
            of the WARNING ``<label>: server asks to retry after <header>s,
            longer than the retry policy allows; not retrying`` when a
            ``Retry-After`` exceeds ``max_retry_after``.
        before_attempt (Callable[[int], None] | None): Called with the
            attempt number (from 1) right before each attempt is sent, after
            the throttle wait.
        attempt_guard (Callable[[], contextlib.AbstractContextManager[object]] | None):
            Called before each attempt for a context manager that is entered
            right around the attempt's send (after the throttle wait and
            ``before_attempt``) and exited before any retry wait, an error
            included. A lock that caps the requests in flight across
            threads, say, is then not held through back-offs.
        **kwargs (Any): Passed to the session (``params``, ``json``, ``data``,
            ``timeout``, ``headers``, ...).

    Returns:
        requests.Response: The final answer, whatever its status.

    Raises:
        requests.RequestException: The last transport error, once retries are
            used up, or at once when it is not worth retrying (a failed
            certificate check, a malformed URL). Its message may contain the
            full URL: redact before showing it.
    """
    verb = method.upper()
    send: Callable[[], requests.Response] = (
        functools.partial(session.get, url, **kwargs)
        if verb == "GET"
        else functools.partial(session.request, verb, url, **kwargs)
    )
    policy = policy or RetryPolicy()
    guard = attempt_guard or contextlib.nullcontext
    name = url if label is None else label
    attempts = policy.max_retries + 1
    attempt = 1
    while True:
        if throttle is not None:
            throttle.wait()
        if before_attempt is not None:
            before_attempt(attempt)
        started = time.monotonic()
        try:
            with guard():
                resp = send()
        except requests.RequestException as exc:
            if attempt >= attempts or not _retryable(exc, policy, RETRY_ERRORS):
                raise
            status: int | None = None
            error: BaseException | None = exc
            reason = type(exc).__name__
            wait = policy.wait(attempt)
        else:
            _received(resp, attempt, name, started, logger, on_answer)
            pause = _verdict(
                resp, policy, attempt, name, logger, retry_answer, on_give_up
            )
            if pause is None:
                return resp
            status, error = resp.status_code, None
            reason, wait = f"HTTP {resp.status_code}", pause
            if kwargs.get("stream"):
                # A streamed answer holds its connection until read or closed.
                resp.close()
        attempt += 1
        event = RetryEvent(verb, name, wait, attempt, attempts, reason, status, error)
        _announce_retry(logger, on_retry, event)
        time.sleep(wait)


def get_with_retries(  # ruff: ignore[too-many-arguments] - keyword-only request options
    session: requests.Session,
    url: str,
    *,
    policy: RetryPolicy | None = None,
    throttle: Throttle | None = None,
    logger: logging.Logger | None = None,
    label: str | None = None,
    retry_answer: Callable[[requests.Response, int], float | None] | None = None,
    on_retry: Callable[[RetryEvent], None] | None = None,
    on_answer: Callable[[requests.Response, int], None] | None = None,
    on_give_up: Callable[[GiveUpEvent], None] | None = None,
    before_attempt: Callable[[int], None] | None = None,
    attempt_guard: Callable[[], contextlib.AbstractContextManager[object]]
    | None = None,
    **kwargs: Any,
) -> requests.Response:
    """
    GET ``url`` with ``session``, retrying transient failures.

    The GET shorthand of :func:`request_with_retries`.

    Args:
        session (requests.Session): The session to use.
        url (str): The URL.
        policy (RetryPolicy | None): Retry rules; the default
            :class:`RetryPolicy` when ``None``.
        throttle (Throttle | None): Waited on before every attempt.
        logger (logging.Logger | None): Receives retry warnings and a DEBUG
            line per answer.
        label (str | None): Secret-free name of the request for log lines;
            the URL when ``None`` (only safe when the URL holds no key).
        retry_answer (Callable[[requests.Response, int], float | None] | None):
            Decides from an answer whether to retry it, as for
            :func:`request_with_retries`.
        on_retry (Callable[[RetryEvent], None] | None): Called before each
            retry wait instead of logging the WARNING line.
        on_answer (Callable[[requests.Response, int], None] | None): Called
            with every answer and its attempt, as for
            :func:`request_with_retries`.
        on_give_up (Callable[[GiveUpEvent], None] | None): Called instead
            of the "not retrying" warning, as for :func:`request_with_retries`.
        before_attempt (Callable[[int], None] | None): Called with the
            attempt number right before each attempt, after the throttle
            wait.
        attempt_guard (Callable[[], contextlib.AbstractContextManager[object]] | None):
            A context manager held around each attempt's send only, as for
            :func:`request_with_retries`.
        **kwargs (Any): Passed to ``session.get`` (``params``, ``timeout``,
            ``headers``, ...).

    Returns:
        requests.Response: The final answer, whatever its status.

    The last transport error (a ``requests.RequestException``) is raised once
    retries are used up, or at once when it is not worth retrying. Its message
    may contain the full URL: redact before showing it.
    """
    return request_with_retries(
        session,
        "GET",
        url,
        policy=policy,
        throttle=throttle,
        logger=logger,
        label=label,
        retry_answer=retry_answer,
        on_retry=on_retry,
        on_answer=on_answer,
        on_give_up=on_give_up,
        before_attempt=before_attempt,
        attempt_guard=attempt_guard,
        **kwargs,
    )


async def arequest_with_retries(  # ruff: ignore[too-many-arguments] - keyword-only request options
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    policy: RetryPolicy | None = None,
    throttle: AsyncThrottle | None = None,
    logger: logging.Logger | None = None,
    label: str | None = None,
    retry_answer: Callable[[httpx.Response, int], float | None] | None = None,
    on_retry: Callable[[RetryEvent], None] | None = None,
    on_answer: Callable[[httpx.Response, int], None] | None = None,
    on_give_up: Callable[[GiveUpEvent], None] | None = None,
    before_attempt: Callable[[int], None] | None = None,
    attempt_guard: Callable[[], contextlib.AbstractAsyncContextManager[object]]
    | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """
    The async twin of :func:`request_with_retries`, for ``httpx``.

    A ``GET`` goes through ``client.get`` and any other method through
    ``client.request``.

    Args:
        client (httpx.AsyncClient): The client to use.
        method (str): The HTTP method (any case).
        url (str): The URL.
        policy (RetryPolicy | None): Retry rules; the default
            :class:`RetryPolicy` when ``None``.
        throttle (AsyncThrottle | None): Awaited before every attempt.
        logger (logging.Logger | None): Receives retry warnings and a DEBUG
            line per answer.
        label (str | None): Secret-free name of the request for log lines;
            the URL when ``None``.
        retry_answer (Callable[[httpx.Response, int], float | None] | None):
            Decides from an answer whether to retry it, as for
            :func:`request_with_retries`.
        on_retry (Callable[[RetryEvent], None] | None): Called before each
            retry wait instead of logging the WARNING line.
        on_answer (Callable[[httpx.Response, int], None] | None): Called
            with every answer and its attempt, as for
            :func:`request_with_retries`.
        on_give_up (Callable[[GiveUpEvent], None] | None): Called instead
            of the "not retrying" warning, as for :func:`request_with_retries`.
        before_attempt (Callable[[int], None] | None): Called with the
            attempt number right before each attempt, after the throttle
            wait.
        attempt_guard (Callable[[], contextlib.AbstractAsyncContextManager[object]] | None):
            An async context manager held around each attempt's send only,
            as for :func:`request_with_retries`.
        **kwargs (Any): Passed to the client.

    Returns:
        httpx.Response: The final answer, whatever its status.

    Raises:
        httpx.HTTPError: The last transport error, once retries are used up,
            or at once when it is not worth retrying.
    """
    verb = method.upper()
    policy = policy or RetryPolicy()
    guard = attempt_guard or contextlib.nullcontext
    name = url if label is None else label
    attempts = policy.max_retries + 1
    attempt = 1
    while True:
        if throttle is not None:
            await throttle.await_turn()
        if before_attempt is not None:
            before_attempt(attempt)
        started = time.monotonic()
        try:
            async with guard():
                if verb == "GET":
                    resp = await client.get(url, **kwargs)
                else:
                    resp = await client.request(verb, url, **kwargs)
        except httpx.HTTPError as exc:
            if attempt >= attempts or not _retryable(exc, policy, ASYNC_RETRY_ERRORS):
                raise
            status: int | None = None
            error: BaseException | None = exc
            reason = type(exc).__name__
            wait = policy.wait(attempt)
        else:
            _received(resp, attempt, name, started, logger, on_answer)
            pause = _verdict(
                resp, policy, attempt, name, logger, retry_answer, on_give_up
            )
            if pause is None:
                return resp
            status, error = resp.status_code, None
            reason, wait = f"HTTP {resp.status_code}", pause
        attempt += 1
        event = RetryEvent(verb, name, wait, attempt, attempts, reason, status, error)
        _announce_retry(logger, on_retry, event)
        await asyncio.sleep(wait)


async def aget_with_retries(  # ruff: ignore[too-many-arguments] - keyword-only request options
    client: httpx.AsyncClient,
    url: str,
    *,
    policy: RetryPolicy | None = None,
    throttle: AsyncThrottle | None = None,
    logger: logging.Logger | None = None,
    label: str | None = None,
    retry_answer: Callable[[httpx.Response, int], float | None] | None = None,
    on_retry: Callable[[RetryEvent], None] | None = None,
    on_answer: Callable[[httpx.Response, int], None] | None = None,
    on_give_up: Callable[[GiveUpEvent], None] | None = None,
    before_attempt: Callable[[int], None] | None = None,
    attempt_guard: Callable[[], contextlib.AbstractAsyncContextManager[object]]
    | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """
    The async twin of :func:`get_with_retries`, for ``httpx``.

    Args:
        client (httpx.AsyncClient): The client to use.
        url (str): The URL.
        policy (RetryPolicy | None): Retry rules; the default
            :class:`RetryPolicy` when ``None``.
        throttle (AsyncThrottle | None): Awaited before every attempt.
        logger (logging.Logger | None): Receives retry warnings and a DEBUG
            line per answer.
        label (str | None): Secret-free name of the request for log lines;
            the URL when ``None``.
        retry_answer (Callable[[httpx.Response, int], float | None] | None):
            Decides from an answer whether to retry it, as for
            :func:`request_with_retries`.
        on_retry (Callable[[RetryEvent], None] | None): Called before each
            retry wait instead of logging the WARNING line.
        on_answer (Callable[[httpx.Response, int], None] | None): Called
            with every answer and its attempt, as for
            :func:`request_with_retries`.
        on_give_up (Callable[[GiveUpEvent], None] | None): Called instead
            of the "not retrying" warning, as for :func:`request_with_retries`.
        before_attempt (Callable[[int], None] | None): Called with the
            attempt number right before each attempt, after the throttle
            wait.
        attempt_guard (Callable[[], contextlib.AbstractAsyncContextManager[object]] | None):
            An async context manager held around each attempt's send only,
            as for :func:`request_with_retries`.
        **kwargs (Any): Passed to ``client.get``.

    Returns:
        httpx.Response: The final answer, whatever its status.

    The last transport error (an ``httpx.HTTPError``) is raised once retries
    are used up, or at once when it is not worth retrying.
    """
    return await arequest_with_retries(
        client,
        "GET",
        url,
        policy=policy,
        throttle=throttle,
        logger=logger,
        label=label,
        retry_answer=retry_answer,
        on_retry=on_retry,
        on_answer=on_answer,
        on_give_up=on_give_up,
        before_attempt=before_attempt,
        attempt_guard=attempt_guard,
        **kwargs,
    )


class ThrottledRetry(Retry):
    """
    A urllib3 ``Retry`` whose every retry also waits on a :class:`Throttle`.

    urllib3 retries inside the ``HTTPAdapter``, below the client, so a client
    that throttles its own requests only sees the first attempt; this class
    waits on ``throttle`` after urllib3's own sleep, so retries count against
    the same per-host limit. The first attempt stays the caller's to throttle
    (:class:`wrapkit.client.BaseClient` does).

    Built by :meth:`from_policy`, it follows a :class:`RetryPolicy` as
    :func:`request_with_retries` does: the same statuses, backoff waits
    (``policy.wait``, so the first retry waits ``backoff`` rather than
    urllib3's zero, and grows by ``growth``), ``Retry-After`` handling
    (``max_retry_after``, ``default_retry_after``, ``retry_after_floor``,
    values with a unit word), the last answer
    returned rather than raised when retries run out, and no retry of a
    failed certificate check.

    Built without a policy (by :meth:`from_args`, or directly with
    ``Retry``'s own arguments), it follows urllib3's rules: no wait before
    the first retry, then ``backoff_factor * 2 ** (n - 1)`` after ``n``
    failures in a row, capped at ``backoff_max``; a ``Retry-After`` (whole
    seconds or an HTTP date, up to ``retry_after_max``) waited out instead
    of the backoff on any retried answer, and a 413, 429 or 503 that
    carries one retried even outside ``status_forcelist`` (another value,
    such as ``"30 seconds"``, fails the request with ``requests``'
    ``InvalidHeader``); and, with
    ``raise_on_status`` (urllib3's default), ``requests``'
    ``RetryError`` once retries run out. It differs from a plain ``Retry`` in
    two ways only: every retry waits on the throttle, and a failed
    certificate check is raised at once rather than retried.

    Statuses in ``refused`` are never retried, whatever the policy, urllib3's
    rules or a ``Retry-After`` say: for an API whose rate-limit window
    cannot have reset by the time a retry would go out.

    urllib3 copies the object after every attempt through :meth:`new`, which
    carries ``throttle``, ``policy`` and ``refused`` over. A subclass may
    override ``is_retry`` and the like; one with state of its own extends
    :meth:`new` to carry it too.

    Attributes:
        throttle (Throttle | None): Waited on before every retry.
        policy (RetryPolicy | None): The rules it follows, if built from one.
        refused (frozenset[int]): Statuses that are never retried.
    """

    def __init__(
        self,
        *args: Any,
        throttle: Throttle | None = None,
        policy: RetryPolicy | None = None,
        refused: Collection[int] = frozenset(),
        **kwargs: Any,
    ) -> None:
        """
        Store the throttle, the policy and the refused statuses.

        Everything else goes to ``Retry``.

        Args:
            *args (Any): Positional ``Retry`` arguments.
            throttle (Throttle | None): Waited on before every retry.
            policy (RetryPolicy | None): Rules for the waits, the
                ``Retry-After`` handling and the statuses retried.
            refused (Collection[int]): Statuses that are never retried, even
                with a ``Retry-After``.
            **kwargs (Any): Keyword ``Retry`` arguments.
        """
        super().__init__(*args, **kwargs)
        self.throttle = throttle
        self.policy = policy
        self.refused: frozenset[int] = frozenset(refused)

    @classmethod
    def from_policy(
        cls,
        policy: RetryPolicy | None = None,
        throttle: Throttle | None = None,
        *,
        allowed_methods: Collection[str] = Retry.DEFAULT_ALLOWED_METHODS,
        raise_on_status: bool = False,
        refused: Collection[int] = frozenset(),
    ) -> Self:
        """
        Build a retry that follows ``policy`` and waits on ``throttle``.

        Args:
            policy (RetryPolicy | None): The rules; the default
                :class:`RetryPolicy` when ``None``.
            throttle (Throttle | None): Waited on before every retry.
            allowed_methods (Collection[str]): Methods that are retried;
                urllib3's idempotent methods by default. Add ``"POST"`` only
                for an API whose POSTs just read data.
            raise_on_status (bool): Once retries run out on a retried
                status, make ``requests`` raise ``RetryError`` rather than
                return the last answer (the default).
            refused (Collection[int]): Statuses that are never retried.

        Returns:
            Self: The retry, ready for ``HTTPAdapter(max_retries=...)``.
        """
        policy = policy or RetryPolicy()
        return cls(
            total=policy.max_retries,
            status_forcelist=policy.statuses,
            allowed_methods=allowed_methods,
            backoff_factor=policy.backoff,
            raise_on_status=raise_on_status,
            respect_retry_after_header=True,
            throttle=throttle,
            policy=policy,
            refused=refused,
        )

    @classmethod
    def from_args(
        cls,
        throttle: Throttle | None,
        /,
        *,
        refused: Collection[int] = frozenset(),
        **retry_kwargs: Any,
    ) -> Self:
        """
        Build a retry that follows urllib3's own rules and waits on ``throttle``.

        No :class:`RetryPolicy` is involved: the waits, the ``Retry-After``
        handling and what happens when retries run out are urllib3's, set by
        ``retry_kwargs`` (see the class docstring). For example::

            ThrottledRetry.from_args(
                throttle,
                total=3,
                backoff_factor=1.0,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods={"GET"},
            )

        waits 0, 2 and 4 seconds (or each ``Retry-After``) before the three
        retries, each time also on ``throttle``, and makes ``requests`` raise
        ``RetryError`` after a fourth failure.

        Args:
            throttle (Throttle | None): Waited on before every retry.
            refused (Collection[int]): Statuses that are never retried.
            **retry_kwargs (Any): Keyword arguments of urllib3's ``Retry``.

        Returns:
            Self: The retry, ready for ``HTTPAdapter(max_retries=...)``.
        """
        return cls(throttle=throttle, policy=None, refused=refused, **retry_kwargs)

    def new(self, **kw: Any) -> Self:
        """
        Copy the retry state, as urllib3 does after each attempt.

        ``Retry.new`` rebuilds the object from ``Retry``'s own arguments only,
        which would drop the throttle, the policy and the refused statuses.

        Args:
            **kw (Any): Fields to change, passed to ``Retry.new``.

        Returns:
            Self: The copy, with the same throttle, policy and refused
            statuses.
        """
        retry = super().new(**kw)
        retry.throttle, retry.policy = self.throttle, self.policy
        retry.refused = self.refused
        return retry

    def is_retry(
        self,
        method: str,
        status_code: int,
        has_retry_after: bool = False,
    ) -> bool:
        """
        Tell whether an answer is retried.

        A status in ``refused`` never is. With a policy, only its
        ``statuses`` are (urllib3 alone would also retry a 413 that carries
        ``Retry-After``).

        Args:
            method (str): The HTTP method.
            status_code (int): The answer's status.
            has_retry_after (bool): Whether it carries ``Retry-After``.

        Returns:
            bool: Whether urllib3 retries it.
        """
        if status_code in self.refused:
            return False
        if self.policy is not None and status_code not in self.policy.statuses:
            return False
        return super().is_retry(method, status_code, has_retry_after)

    def increment(
        self,
        method: str | None = None,
        url: str | None = None,
        response: BaseHTTPResponse | None = None,
        error: Exception | None = None,
        _pool: ConnectionPool | None = None,
        _stacktrace: TracebackType | None = None,
    ) -> Self:
        """
        Count a failed attempt, or end the retries early.

        A failed certificate check (``error``) is raised again at once, as
        urllib3 does when retries are off, unless the policy sets
        ``retry_certificate_errors``. With a policy, an answer whose
        ``Retry-After`` is longer than ``max_retry_after`` ends the retries:
        the answer is returned (or ``requests`` raises ``RetryError`` when
        ``raise_on_status`` is set).

        Args:
            method (str | None): The HTTP method.
            url (str | None): The request path.
            response (BaseHTTPResponse | None): The failed answer, if any.
            error (Exception | None): The transport error, if any.
            _pool (ConnectionPool | None): The connection pool.
            _stacktrace (TracebackType | None): The error's traceback.

        Returns:
            Self: The retry state for the next attempt.

        Raises:
            MaxRetryError: When retries are used up, or the server asks for a
                longer wait than the policy allows.
        """
        if (
            error is not None
            and _cannot_heal(error)
            and not (self.policy is not None and self.policy.retry_certificate_errors)
        ):
            raise error
        if self.policy is not None and response is not None:
            header = response.headers.get("Retry-After")
            if self.policy.gives_up(response.status, header):
                reason = ResponseError(f"Retry-After {header}s is too long")
                raise MaxRetryError(cast("ConnectionPool", _pool), url, reason)
        return super().increment(method, url, response, error, _pool, _stacktrace)

    def get_backoff_time(self) -> float:
        """
        Return the wait before the next retry, without a ``Retry-After``.

        With a policy, the wait after the n-th consecutive failure is
        ``policy.wait(n)``, as in :func:`request_with_retries`.

        Returns:
            float: Seconds to wait.
        """
        if self.policy is None:
            return super().get_backoff_time()
        failures = len(
            list(
                takewhile(lambda h: h.redirect_location is None, reversed(self.history))
            )
        )
        return self.policy.wait(failures) if failures else 0.0

    def get_retry_after(self, response: BaseHTTPResponse) -> float | None:
        """
        Return the server's ``Retry-After`` wait, as the policy reads it.

        With ``retry_after_floor`` the backoff wait is the lower bound.

        Args:
            response (BaseHTTPResponse): The failed answer.

        Returns:
            float | None: Seconds to wait, or ``None`` to use the backoff.
        """
        if self.policy is None:
            return super().get_retry_after(response)
        seconds = self.policy.retry_after(
            response.status, response.headers.get("Retry-After")
        )
        if seconds is None:
            return None
        seconds = min(seconds, self.policy.max_retry_after)
        if self.policy.retry_after_floor:
            return max(seconds, self.get_backoff_time())
        return seconds

    def sleep(self, response: BaseHTTPResponse | None = None) -> None:
        """
        Sleep the backoff (or ``Retry-After``), then wait on the throttle.

        Args:
            response (BaseHTTPResponse | None): The failed answer, if any.
        """
        super().sleep(response)
        if self.throttle is not None:
            self.throttle.wait()


class RedirectGate:
    """
    A ``requests`` response hook that waits on a throttle before a redirect.

    ``requests`` follows redirects itself, outside urllib3's retries and
    outside a client's own throttle, so each redirect is one more request
    the provider counts. Added to ``session.hooks["response"]``, the gate
    waits on ``throttle`` whenever an answer is a redirect that ``requests``
    is about to follow (``response.is_redirect``); other answers pass at
    once. :func:`gate_session` and :func:`adapter_session` add it.

    Attributes:
        throttle (Throttle): Waited on before each redirect.
    """

    def __init__(self, throttle: Throttle) -> None:
        """
        Keep the throttle.

        Args:
            throttle (Throttle): Waited on before each redirect.
        """
        self.throttle = throttle

    def __call__(self, response: requests.Response, *_: Any, **__: Any) -> None:
        """
        Wait on the throttle if the answer is a redirect.

        Args:
            response (requests.Response): An answer; only redirects wait.
            *_ (Any): Other hook arguments, ignored.
            **__ (Any): Other hook arguments, ignored.
        """
        if response.is_redirect:
            self.throttle.wait()


def _gate_redirects(session: requests.Session, throttle: Throttle | None) -> None:
    """
    Replace any :class:`RedirectGate` among a session's response hooks.

    Args:
        session (requests.Session): The session, changed in place; one
            without ``hooks`` is left as it is.
        throttle (Throttle | None): The new gate's throttle; ``None`` only
            removes the old gates.
    """
    hooks = getattr(session, "hooks", None)
    if hooks is None:
        return
    current = hooks.get("response", [])
    if callable(current):  # requests also accepts a single hook
        current = [current]
    kept = [hook for hook in current if not isinstance(hook, RedirectGate)]
    if throttle is not None:
        kept.append(RedirectGate(throttle))
    if kept or "response" in hooks:
        hooks["response"] = kept


def gate_session(
    session: requests.Session,
    throttle: Throttle,
    *,
    refused: Collection[int] = frozenset(),
    retry_class: type[ThrottledRetry] = ThrottledRetry,
    throttle_redirects: bool = True,
) -> None:
    """
    Make every retry and redirect of a session someone else built wait on a throttle.

    For a session a client did not create: its retry settings are the
    caller's and stay, but its retries should still count against the
    provider's limit. Each mounted ``HTTPAdapter``'s urllib3 ``Retry`` is
    replaced by a ``retry_class`` with the same settings and counts (its
    ``__dict__`` is copied), no policy (urllib3's own rules, as the session
    had them), ``throttle`` and ``refused``. Any :class:`RedirectGate` an
    earlier call added is removed, and with ``throttle_redirects`` a new one
    waits on ``throttle`` before each redirect, so gating twice leaves one
    gate. The first attempt of each request stays the caller's to throttle.
    A session with no adapters or hooks (a test double, say) is left as it
    is; so is an adapter that is not an ``HTTPAdapter`` with a ``Retry``.

    Args:
        session (requests.Session): The session, changed in place.
        throttle (Throttle): Waited on before every retry and redirect.
        refused (Collection[int]): Statuses that are never retried.
        retry_class (type[ThrottledRetry]): The retry class to install, such
            as a subclass that overrides ``is_retry``.
        throttle_redirects (bool): Wait on ``throttle`` before each
            redirect too.
    """
    for adapter in getattr(session, "adapters", {}).values():
        old = getattr(adapter, "max_retries", None)
        if isinstance(adapter, HTTPAdapter) and isinstance(old, Retry):
            gated = retry_class.__new__(retry_class)
            gated.__dict__.update(old.__dict__)  # the same settings and counts
            gated.policy = None
            gated.throttle = throttle
            gated.refused = frozenset(refused)
            adapter.max_retries = gated
    _gate_redirects(session, throttle if throttle_redirects else None)


def adapter_session(  # ruff: ignore[too-many-arguments] - keyword-only session options
    throttle: Throttle | None,
    policy: RetryPolicy | None = None,
    *,
    session: requests.Session | None = None,
    user_agent: str | None = None,
    allowed_methods: Collection[str] = Retry.DEFAULT_ALLOWED_METHODS,
    retry_class: type[ThrottledRetry] = ThrottledRetry,
    retry_args: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    refused: Collection[int] = frozenset(),
    raise_on_status: bool = False,
    throttle_redirects: bool = False,
) -> requests.Session:
    """
    Build a ``requests`` session that retries inside urllib3, throttled.

    An ``HTTPAdapter`` with a :class:`ThrottledRetry` is mounted on
    ``http://`` and ``https://``: built from ``policy`` by default, or, when
    ``retry_args`` is given, from those urllib3 ``Retry`` arguments with
    urllib3's own rules (:meth:`ThrottledRetry.from_args`). Every retry
    waits on ``throttle``; the first attempt of each request is the
    caller's to throttle. Send requests through it once (for
    :class:`wrapkit.client.BaseClient`, ``retries="session"`` or
    ``"adapter"``), not through :func:`request_with_retries`, or each
    failure is retried twice over. For example, a wrapper's public session
    builder::

        def build_session(throttle: Throttle | None = None) -> requests.Session:
            return adapter_session(
                throttle,
                retry_args={
                    "total": 3,
                    "backoff_factor": 1.0,
                    "status_forcelist": (429, 500, 502, 503, 504),
                    "allowed_methods": {"GET"},
                },
                headers={"Accept": "application/json"},
                user_agent="example-client/1.0",
            )

    Args:
        throttle (Throttle | None): Waited on before every retry (and
            redirect, with ``throttle_redirects``).
        policy (RetryPolicy | None): Retry rules; the default
            :class:`RetryPolicy` when ``None``. Ignored with ``retry_args``.
        session (requests.Session | None): A session to mount the adapter on;
            a new one when ``None``.
        user_agent (str | None): Set as the session's ``User-Agent`` when
            given (after ``headers``, so it wins over one there).
        allowed_methods (Collection[str]): Methods that are retried;
            urllib3's idempotent methods by default. Ignored with
            ``retry_args``.
        retry_class (type[ThrottledRetry]): A subclass to use instead, such
            as one that overrides ``is_retry``.
        retry_args (Mapping[str, Any] | None): urllib3 ``Retry`` keyword
            arguments; when given, the retry follows urllib3's rules and
            ``policy``, ``allowed_methods`` and ``raise_on_status`` are not
            used.
        headers (Mapping[str, str] | None): Headers set on the session.
        refused (Collection[int]): Statuses that are never retried.
        raise_on_status (bool): With ``policy``, raise ``RetryError`` rather
            than return the last answer when retries run out.
        throttle_redirects (bool): Add a :class:`RedirectGate` that waits on
            ``throttle`` before each redirect (when there is a throttle).

    Returns:
        requests.Session: The session.
    """
    if session is None:
        session = requests.Session()
    if headers is not None:
        session.headers.update(headers)
    if user_agent is not None:
        session.headers["User-Agent"] = user_agent
    retry = (
        retry_class.from_policy(
            policy,
            throttle,
            allowed_methods=allowed_methods,
            raise_on_status=raise_on_status,
            refused=refused,
        )
        if retry_args is None
        else retry_class.from_args(throttle, refused=refused, **retry_args)
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    if throttle_redirects and throttle is not None:
        _gate_redirects(session, throttle)
    return session


def user_agent(product: str, version: str, url: str) -> str:
    """
    Build the browser-like User-Agent the wrappers send.

    Some APIs reject requests without a browser-like User-Agent and answer with
    an error page instead of data.

    Args:
        product (str): Product token, such as ``"eia-api-wrapper"``.
        version (str): Its version.
        url (str): A URL identifying the data source or the project.

    Returns:
        str: ``Mozilla/5.0 (compatible; <product>/<version>; +<url>)``.
    """
    return f"Mozilla/5.0 (compatible; {product}/{version}; +{url})"
