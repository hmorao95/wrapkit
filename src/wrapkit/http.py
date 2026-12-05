"""
HTTP helpers: retries with backoff, a request-rate throttle, a User-Agent.

:func:`get_with_retries` (``requests``) and :func:`aget_with_retries`
(``httpx``) retry rate limits (429), server hiccups (500, 502, 503, 504) and
transport failures (refused or dropped connections, timeouts, truncated
bodies). The wait doubles each time, with jitter, capped at ``max_wait``. A
numeric ``Retry-After`` header on a 429 or 503 wins and is honoured in full up
to ``max_retry_after``; a longer one is not retried early: the answer is
returned at once, so the client never comes back before the server allows.
Every other
answer is returned at once, whatever its status: the caller decides what an
error looks like for its API.

Retry lines are logged at WARNING with only a caller-chosen label and a short
reason (``HTTP 503`` or the exception class name), never the URL, so a key in
the query string cannot leak through them.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import ssl
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import requests

if TYPE_CHECKING:
    import logging

__all__ = [
    "ASYNC_RETRY_ERRORS",
    "RETRY_ERRORS",
    "AsyncThrottle",
    "QuotaExhausted",
    "RateLimit",
    "RateLimitError",
    "RetryPolicy",
    "Throttle",
    "aget_with_retries",
    "get_with_retries",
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


def _jitter() -> float:
    """
    Return a random factor that spreads retry waits by plus or minus 20%.

    Clients that failed together would otherwise retry together. Tests patch
    this (or pass ``jitter=False``) to get exact waits.

    Returns:
        float: A factor between 0.8 and 1.2.
    """
    return random.uniform(0.8, 1.2)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - jitter, not cryptography


@dataclass(frozen=True)
class RetryPolicy:
    """
    When to retry a request and how long to wait.

    Attributes:
        max_retries (int): Retries after the first attempt (``0`` disables
            retrying).
        statuses (frozenset[int]): HTTP statuses that are retried.
        retry_after_statuses (frozenset[int]): Statuses whose numeric
            ``Retry-After`` header sets the wait.
        backoff (float): First wait in seconds, doubled for each further retry.
        max_wait (float): Cap on any single backoff wait.
        max_retry_after (float): Longest server ``Retry-After`` that is waited
            out (it is not cut to ``max_wait``). A longer one ends the retries:
            :func:`get_with_retries` returns that answer at once.
        jitter (bool): Spread waits by plus or minus 20%.
    """

    max_retries: int = 4
    statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504})
    retry_after_statuses: frozenset[int] = frozenset({429, 503})
    backoff: float = 1.0
    max_wait: float = 30.0
    max_retry_after: float = 120.0
    jitter: bool = True

    def retry_after(self, status: int | None, header: str | None) -> float | None:
        """
        Return the server's numeric ``Retry-After`` in seconds, if it applies.

        Only statuses in ``retry_after_statuses`` count. HTTP-date values,
        negative numbers and NaN are ignored.

        Args:
            status (int | None): The HTTP status, or ``None`` for a transport
                error.
            header (str | None): The ``Retry-After`` header, if any.

        Returns:
            float | None: Seconds the server asks for, or ``None``.
        """
        if status not in self.retry_after_statuses or not header:
            return None
        try:
            seconds = float(header.strip())
        except ValueError:
            return None
        return seconds if seconds >= 0 else None  # also None for NaN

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

        A numeric ``Retry-After`` on a 429 or 503 is returned as is, up to
        ``max_retry_after``; the backoff is capped at ``max_wait``. HTTP-date
        ``Retry-After`` values are not parsed and fall back to the backoff.

        Args:
            attempt (int): The attempt that just failed, starting at 1.
            status (int | None): Its HTTP status, or ``None`` for a transport
                error.
            retry_after (str | None): Its ``Retry-After`` header, if any.

        Returns:
            float: Seconds to wait.
        """
        seconds = self.retry_after(status, retry_after)
        if seconds is not None:
            return min(seconds, self.max_retry_after)
        factor = _jitter() if self.jitter else 1.0
        return min(self.backoff * 2.0 ** (attempt - 1) * factor, self.max_wait)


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
    """

    def __init__(
        self,
        requests_per_second: float | None = None,
        logger: logging.Logger | None = None,
        *,
        limit: RateLimit | None = None,
        key: str | None = None,
        ledger_dir: Path | None = None,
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

    def wait(self) -> None:
        """
        Sleep just enough to respect the rate, then record the request.

        When a daily quota is used up, :class:`QuotaExhausted` propagates from
        the ledger and nothing is recorded or sent.
        """
        if not self.interval and self._ledger is None:
            return
        with self._state.lock:
            if self._ledger is not None:
                self._ledger.check()
            wait = self._shortfall()
            if wait > 0:
                self._log(wait)
                time.sleep(wait)
            self._admit()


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
        """
        super().__init__(
            requests_per_second, logger, limit=limit, key=key, ledger_dir=ledger_dir
        )

    async def await_turn(self) -> None:
        """
        Sleep just enough to respect the rate; concurrent callers queue up.

        When a daily quota is used up, :class:`QuotaExhausted` propagates from
        the ledger and nothing is recorded or sent.
        """
        if not self.interval and self._ledger is None:
            return
        # The key's lock for this loop: every AsyncThrottle of the key queues
        # on it. A lock that once had a waiter belongs to that loop for good.
        async with self._state.async_lock(asyncio.get_running_loop()):
            if self._ledger is not None:
                self._ledger.check()
            wait = self._shortfall()
            if wait > 0:
                self._log(wait)
                await asyncio.sleep(wait)
            self._admit()


def _log_retry(
    logger: logging.Logger | None,
    label: str,
    wait: float,
    attempt: int,
    attempts: int,
    reason: str,
) -> None:
    """
    Log at WARNING that a request is about to be retried.

    Args:
        logger (logging.Logger | None): Where to log, if anywhere.
        label (str): What is being requested, without any secret.
        wait (float): Seconds until the retry.
        attempt (int): The attempt about to be made, starting at 2.
        attempts (int): Total attempts allowed.
        reason (str): Why the previous attempt failed.
    """
    if logger is not None:
        logger.warning(
            "Retrying GET %s in %.1fs (attempt %d/%d): %s",
            label,
            wait,
            attempt,
            attempts,
            reason,
        )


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


def get_with_retries(
    session: requests.Session,
    url: str,
    *,
    policy: RetryPolicy | None = None,
    throttle: Throttle | None = None,
    logger: logging.Logger | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> requests.Response:
    """
    GET ``url`` with ``session``, retrying transient failures.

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
        **kwargs (Any): Passed to ``session.get`` (``params``, ``timeout``,
            ``headers``, ...).

    Returns:
        requests.Response: The final answer, whatever its status.

    Raises:
        requests.RequestException: The last transport error, once retries are
            used up, or at once when it is not worth retrying. Its message may
            contain the full URL: redact before showing it.
    """
    policy = policy or RetryPolicy()
    name = url if label is None else label
    attempts = policy.max_retries + 1
    attempt = 1
    while True:
        if throttle is not None:
            throttle.wait()
        started = time.monotonic()
        try:
            resp = session.get(url, **kwargs)
        except requests.RequestException as exc:
            if (
                attempt >= attempts
                or not isinstance(exc, RETRY_ERRORS)
                or _cannot_heal(exc)
            ):
                raise
            reason = type(exc).__name__
            wait = policy.wait(attempt)
        else:
            if logger is not None:
                logger.debug(
                    "HTTP %s for %s in %.2fs",
                    resp.status_code,
                    name,
                    time.monotonic() - started,
                )
            if attempt >= attempts or resp.status_code not in policy.statuses:
                return resp
            if policy.gives_up(resp.status_code, resp.headers.get("Retry-After")):
                _log_gave_up(logger, name, resp.headers.get("Retry-After"))
                return resp
            reason = f"HTTP {resp.status_code}"
            wait = policy.wait(
                attempt, resp.status_code, resp.headers.get("Retry-After")
            )
        attempt += 1
        _log_retry(logger, name, wait, attempt, attempts, reason)
        time.sleep(wait)


async def aget_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    policy: RetryPolicy | None = None,
    throttle: AsyncThrottle | None = None,
    logger: logging.Logger | None = None,
    label: str | None = None,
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
        **kwargs (Any): Passed to ``client.get``.

    Returns:
        httpx.Response: The final answer, whatever its status.

    Raises:
        httpx.HTTPError: The last transport error, once retries are used up,
            or at once when it is not worth retrying.
    """
    policy = policy or RetryPolicy()
    name = url if label is None else label
    attempts = policy.max_retries + 1
    attempt = 1
    while True:
        if throttle is not None:
            await throttle.await_turn()
        started = time.monotonic()
        try:
            resp = await client.get(url, **kwargs)
        except httpx.HTTPError as exc:
            if (
                attempt >= attempts
                or not isinstance(exc, ASYNC_RETRY_ERRORS)
                or _cannot_heal(exc)
            ):
                raise
            reason = type(exc).__name__
            wait = policy.wait(attempt)
        else:
            if logger is not None:
                logger.debug(
                    "HTTP %s for %s in %.2fs",
                    resp.status_code,
                    name,
                    time.monotonic() - started,
                )
            if attempt >= attempts or resp.status_code not in policy.statuses:
                return resp
            if policy.gives_up(resp.status_code, resp.headers.get("Retry-After")):
                _log_gave_up(logger, name, resp.headers.get("Retry-After"))
                return resp
            reason = f"HTTP {resp.status_code}"
            wait = policy.wait(
                attempt, resp.status_code, resp.headers.get("Retry-After")
            )
        attempt += 1
        _log_retry(logger, name, wait, attempt, attempts, reason)
        await asyncio.sleep(wait)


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
