"""This module tests :mod:`wrapkit.http` (no network: sessions are fakes)."""

from __future__ import annotations  # For postponed evaluation of annotations

import asyncio  # For running the async loops and gathering concurrent waits
import dataclasses  # For FrozenInstanceError and replace() on frozen types
import itertools  # For pairwise() over the times two throttles send
import logging  # For the logger and the levels the retry lines use
import math  # For an uncapped max_wait and NaN growth or backoff values
import re  # For matching the worded DEBUG answer line
import time  # For the time of the requests written to a ledger file
from typing import Any, cast  # For loosely typed fakes and casts to them

import httpx  # For the async transport errors the loops retry or raise
import pytest  # For fixtures, parametrisation and raises()
import requests  # For the sync session and the transport errors it raises

from wrapkit import http  # For the HTTP helpers under test


class _Resp:
    """This class is a minimal stand-in for a requests or httpx response."""

    def __init__(self, status: int, retry_after: str | None = None) -> None:
        """
        This method builds the response.

        Args:
            status (int): HTTP status.
            retry_after (str | None): ``Retry-After`` header value.
        """
        self.status_code = status
        self.headers = {"Retry-After": retry_after} if retry_after else {}


class _Session:
    """This class replays a script of responses and exceptions."""

    def __init__(self, script: list[Any]) -> None:
        """
        This method keeps the script.

        Args:
            script (list[Any]): Responses to return or exceptions to raise.
        """
        self.script = script
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> Any:
        """
        This method returns or raises the next scripted item.

        Args:
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next response.

        Raises:
            Exception: The next scripted exception.
        """
        self.calls.append((url, kwargs))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _AsyncSession(_Session):
    """This class is the async twin of :class:`_Session`."""

    async def get(self, url: str, **kwargs: Any) -> Any:
        """
        This method returns or raises the next scripted item.

        Args:
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next response.
        """
        return super().get(url, **kwargs)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """
    This function records sleeps (sync and async) instead of sleeping.

    Args:
        monkeypatch (pytest.MonkeyPatch): Patches ``time`` and ``asyncio``.

    Returns:
        list[float]: The recorded waits.
    """
    waits: list[float] = []
    monkeypatch.setattr(time, "sleep", waits.append)

    async def _asleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _asleep)
    return waits


EXACT = http.RetryPolicy(jitter=False)


def test_wait_backoff_doubles_and_caps() -> None:
    """This function checks that waits double from the backoff and stop at the cap."""
    assert [EXACT.wait(a) for a in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 8.0]
    assert EXACT.wait(10) == 30.0


def test_wait_retry_after() -> None:
    """This function checks that a numeric Retry-After on 429/503 wins in full up to its own cap."""
    assert EXACT.wait(1, 429, "5") == 5.0
    assert EXACT.wait(1, 503, "60") == 60.0  # not cut to max_wait (30)
    assert EXACT.wait(1, 503, "120") == 120.0
    assert EXACT.wait(1, 503, "600") == 120.0
    assert EXACT.wait(1, 429, "-3") == 1.0
    assert EXACT.wait(2, 429, "Wed, 21 Oct 2015 07:28:00 GMT") == 2.0
    assert EXACT.wait(1, 429, "nan") == 1.0
    assert EXACT.wait(1, 500, "5") == 1.0


def test_wait_jitter_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that jitter multiplies the backoff."""
    monkeypatch.setattr(http, "_jitter", lambda: 1.2)
    assert http.RetryPolicy().wait(2) == pytest.approx(2.4)
    assert 0.8 <= http._jitter() <= 1.2


def test_get_retries_status_then_succeeds(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a 503 is retried, logged with the label only, then the 200 returned."""
    session: Any = _Session([_Resp(503, "2"), _Resp(200)])
    lg = logging.getLogger("wrapkit_http_test")
    with caplog.at_level(logging.DEBUG, logger="wrapkit_http_test"):
        resp = http.get_with_retries(
            session,
            "https://h/x?api_key=SECRET",
            policy=EXACT,
            logger=lg,
            label="x",
            params=[("a", "1")],
            timeout=5,
        )
    assert resp.status_code == 200
    assert sleeps == [2.0]
    assert session.calls[0][1] == {"params": [("a", "1")], "timeout": 5}
    assert "Retrying GET x in 2.0s (attempt 2/5): HTTP 503" in caplog.text
    assert "SECRET" not in caplog.text


def test_get_returns_last_bad_status(sleeps: list[float]) -> None:
    """This function checks that, when retries run out, the last response is returned as is."""
    policy = http.RetryPolicy(max_retries=1, jitter=False)
    session: Any = _Session([_Resp(500), _Resp(502)])
    resp = http.get_with_retries(session, "u", policy=policy)
    assert resp.status_code == 502
    assert sleeps == [1.0]


def test_get_non_retry_status_returns_at_once(sleeps: list[float]) -> None:
    """This function checks that a 404 is not retried."""
    session: Any = _Session([_Resp(404)])
    assert http.get_with_retries(session, "u").status_code == 404
    assert sleeps == []


def test_get_retries_transport_error(sleeps: list[float]) -> None:
    """This function checks that a connection error is retried and that the default policy jitters the wait."""
    session: Any = _Session([requests.ConnectionError("down"), _Resp(200)])
    assert http.get_with_retries(session, "u").status_code == 200
    assert len(sleeps) == 1
    assert 0.8 <= sleeps[0] <= 1.2


def test_get_raises_unretryable_error(sleeps: list[float]) -> None:
    """This function checks that an invalid URL fails at once."""
    session: Any = _Session([requests.exceptions.InvalidURL("bad")])
    with pytest.raises(requests.exceptions.InvalidURL):
        http.get_with_retries(session, "u")
    assert sleeps == []


def test_get_raises_after_retries(sleeps: list[float]) -> None:
    """This function checks that a persistent timeout is raised once retries are used up."""
    policy = http.RetryPolicy(max_retries=2, jitter=False)
    session: Any = _Session([requests.Timeout("t")] * 3)
    with pytest.raises(requests.Timeout):
        http.get_with_retries(session, "u", policy=policy)
    assert sleeps == [1.0, 2.0]


def test_get_waits_on_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the throttle runs before every attempt."""
    calls: list[str] = []
    throttle = http.Throttle(None)
    monkeypatch.setattr(throttle, "wait", lambda: calls.append("wait"))
    session: Any = _Session([_Resp(200)])
    http.get_with_retries(session, "u", throttle=throttle)
    assert calls == ["wait"]


def test_throttle_spaces_requests(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that the first request never waits and that a close second sleeps the shortfall."""
    clock = {"t": 1000.0}
    sleeps: list[float] = []
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])

    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds

    monkeypatch.setattr(time, "sleep", _sleep)
    lg = logging.getLogger("wrapkit_throttle_test")
    throttle = http.Throttle(10.0, lg)
    with caplog.at_level(logging.DEBUG, logger="wrapkit_throttle_test"):
        throttle.wait()
        throttle.wait()
        clock["t"] += 1.0
        throttle.wait()
    assert sleeps == [pytest.approx(0.1)]
    assert "Throttling: sleeping 0.100s" in caplog.text


def test_throttle_disabled(sleeps: list[float]) -> None:
    """This function checks that no rate means no sleeps."""
    throttle = http.Throttle(None)
    throttle.wait()
    throttle.wait()
    assert sleeps == []


def test_async_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the async throttle sleeps the shortfall without blocking."""
    clock = {"t": 50.0}
    sleeps: list[float] = []
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])
    real_sleep = asyncio.sleep

    async def _asleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _asleep)
    throttle = http.AsyncThrottle(4.0)
    off = http.AsyncThrottle(None)

    async def _run() -> None:
        await throttle.await_turn()
        await throttle.await_turn()
        await off.await_turn()

    asyncio.run(_run())
    assert sleeps == [pytest.approx(0.25)]


def test_aget_retries(sleeps: list[float], caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the async loop retries a 429 and a network error, then returns."""
    session: Any = _AsyncSession([_Resp(429, "3"), httpx.ConnectError("x"), _Resp(200)])
    lg = logging.getLogger("wrapkit_ahttp_test")
    throttle = http.AsyncThrottle(None)
    with caplog.at_level(logging.DEBUG, logger="wrapkit_ahttp_test"):
        resp = asyncio.run(
            http.aget_with_retries(
                session,
                "u",
                policy=EXACT,
                throttle=throttle,
                logger=lg,
                params={"a": 1},
            )
        )
    assert resp.status_code == 200
    assert sleeps == [3.0, 2.0]
    assert "ConnectError" in caplog.text
    assert session.calls[0] == ("u", {"params": {"a": 1}})


def test_aget_raises(sleeps: list[float]) -> None:
    """This function checks that unretryable and persistent async errors are raised."""
    bad: Any = _AsyncSession([httpx.UnsupportedProtocol("no")])
    with pytest.raises(httpx.UnsupportedProtocol):
        asyncio.run(http.aget_with_retries(bad, "u"))
    policy = http.RetryPolicy(max_retries=1, jitter=False)
    down: Any = _AsyncSession([httpx.ReadTimeout("t"), httpx.ReadTimeout("t")])
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(http.aget_with_retries(down, "u", policy=policy))
    assert sleeps == [1.0]


def test_aget_last_status(sleeps: list[float]) -> None:
    """This function checks that, with retries off, the first bad answer comes back."""
    policy = http.RetryPolicy(max_retries=0)
    session: Any = _AsyncSession([_Resp(503)])
    resp = asyncio.run(http.aget_with_retries(session, "u", policy=policy))
    assert resp.status_code == 503
    assert sleeps == []


def test_user_agent() -> None:
    """This function checks that the User-Agent follows the browser-like pattern."""
    assert http.user_agent("x-wrapper", "1.0", "https://x.org/") == (
        "Mozilla/5.0 (compatible; x-wrapper/1.0; +https://x.org/)"
    )


def _cert_failure_requests() -> requests.exceptions.SSLError:
    """
    This function builds the error chain requests raises for a failed certificate check.

    Returns:
        requests.exceptions.SSLError: SSLError(MaxRetryError(reason=SSLError(...))).
    """
    import ssl  # For the certificate error at the root of the chain

    from urllib3.exceptions import (
        MaxRetryError,  # For the error requests wraps the SSL failure in
    )
    from urllib3.exceptions import (
        SSLError as Urllib3SSLError,  # For the SSL error urllib3 raises
    )

    verify = ssl.SSLCertVerificationError(1, "certificate verify failed")
    reason = Urllib3SSLError(verify)
    return requests.exceptions.SSLError(MaxRetryError(cast("Any", None), "/x", reason))


def test_get_does_not_retry_certificate_failure(sleeps: list[float]) -> None:
    """This function checks that a failed certificate check fails at once and that other SSL errors are retried."""
    session: Any = _Session([_cert_failure_requests()])
    with pytest.raises(requests.exceptions.SSLError):
        http.get_with_retries(session, "u")
    assert sleeps == []
    flaky: Any = _Session(
        [requests.exceptions.SSLError("EOF in handshake"), _Resp(200)]
    )
    assert http.get_with_retries(flaky, "u", policy=EXACT).status_code == 200
    assert sleeps == [1.0]


def test_aget_does_not_retry_certificate_failure(sleeps: list[float]) -> None:
    """This function checks that an httpx error keeps the certificate error as its cause, with no retry."""
    import ssl  # For the certificate error set as the httpx error's cause

    error = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    session: Any = _AsyncSession([error])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(http.aget_with_retries(session, "u"))
    assert sleeps == []


def test_async_throttle_serves_several_event_loops() -> None:
    """This function checks that a throttle reused under a second asyncio.run() still queues callers."""
    throttle = http.AsyncThrottle(1000.0)

    async def _burst() -> None:
        await asyncio.gather(*(throttle.await_turn() for _ in range(3)))

    asyncio.run(_burst())
    asyncio.run(_burst())


def test_get_gives_up_on_long_retry_after(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a Retry-After beyond max_retry_after returns the answer, with no early retry."""
    session: Any = _Session([_Resp(429, "3600"), _Resp(200)])
    lg = logging.getLogger("wrapkit_http_test")
    with caplog.at_level(logging.WARNING, logger="wrapkit_http_test"):
        resp = http.get_with_retries(session, "u", logger=lg, label="lbl")
    assert resp.status_code == 429
    assert sleeps == []
    assert len(session.calls) == 1
    assert "lbl: server asks to retry after 3600s" in caplog.text


def test_get_waits_out_retry_after_above_max_wait(sleeps: list[float]) -> None:
    """This function checks that a 60 s Retry-After is waited in full, not cut to max_wait."""
    session: Any = _Session([_Resp(429, "60"), _Resp(200)])
    assert http.get_with_retries(session, "u").status_code == 200
    assert sleeps == [60.0]


def test_aget_gives_up_on_long_retry_after(sleeps: list[float]) -> None:
    """This function checks that the async twin also returns at once on a too-long Retry-After."""
    client: Any = _AsyncSession([_Resp(503, "500"), _Resp(200)])
    resp = asyncio.run(http.aget_with_retries(client, "u"))
    assert resp.status_code == 503
    assert sleeps == []


def test_retry_after_helpers() -> None:
    """This function checks that retry_after parses only applicable numeric values and that gives_up compares."""
    policy = http.RetryPolicy(max_retry_after=10.0)
    assert policy.retry_after(429, " 7 ") == 7.0
    assert policy.retry_after(500, "7") is None
    assert policy.retry_after(429, None) is None
    assert policy.retry_after(429, "nan") is None
    assert policy.gives_up(429, "11")
    assert not policy.gives_up(429, "10")
    assert not policy.gives_up(500, "999")


# --------------------------------------------------------------------------- #
# Provider limits (RateLimit) enforced by Throttle
# --------------------------------------------------------------------------- #


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """
    This function fakes monotonic and wall clocks that sleeps advance.

    Args:
        monkeypatch (pytest.MonkeyPatch): Patches ``time`` and ``asyncio``.

    Returns:
        dict[str, Any]: ``t`` (the clock) and ``sleeps`` (recorded waits).
    """
    state: dict[str, Any] = {"t": 1_000_000.0, "sleeps": []}
    monkeypatch.setattr(time, "monotonic", lambda: state["t"])
    monkeypatch.setattr(time, "time", lambda: state["t"])

    def _sleep(seconds: float) -> None:
        state["sleeps"].append(seconds)
        state["t"] += seconds

    async def _asleep(seconds: float) -> None:
        _sleep(seconds)

    monkeypatch.setattr(time, "sleep", _sleep)
    monkeypatch.setattr(asyncio, "sleep", _asleep)
    monkeypatch.setattr(http, "_SHARED", {})
    return state


def test_rate_limit_interval_is_strictest_window() -> None:
    """This function checks that spacing comes from the strictest of second, minute and hour limits."""
    assert http.RateLimit(requests_per_second=2.0).interval == 0.5
    assert http.RateLimit(per_minute=30).interval == 2.0
    assert http.RateLimit(requests_per_second=5, per_hour=1000).interval == 3.6
    assert http.RateLimit(per_day=25).interval == 0.0
    assert http.RateLimit().describe() == "no limit"
    text = http.RateLimit(per_minute=30, per_day=25, source="https://x").describe()
    assert text == "1 request every 2 s; 25 per day (https://x)"


@pytest.mark.parametrize("field", ["requests_per_second", "per_minute", "per_day"])
def test_rate_limit_rejects_non_positive(field: str) -> None:
    """This function checks that a zero or negative limit is rejected as a mistake."""
    with pytest.raises(ValueError, match=field):
        http.RateLimit(**cast("dict[str, Any]", {field: 0}))


def test_throttle_refuses_faster_than_limit(clock: dict[str, Any]) -> None:
    """This function checks that asking for more than the provider allows raises and that slower is fine."""
    limit = http.RateLimit(requests_per_second=1.0, source="docs")
    with pytest.raises(http.RateLimitError, match="exceeds the provider's limit"):
        http.Throttle(2.0, limit=limit)
    assert http.Throttle(0.5, limit=limit).interval == 2.0
    assert http.Throttle(1.0, limit=limit).interval == 1.0


def test_throttle_limit_cannot_be_disabled(clock: dict[str, Any]) -> None:
    """This function checks that, with a limit, None or 0 means "the limit's rate", never "no throttle"."""
    limit = http.RateLimit(per_minute=60)
    for rate in (None, 0):
        throttle = http.Throttle(rate, limit=limit)
        throttle.wait()
        throttle.wait()
    assert clock["sleeps"] == [1.0, 1.0]


def test_throttles_with_one_key_share_the_budget(clock: dict[str, Any]) -> None:
    """This function checks that two clients of one provider never send faster than the limit together."""
    limit = http.RateLimit(requests_per_second=1.0)
    first = http.Throttle(limit=limit, key="host")
    second = http.Throttle(limit=limit, key="host")
    other = http.Throttle(limit=limit, key="other-host")
    first.wait()
    second.wait()
    other.wait()
    assert clock["sleeps"] == [1.0]


def test_daily_quota_raises_and_persists(clock: dict[str, Any], tmp_path: Any) -> None:
    """This function checks that the quota raises before sending, survives a restart, and rolls over."""
    limit = http.RateLimit(per_day=2)
    throttle = http.Throttle(limit=limit, key="bls", ledger_dir=tmp_path)
    throttle.wait()
    throttle.wait()
    with pytest.raises(http.QuotaExhausted, match="quota of 2 requests"):
        throttle.wait()
    assert (tmp_path / "bls.json").exists()
    restarted = http.Throttle(limit=limit, key="bls", ledger_dir=tmp_path)
    with pytest.raises(http.QuotaExhausted):
        restarted.wait()
    clock["t"] += 86400.0
    restarted.wait()


def test_daily_quota_in_memory_without_key(clock: dict[str, Any]) -> None:
    """This function checks that, without a key, the count is kept in memory only."""
    throttle = http.Throttle(limit=http.RateLimit(per_day=1))
    throttle.wait()
    with pytest.raises(http.QuotaExhausted):
        throttle.wait()


def test_unreadable_ledger_starts_afresh(clock: dict[str, Any], tmp_path: Any) -> None:
    """This function checks that a corrupt ledger file is ignored rather than blocking requests."""
    (tmp_path / "k.json").write_text("not json", encoding="utf-8")
    throttle = http.Throttle(
        limit=http.RateLimit(per_day=1), key="k", ledger_dir=tmp_path
    )
    throttle.wait()


def test_ledger_default_dir_and_safe_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the default ledger lives under ~/.cache/wrapkit and that keys are sanitised."""
    path = http._ledger_path("api.x.org/v1", None)
    assert path is not None
    assert path.parent.parts[-3:] == (".cache", "wrapkit", "rate_limits")
    assert path.name == "api.x.org_v1.json"
    assert http._ledger_path(None, None) is None


def test_endpoint_limit_defaults() -> None:
    """This function checks that an EndpointLimit derives its key, stands alone and matches by URL."""
    limit = http.RateLimit(per_minute=6)
    entry = http.EndpointLimit(limit)
    assert (entry.limit, entry.key, entry.within, entry.match) == (
        limit,
        None,
        False,
        True,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(entry, "key", "x")  # ruff: ignore[set-attr-with-constant] - assigning the frozen field directly fails type checking


def test_throttle_within_waits_on_its_own_budget_first(clock: dict[str, Any]) -> None:
    """This function checks that the inner wait comes first, so the outer slot is taken closest to the send."""
    outer = http.Throttle(limit=http.RateLimit(per_minute=20), key="api")
    inner = http.Throttle(
        limit=http.RateLimit(per_minute=60), key="api/data", within=outer
    )
    assert inner.within is outer
    assert http.Throttle(None).within is None
    start = clock["t"]
    inner.wait()
    inner.wait()
    # Inner: 1 s since its last request; outer: the 3 s gap less that second.
    assert clock["sleeps"] == [1.0, 2.0]
    assert inner._state.last == start + 1.0
    assert outer._state.last == start + 3.0
    outer.wait()  # the outer budget is shared with the API's other requests
    assert clock["sleeps"] == [1.0, 2.0, 3.0]


def test_throttle_within_without_a_budget_of_its_own(clock: dict[str, Any]) -> None:
    """This function checks that an inner throttle with no limit still waits on the outer one."""
    outer = http.Throttle(limit=http.RateLimit(requests_per_second=0.5))
    inner = http.Throttle(None, within=outer)
    inner.wait()
    inner.wait()
    assert clock["sleeps"] == [2.0]


def test_inner_quota_takes_no_outer_slot(clock: dict[str, Any], tmp_path: Any) -> None:
    """This function checks that a used-up inner quota raises before the outer throttle is touched."""
    outer = http.Throttle(
        limit=http.RateLimit(per_day=5), key="api", ledger_dir=tmp_path
    )
    inner = http.Throttle(
        limit=http.RateLimit(per_day=1),
        key="api/data",
        within=outer,
        ledger_dir=tmp_path,
    )
    inner.wait()
    assert outer._ledger is not None
    assert len(outer._ledger.times) == 1
    last = outer._state.last
    with pytest.raises(http.QuotaExhausted, match="quota of 1 requests"):
        inner.wait()
    assert len(outer._ledger.times) == 1
    assert outer._state.last == last


def test_outer_quota_takes_no_inner_slot(clock: dict[str, Any], tmp_path: Any) -> None:
    """This function checks that a used-up outer quota raises before the inner throttle counts a request."""
    outer = http.Throttle(
        limit=http.RateLimit(per_day=1), key="api", ledger_dir=tmp_path
    )
    middle = http.Throttle(None, within=outer)
    inner = http.Throttle(
        limit=http.RateLimit(per_day=5),
        key="api/data",
        within=middle,
        ledger_dir=tmp_path,
    )
    inner.wait()
    assert inner._ledger is not None
    with pytest.raises(http.QuotaExhausted, match="quota of 1 requests"):
        inner.wait()
    assert len(inner._ledger.times) == 1


def test_async_throttle_within(clock: dict[str, Any], tmp_path: Any) -> None:
    """This function checks that the async twin waits on its own budget, then on the outer one."""
    outer = http.AsyncThrottle(
        limit=http.RateLimit(per_minute=20, per_day=2), key="api", ledger_dir=tmp_path
    )
    inner = http.AsyncThrottle(
        limit=http.RateLimit(per_minute=60, per_day=5),
        key="api/data",
        ledger_dir=tmp_path,
        within=outer,
    )
    bare = http.AsyncThrottle(None, within=outer)
    assert inner.within is outer

    async def _run() -> None:
        await inner.await_turn()
        await inner.await_turn()
        with pytest.raises(http.QuotaExhausted):
            await bare.await_turn()

    asyncio.run(_run())
    assert clock["sleeps"] == [1.0, 2.0]
    assert inner._ledger is not None
    assert len(inner._ledger.times) == 2


def test_async_throttle_enforces_limit_and_quota(clock: dict[str, Any]) -> None:
    """This function checks that the async twin keeps the spacing and the daily quota."""
    limit = http.RateLimit(requests_per_second=0.5, per_day=2)
    throttle = http.AsyncThrottle(limit=limit)

    async def _run() -> None:
        await throttle.await_turn()
        await throttle.await_turn()
        with pytest.raises(http.QuotaExhausted):
            await throttle.await_turn()

    asyncio.run(_run())
    assert clock["sleeps"] == [2.0]
    with pytest.raises(http.RateLimitError):
        http.AsyncThrottle(1.0, limit=limit)


def test_quota_only_limit_does_not_sleep(clock: dict[str, Any]) -> None:
    """This function checks that a per-day limit alone counts requests but never spaces them."""
    throttle = http.Throttle(limit=http.RateLimit(per_day=5))
    throttle.wait()
    throttle.wait()
    assert clock["sleeps"] == []


def test_async_throttles_with_one_key_queue_together(clock: dict[str, Any]) -> None:
    """This function checks that two AsyncThrottles of one key in one loop never send at the same instant."""
    limit = http.RateLimit(requests_per_second=1.0)
    first = http.AsyncThrottle(limit=limit, key="host")
    second = http.AsyncThrottle(limit=limit, key="host")
    sent: list[float] = []

    async def _one(throttle: http.AsyncThrottle) -> None:
        await throttle.await_turn()
        sent.append(clock["t"])

    async def _run() -> None:
        await asyncio.gather(_one(first), _one(second), _one(first), _one(second))

    asyncio.run(_run())
    assert sent == sorted(sent)
    assert [b - a for a, b in itertools.pairwise(sent)] == [1.0, 1.0, 1.0]
    asyncio.run(_run())  # a new loop gets a new lock; the history carries on
    assert len(sent) == 8


def test_clients_of_one_key_share_the_daily_quota(
    clock: dict[str, Any], tmp_path: Any
) -> None:
    """This function checks that two clients of one key count against one quota and that the stricter one wins."""
    first = http.Throttle(limit=http.RateLimit(per_day=3), key="q", ledger_dir=tmp_path)
    second = http.Throttle(
        limit=http.RateLimit(per_day=2), key="q", ledger_dir=tmp_path
    )
    first.wait()
    second.wait()
    with pytest.raises(http.QuotaExhausted, match="quota of 2"):
        first.wait()


# --------------------------------------------------------------------------- #
# Any method: request_with_retries and arequest_with_retries
# --------------------------------------------------------------------------- #


class _MethodSession(_Session):
    """This class is a :class:`_Session` that also answers ``request(method, url)``."""

    def __init__(self, script: list[Any]) -> None:
        """
        This method keeps the script.

        Args:
            script (list[Any]): Responses to return or exceptions to raise.
        """
        super().__init__(script)
        self.methods: list[str] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        """
        This method records the method, then returns or raises the next scripted item.

        Args:
            method (str): The HTTP method.
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next response.
        """
        self.methods.append(method)
        return self.get(url, **kwargs)


class _AsyncMethodSession(_MethodSession):
    """This class is the async twin of :class:`_MethodSession`."""

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        """
        This method records the method, then returns or raises the next scripted item.

        Args:
            method (str): The HTTP method.
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next response.
        """
        self.methods.append(method)
        return _Session.get(self, url, **kwargs)

    async def get(self, url: str, **kwargs: Any) -> Any:
        """
        This method returns or raises the next scripted item.

        Args:
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next response.
        """
        return _Session.get(self, url, **kwargs)


def test_request_retries_a_post(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a POST is sent with session.request and retried like a GET."""
    session: Any = _MethodSession([_Resp(502), _Resp(201)])
    lg = logging.getLogger("wrapkit_http_test")
    with caplog.at_level(logging.WARNING, logger="wrapkit_http_test"):
        resp = http.request_with_retries(
            session, "post", "u", policy=EXACT, logger=lg, label="lbl", json={"a": 1}
        )
    assert resp.status_code == 201
    assert session.methods == ["POST", "POST"]
    assert session.calls[0] == ("u", {"json": {"a": 1}})
    assert sleeps == [1.0]
    assert "Retrying POST lbl in 1.0s (attempt 2/5): HTTP 502" in caplog.text


def test_request_get_goes_through_session_get(sleeps: list[float]) -> None:
    """This function checks that a GET uses session.get, so doubles that only define get still work."""
    session: Any = _Session([_Resp(200)])
    assert http.request_with_retries(session, "GET", "u").status_code == 200


def test_request_does_not_retry_certificate_failure(sleeps: list[float]) -> None:
    """This function checks that a POST that fails the certificate check is not retried."""
    session: Any = _MethodSession([_cert_failure_requests(), _Resp(200)])
    with pytest.raises(requests.exceptions.SSLError):
        http.request_with_retries(session, "POST", "u")
    assert sleeps == []
    assert len(session.calls) == 1


def test_arequest_retries_a_post(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that the async twin sends other methods with client.request."""
    session: Any = _AsyncMethodSession([_Resp(429, "2"), _Resp(200)])
    lg = logging.getLogger("wrapkit_ahttp_test")
    with caplog.at_level(logging.WARNING, logger="wrapkit_ahttp_test"):
        resp = asyncio.run(
            http.arequest_with_retries(session, "PUT", "u", logger=lg, data=b"x")
        )
    assert resp.status_code == 200
    assert session.methods == ["PUT", "PUT"]
    assert sleeps == [2.0]
    assert "Retrying PUT u in 2.0s" in caplog.text
    getter: Any = _AsyncMethodSession([_Resp(200)])
    assert (
        asyncio.run(http.arequest_with_retries(getter, "get", "u")).status_code == 200
    )
    assert getter.methods == []


def test_arequest_does_not_retry_certificate_failure(sleeps: list[float]) -> None:
    """This function checks that an async POST failing the certificate check is not retried."""
    import ssl  # For the certificate error set as the httpx error's cause

    error = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    session: Any = _AsyncMethodSession([error])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(http.arequest_with_retries(session, "POST", "u"))
    assert sleeps == []


# --------------------------------------------------------------------------- #
# Retry-After: default wait and values with a unit word
# --------------------------------------------------------------------------- #


def test_default_retry_after_for_a_bare_429(sleeps: list[float]) -> None:
    """This function checks that a 429 without a usable Retry-After waits default_retry_after."""
    policy = http.RetryPolicy(default_retry_after=60.0, jitter=False)
    assert policy.wait(1, 429) == 60.0
    assert policy.wait(1, 503, "Wed, 21 Oct 2015 07:28:00 GMT") == 60.0
    assert policy.wait(1, 429, "5") == 5.0
    assert policy.wait(1, 500) == 1.0  # not a Retry-After status
    assert policy.wait(2) == 2.0
    session: Any = _Session([_Resp(429), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    assert sleeps == [60.0]


def test_default_retry_after_is_capped_like_a_header(sleeps: list[float]) -> None:
    """This function checks that a default longer than max_retry_after ends the retries, as a header would."""
    policy = http.RetryPolicy(default_retry_after=600.0)
    assert policy.gives_up(429, None)
    assert not http.RetryPolicy().gives_up(429, None)
    session: Any = _Session([_Resp(429), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 429
    assert sleeps == []


@pytest.mark.parametrize(
    ("header", "seconds"),
    [
        ("30 seconds", 30.0),
        ("21724 sec", 21724.0),
        ("5s", 5.0),
        (" 2.5 Secs ", 2.5),
        ("1 second", 1.0),
        ("5 min", None),
        ("soon", None),
        ("-5 s", None),
    ],
)
def test_retry_after_with_a_unit_word(header: str, seconds: float | None) -> None:
    """This function checks that a number of seconds followed by a unit word is read and that other units are not."""
    assert http.RetryPolicy().retry_after(429, header) == seconds


def test_retry_after_with_a_unit_word_drives_the_loop(sleeps: list[float]) -> None:
    """This function checks that '30 seconds' is waited and that '21724 sec' is too long and ends the retries."""
    session: Any = _Session([_Resp(429, "30 seconds"), _Resp(200)])
    assert http.get_with_retries(session, "u").status_code == 200
    assert sleeps == [30.0]
    long: Any = _Session([_Resp(429, "21724 sec"), _Resp(200)])
    assert http.get_with_retries(long, "u").status_code == 429
    assert sleeps == [30.0]


# --------------------------------------------------------------------------- #
# ThrottledRetry and adapter_session, for retries inside urllib3
# --------------------------------------------------------------------------- #


def _u3(status: int, body: bytes = b"", **headers: str) -> Any:
    """
    This function builds a urllib3 response.

    Args:
        status (int): HTTP status.
        body (bytes): The body.
        **headers (str): Headers, ``Retry_After`` spelled with an underscore.

    Returns:
        Any: The response.
    """
    import io  # For the in-memory body of the urllib3 response

    from urllib3.response import HTTPResponse  # For building the urllib3 response

    return HTTPResponse(
        body=io.BytesIO(body),
        status=status,
        headers={k.replace("_", "-"): v for k, v in headers.items()},
        preload_content=False,
        reason="R",
    )


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """
    This function makes urllib3 answer from a script instead of the network.

    Args:
        monkeypatch (pytest.MonkeyPatch): Patches the connection pool.

    Returns:
        list[Any]: The script: append urllib3 responses or exceptions.
    """
    from urllib3.connectionpool import (
        HTTPConnectionPool,  # For patching urllib3 to answer from the script
    )

    script: list[Any] = []

    def _make_request(
        self: Any, conn: Any, method: str, url: str, **kwargs: Any
    ) -> Any:
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(HTTPConnectionPool, "_make_request", _make_request)
    return script


def test_adapter_session_retries_through_the_throttle(
    clock: dict[str, Any], pool: list[Any]
) -> None:
    """This function checks that urllib3 waits Retry-After, then the throttle, then retries."""
    throttle = http.Throttle(0.1, key="adapter")  # one request every 10 s
    policy = http.RetryPolicy(jitter=False)
    session = http.adapter_session(throttle, policy, user_agent="ua/1")
    pool.extend([_u3(503, Retry_After="3 seconds"), _u3(500), _u3(200, b"ok")])
    throttle.wait()  # the first attempt is the caller's to throttle
    resp = session.get("http://example.invalid/x")
    assert resp.status_code == 200
    assert resp.text == "ok"
    # 3 s Retry-After, then 7 s more for the throttle; then the backoff of
    # the second failure (2 s), then 8 s for the throttle.
    assert clock["sleeps"] == [3.0, 7.0, 2.0, 8.0]
    assert session.headers["User-Agent"] == "ua/1"
    adapter: Any = session.get_adapter("https://example.invalid/")
    assert isinstance(adapter.max_retries, http.ThrottledRetry)
    assert adapter.max_retries.throttle is throttle
    assert adapter.max_retries.policy is policy
    assert adapter is session.get_adapter("http://example.invalid/")


def test_adapter_session_returns_the_last_answer(
    clock: dict[str, Any], pool: list[Any]
) -> None:
    """This function checks that the answer is returned when retries are used up or a Retry-After is too long."""
    session = http.adapter_session(None, http.RetryPolicy(max_retries=1, jitter=False))
    pool.extend([_u3(502), _u3(503)])
    assert session.get("http://example.invalid/x").status_code == 503
    assert clock["sleeps"] == [1.0]
    pool.append(_u3(429, Retry_After="3600"))
    assert session.get("http://example.invalid/x").status_code == 429
    assert clock["sleeps"] == [1.0]
    assert pool == []


def test_adapter_session_does_not_retry_certificate_failure(
    clock: dict[str, Any], pool: list[Any]
) -> None:
    """This function checks that a failed certificate check surfaces at once as requests' SSLError."""
    import ssl  # For the certificate verification error the pool raises

    from urllib3.exceptions import (
        SSLError as Urllib3SSLError,  # For the SSL error passed to increment()
    )

    session = http.adapter_session(None)
    pool.extend(
        [ssl.SSLCertVerificationError(1, "certificate verify failed"), _u3(200)]
    )
    with pytest.raises(requests.exceptions.SSLError):
        session.get("http://example.invalid/x")
    assert len(pool) == 1
    assert clock["sleeps"] == []
    retry = http.ThrottledRetry.from_policy()
    err = Urllib3SSLError(ssl.SSLCertVerificationError(1, "failed"))
    with pytest.raises(Urllib3SSLError):
        retry.increment("GET", "/x", error=err)


def test_adapter_session_reuses_a_given_session() -> None:
    """This function checks that a given session is mounted on and that a retry subclass can be chosen."""

    class _Refusing(http.ThrottledRetry):
        """This class never retries a 429 (a subclass overriding is_retry)."""

        def is_retry(
            self, method: str, status_code: int, has_retry_after: bool = False
        ) -> bool:
            """
            This method refuses 429 and defers the rest.

            Args:
                method (str): The method.
                status_code (int): The status.
                has_retry_after (bool): Whether Retry-After came.

            Returns:
                bool: Whether to retry.
            """
            if status_code == 429:
                return False
            return super().is_retry(method, status_code, has_retry_after)

    given = requests.Session()
    agent = given.headers["User-Agent"]
    session = http.adapter_session(
        None, session=given, retry_class=_Refusing, allowed_methods={"GET", "POST"}
    )
    assert session is given
    assert session.headers["User-Agent"] == agent
    adapter: Any = session.get_adapter("https://x/")
    retry = adapter.max_retries
    assert isinstance(retry, _Refusing)
    assert not retry.is_retry("GET", 429)
    assert retry.is_retry("POST", 503)
    copy = retry.new(total=1)
    assert isinstance(copy, _Refusing)
    assert not copy.is_retry("GET", 429)


def test_throttled_retry_survives_copying() -> None:
    """This function checks that Retry.new() keeps the throttle and the policy, built either way."""
    throttle = http.Throttle(None)
    policy = http.RetryPolicy(max_retries=2)
    built = http.ThrottledRetry.from_policy(policy, throttle)
    assert built.total == 2
    assert built.raise_on_status is False
    assert set(built.status_forcelist or ()) == set(policy.statuses)
    copy = built.new(total=1)
    assert (copy.throttle, copy.policy, copy.total) == (throttle, policy, 1)
    plain = http.ThrottledRetry(total=3, backoff_factor=0.5, throttle=throttle)
    plain_copy = plain.increment("GET", "/x", response=_u3(503))
    assert plain_copy.throttle is throttle
    assert plain_copy.policy is None
    assert plain_copy.total == 2


def test_throttled_retry_waits_follow_the_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that backoff and Retry-After come from the policy, or from urllib3 without one."""
    monkeypatch.setattr(http, "_jitter", lambda: 1.0)
    retry = http.ThrottledRetry.from_policy(http.RetryPolicy(max_retry_after=50.0))
    assert retry.get_backoff_time() == 0.0
    once = retry.increment("GET", "/x", response=_u3(500))
    twice = once.increment("GET", "/x", response=_u3(500))
    assert once.get_backoff_time() == 1.0  # urllib3 alone would wait 0
    assert twice.get_backoff_time() == 2.0
    assert retry.get_retry_after(_u3(429, Retry_After="5 seconds")) == 5.0
    assert retry.get_retry_after(_u3(503, Retry_After="40")) == 40.0
    assert retry.get_retry_after(_u3(500, Retry_After="40")) is None
    assert retry.get_retry_after(_u3(429)) is None
    plain = http.ThrottledRetry(total=3, backoff_factor=1.0)
    plain_once = plain.increment("GET", "/x", response=_u3(500))
    plain_twice = plain_once.increment("GET", "/x", response=_u3(500))
    assert plain_once.get_backoff_time() == 0.0
    assert plain_twice.get_backoff_time() == 2.0
    assert plain.get_retry_after(_u3(429, Retry_After="7")) == 7.0


def test_throttled_retry_retries_only_policy_statuses() -> None:
    """This function checks that, with a policy, a 413 carrying Retry-After is not retried, while urllib3's would be."""
    retry = http.ThrottledRetry.from_policy(http.RetryPolicy())
    assert retry.is_retry("GET", 503)
    assert not retry.is_retry("GET", 413, has_retry_after=True)
    assert not retry.is_retry("POST", 503)  # not an allowed method
    plain = http.ThrottledRetry(total=3)
    assert plain.is_retry("GET", 413, has_retry_after=True)


def test_throttled_retry_gives_up_on_long_retry_after() -> None:
    """This function checks that a Retry-After beyond max_retry_after ends the retries at once."""
    from urllib3.exceptions import (
        MaxRetryError,  # For the error that ends urllib3's retries
    )

    retry = http.ThrottledRetry.from_policy(http.RetryPolicy(max_retry_after=10.0))
    with pytest.raises(MaxRetryError, match="too long"):
        retry.increment("GET", "/x", response=_u3(429, Retry_After="11"))
    assert retry.increment("GET", "/x", response=_u3(429, Retry_After="10")).total == 3


def test_throttled_retry_sleep_waits_on_the_throttle(sleeps: list[float]) -> None:
    """This function checks that sleep() runs urllib3's wait, then the throttle, or only the wait without one."""
    waits: list[str] = []
    throttle = http.Throttle(None)
    throttle.wait = lambda: waits.append("wait")  # type: ignore[method-assign]
    retry = http.ThrottledRetry.from_policy(http.RetryPolicy(jitter=False), throttle)
    retry.sleep(_u3(429, Retry_After="4"))
    assert sleeps == [4.0]
    assert waits == ["wait"]
    http.ThrottledRetry.from_policy().sleep()
    assert waits == ["wait"]


class _ClosingResp(_Resp):
    """This class is a :class:`_Resp` that records whether it was closed."""

    closed = False

    def close(self) -> None:
        """This method records the close."""
        self.closed = True


def test_streamed_answer_is_closed_before_a_retry(sleeps: list[float]) -> None:
    """This function checks that a streamed answer that is retried is closed and that the one returned stays open."""
    first, last = _ClosingResp(503), _ClosingResp(200)
    session: Any = _Session([first, last])
    resp = http.request_with_retries(session, "GET", "u", policy=EXACT, stream=True)
    assert resp.status_code == 200
    assert first.closed
    assert not last.closed
    assert session.calls[0] == ("u", {"stream": True})


# --------------------------------------------------------------------------- #
# 0.8: growth, retry_after_floor, transport_errors, retry_answer, on_retry
# --------------------------------------------------------------------------- #


def test_growth_sets_the_backoff_base() -> None:
    """This function checks that growth=3 waits 1, 3, 9, ... and that the default policy still doubles."""
    policy = http.RetryPolicy(growth=3.0, backoff=1.0, jitter=False, max_wait=math.inf)
    assert [policy.wait(a) for a in (1, 2, 3, 4, 5)] == [1.0, 3.0, 9.0, 27.0, 81.0]
    constant = http.RetryPolicy(growth=1.0, backoff=2.0, jitter=False)
    assert [constant.wait(a) for a in (1, 2, 3)] == [2.0, 2.0, 2.0]
    assert http.RetryPolicy().growth == 2.0
    assert [EXACT.wait(a) for a in (1, 2, 3, 4, 5, 6)] == [1, 2, 4, 8, 16, 30]


def test_growth_below_one_shrinks_the_backoff(sleeps: list[float]) -> None:
    """This function checks that growth=0.5 halves each wait."""
    policy = http.RetryPolicy(growth=0.5, backoff=4.0, jitter=False)
    assert [policy.wait(a) for a in (1, 2, 3, 4)] == [4.0, 2.0, 1.0, 0.5]
    session: Any = _Session([_Resp(500), _Resp(500), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    assert sleeps == [4.0, 2.0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"growth": 0.0},
        {"growth": -2.0},
        {"growth": math.nan},
        {"backoff": -1.0},
        {"backoff": math.nan},
    ],
)
def test_policy_rejects_a_non_positive_growth_or_negative_backoff(
    kwargs: dict[str, Any],
) -> None:
    """This function checks that a growth of 0 or less and a negative backoff are refused at once."""
    with pytest.raises(ValueError, match="RetryPolicy"):
        http.RetryPolicy(**kwargs)


def test_growth_drives_the_loop(sleeps: list[float]) -> None:
    """This function checks that the retry loop waits backoff * growth ** (n - 1)."""
    policy = http.RetryPolicy(backoff=2.0, growth=5.0, jitter=False, max_wait=math.inf)
    session: Any = _Session([_Resp(500), _Resp(500), _Resp(500), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    assert sleeps == [2.0, 10.0, 50.0]


def test_retry_after_floor_waits_the_longer() -> None:
    """This function checks that, with the floor, Retry-After is a lower bound on the backoff."""
    floor = http.RetryPolicy(retry_after_floor=True, jitter=False)
    assert floor.wait(1, 429, "5") == 5.0  # 5 > backoff 1
    assert floor.wait(4, 429, "5") == 8.0  # backoff 8 > 5
    assert floor.wait(4, 500, "5") == 8.0  # 500 carries no usable Retry-After
    assert floor.wait(1, 503, "600") == 120.0  # capped at max_retry_after
    assert floor.wait(6, 429, "40") == 40.0  # backoff capped at max_wait (30)
    defaulted = http.RetryPolicy(
        retry_after_floor=True, default_retry_after=3.0, jitter=False
    )
    assert defaulted.wait(1, 429) == 3.0
    assert defaulted.wait(3, 429) == 4.0
    assert EXACT.wait(4, 429, "5") == 5.0  # without the floor, as before


def test_retry_after_floor_in_the_loop(sleeps: list[float]) -> None:
    """This function checks that the loop waits max(backoff, Retry-After) and that a too-long one still ends it."""
    policy = http.RetryPolicy(retry_after_floor=True, jitter=False, backoff=4.0)
    session: Any = _Session([_Resp(429, "1"), _Resp(429, "20"), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    assert sleeps == [4.0, 20.0]
    sleeps.clear()
    too_long: Any = _Session([_Resp(429, "121"), _Resp(200)])
    assert http.get_with_retries(too_long, "u", policy=policy).status_code == 429
    assert sleeps == []
    assert len(too_long.calls) == 1


def test_retry_after_floor_in_aget(sleeps: list[float]) -> None:
    """This function checks that the async loop applies the floor too."""
    policy = http.RetryPolicy(retry_after_floor=True, jitter=False, backoff=4.0)
    session: Any = _AsyncSession([_Resp(503, "2"), _Resp(503, "600"), _Resp(200)])
    resp = asyncio.run(http.aget_with_retries(session, "u", policy=policy))
    assert resp.status_code == 503
    assert sleeps == [4.0]


def test_no_transport_errors_retried(sleeps: list[float]) -> None:
    """This function checks that transport_errors=() raises the first transport error, sync and async."""
    policy = http.RetryPolicy(transport_errors=())
    session: Any = _Session([requests.ConnectionError("down"), _Resp(200)])
    with pytest.raises(requests.ConnectionError):
        http.get_with_retries(session, "u", policy=policy)
    assert len(session.calls) == 1
    asession: Any = _AsyncSession([httpx.ConnectError("down"), _Resp(200)])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(http.aget_with_retries(asession, "u", policy=policy))
    assert len(asession.calls) == 1
    assert sleeps == []
    still: Any = _Session([_Resp(503), _Resp(200)])
    assert http.get_with_retries(still, "u", policy=policy).status_code == 200


def test_chosen_transport_errors(sleeps: list[float]) -> None:
    """This function checks that only the listed errors are retried and that a certificate failure never is."""
    policy = http.RetryPolicy(
        transport_errors=(requests.ConnectionError, requests.Timeout), jitter=False
    )
    session: Any = _Session([requests.Timeout("t"), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    chunked: Any = _Session([requests.exceptions.ChunkedEncodingError("cut")])
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        http.get_with_retries(chunked, "u", policy=policy)
    cert: Any = _Session([_cert_failure_requests(), _Resp(200)])
    with pytest.raises(requests.exceptions.SSLError):
        http.get_with_retries(cert, "u", policy=policy)
    apolicy = http.RetryPolicy(transport_errors=(httpx.ReadTimeout,), jitter=False)
    asession: Any = _AsyncSession([httpx.ReadTimeout("t"), _Resp(200)])
    assert (
        asyncio.run(http.aget_with_retries(asession, "u", policy=apolicy)).status_code
        == 200
    )
    refused: Any = _AsyncSession([httpx.ConnectError("x")])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(http.aget_with_retries(refused, "u", policy=apolicy))
    assert sleeps == [1.0, 1.0]


def test_transport_exclude_wins_over_a_parent(sleeps: list[float]) -> None:
    """This function checks that an excluded subclass is raised at once while its parent is retried."""
    policy = http.RetryPolicy(
        transport_errors=(requests.ConnectionError, requests.Timeout),
        transport_exclude=(requests.exceptions.SSLError,),
        jitter=False,
    )
    session: Any = _Session([requests.ConnectionError("down"), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    handshake: Any = _Session([requests.exceptions.SSLError("handshake"), _Resp(200)])
    with pytest.raises(requests.exceptions.SSLError):
        http.get_with_retries(handshake, "u", policy=policy)
    assert len(handshake.calls) == 1
    default: Any = _Session([requests.exceptions.SSLError("handshake"), _Resp(200)])
    assert http.get_with_retries(default, "u", policy=EXACT).status_code == 200
    assert http.RetryPolicy().transport_exclude == ()
    apolicy = http.RetryPolicy(transport_exclude=(httpx.ReadTimeout,), jitter=False)
    asession: Any = _AsyncSession([httpx.ConnectTimeout("t"), _Resp(200)])
    done = asyncio.run(http.aget_with_retries(asession, "u", policy=apolicy))
    assert done.status_code == 200
    slow: Any = _AsyncSession([httpx.ReadTimeout("t"), _Resp(200)])
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(http.aget_with_retries(slow, "u", policy=apolicy))
    assert sleeps == [1.0, 1.0, 1.0]


def test_retry_error_vetoes_a_retry(sleeps: list[float]) -> None:
    """This function checks that retry_error is asked only for retries the types allow, while one is left."""
    asked: list[tuple[str, int]] = []

    def _first_only(exc: BaseException, attempt: int) -> bool:
        asked.append((type(exc).__name__, attempt))
        return attempt < 2

    error = requests.ConnectionError("down")
    session: Any = _MethodSession([error, error, _Resp(200)])
    with pytest.raises(requests.ConnectionError):
        http.request_with_retries(
            session, "POST", "u", policy=EXACT, retry_error=_first_only
        )
    assert asked == [("ConnectionError", 1), ("ConnectionError", 2)]
    assert sleeps == [1.0]
    asked.clear()
    odd: Any = _Session([requests.exceptions.InvalidURL("bad"), error])
    with pytest.raises(requests.exceptions.InvalidURL):
        http.get_with_retries(odd, "u", retry_error=_first_only)
    last: Any = _Session([error])
    with pytest.raises(requests.ConnectionError):
        http.get_with_retries(
            last, "u", policy=http.RetryPolicy(max_retries=0), retry_error=_first_only
        )
    assert asked == []  # not retried by type, or no retry left
    aerror = httpx.ConnectError("down")
    asession: Any = _AsyncMethodSession([aerror, aerror, _Resp(200)])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(
            http.arequest_with_retries(
                asession, "PUT", "u", policy=EXACT, retry_error=_first_only
            )
        )
    aget: Any = _AsyncSession([aerror, _Resp(200)])
    done = asyncio.run(
        http.aget_with_retries(aget, "u", policy=EXACT, retry_error=lambda *_: True)
    )
    assert done.status_code == 200
    assert asked == [("ConnectError", 1), ("ConnectError", 2)]


def test_retry_event_is_public() -> None:
    """This function checks that RetryEvent is exported and frozen."""
    assert "RetryEvent" in http.__all__
    event = http.RetryEvent("GET", "x", 1.0, 2, 5, "HTTP 503", 503)
    assert event.error is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(event, "wait", 2.0)  # ruff: ignore[set-attr-with-constant] - assigning the frozen field directly fails type checking


def test_on_retry_replaces_the_log_line(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that on_retry gets one event per retry, for a status and a transport error."""
    events: list[http.RetryEvent] = []
    error = requests.ConnectionError("down")
    session: Any = _MethodSession([_Resp(503, "2"), error, _Resp(200)])
    lg = logging.getLogger("wrapkit_http_test")
    with caplog.at_level(logging.DEBUG, logger="wrapkit_http_test"):
        resp = http.request_with_retries(
            session,
            "post",
            "https://h/x?api_key=SECRET",
            policy=EXACT,
            logger=lg,
            label="x",
            on_retry=events.append,
        )
    assert resp.status_code == 200
    assert events == [
        http.RetryEvent("POST", "x", 2.0, 2, 5, "HTTP 503", 503, None),
        http.RetryEvent("POST", "x", 2.0, 3, 5, "ConnectionError", None, error),
    ]
    assert "Retrying" not in caplog.text
    assert "HTTP 503 for x" in caplog.text  # the DEBUG answer line stays
    gets: list[http.RetryEvent] = []
    again: Any = _Session([_Resp(500), _Resp(200)])
    http.get_with_retries(again, "u", policy=EXACT, on_retry=gets.append)
    assert [e.reason for e in gets] == ["HTTP 500"]


def test_aon_retry_events(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that the async loops hand the same events to on_retry."""
    events: list[http.RetryEvent] = []
    error = httpx.ConnectError("x")
    session: Any = _AsyncMethodSession([_Resp(429, "3"), error, _Resp(200)])
    lg = logging.getLogger("wrapkit_ahttp_test")
    with caplog.at_level(logging.WARNING, logger="wrapkit_ahttp_test"):
        resp = asyncio.run(
            http.arequest_with_retries(
                session, "PUT", "u", policy=EXACT, logger=lg, on_retry=events.append
            )
        )
    assert resp.status_code == 200
    assert events == [
        http.RetryEvent("PUT", "u", 3.0, 2, 5, "HTTP 429", 429, None),
        http.RetryEvent("PUT", "u", 2.0, 3, 5, "ConnectError", None, error),
    ]
    assert not caplog.text
    gets: list[http.RetryEvent] = []
    again: Any = _AsyncSession([_Resp(502), _Resp(200)])
    asyncio.run(http.aget_with_retries(again, "u", policy=EXACT, on_retry=gets.append))
    assert [(e.status, e.attempt) for e in gets] == [(502, 2)]


class _BodyResp(_ClosingResp):
    """This class is a :class:`_ClosingResp` with a JSON body."""

    def __init__(self, status: int, body: Any = None) -> None:
        """
        This method builds the response.

        Args:
            status (int): HTTP status.
            body (Any): What ``json()`` returns.
        """
        super().__init__(status)
        self.body = body

    def json(self) -> Any:
        """
        This method returns the body.

        Returns:
            Any: The body.
        """
        return self.body


def _throttled_in_body(resp: Any, attempt: int) -> float | None:
    """
    This function reads a throttling error reported inside a 200 answer.

    Args:
        resp (Any): The answer.
        attempt (int): The attempt that got it.

    Returns:
        float | None: The wait the answer asks for, or ``None``.
    """
    body = resp.json()
    if isinstance(body, dict) and body.get("error", {}).get("code") == 429:
        return float(body["error"]["message"].split()[-2])
    return None


THROTTLED = {"error": {"code": 429, "message": "Too many. Retry after 7 sec"}}


def test_retry_answer_retries_a_200(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a wait from retry_answer retries the answer and that None falls through."""
    seen: list[int] = []

    def _hook(resp: Any, attempt: int) -> float | None:
        seen.append(attempt)
        return _throttled_in_body(resp, attempt)

    session: Any = _Session(
        [_BodyResp(200, THROTTLED), _BodyResp(503, {}), _BodyResp(200, {"ok": 1})]
    )
    lg = logging.getLogger("wrapkit_http_test")
    with caplog.at_level(logging.WARNING, logger="wrapkit_http_test"):
        resp = http.get_with_retries(
            session, "u", policy=EXACT, logger=lg, label="x", retry_answer=_hook
        )
    assert resp.json() == {"ok": 1}
    assert seen == [1, 2, 3]
    assert sleeps == [7.0, 2.0]  # the 503 still follows the status rules
    assert "Retrying GET x in 7.0s (attempt 2/5): HTTP 200" in caplog.text


def test_retry_answer_respects_max_retries(sleeps: list[float]) -> None:
    """This function checks that retry_answer is asked only while a retry is allowed."""
    seen: list[int] = []

    def _hook(resp: Any, attempt: int) -> float | None:
        seen.append(attempt)
        return 1.5

    policy = http.RetryPolicy(max_retries=2)
    session: Any = _Session([_BodyResp(200)] * 3)
    resp = http.get_with_retries(session, "u", policy=policy, retry_answer=_hook)
    assert resp.status_code == 200
    assert seen == [1, 2]
    assert sleeps == [1.5, 1.5]
    none: Any = _Session([_BodyResp(200)])
    http.get_with_retries(
        none, "u", policy=http.RetryPolicy(max_retries=0), retry_answer=_hook
    )
    assert seen == [1, 2]


def test_retry_answer_closes_a_streamed_answer_and_clamps(sleeps: list[float]) -> None:
    """This function checks that a streamed answer retried by retry_answer is closed and that a negative wait is 0."""
    first, last = _BodyResp(200, THROTTLED), _BodyResp(200, {})
    session: Any = _MethodSession([first, last])
    resp = http.request_with_retries(
        session,
        "POST",
        "u",
        stream=True,
        retry_answer=lambda _, n: -3.0 if n == 1 else None,
    )
    assert cast("Any", resp) is last
    assert first.closed
    assert not last.closed
    assert sleeps == [0.0]


def test_aretry_answer(sleeps: list[float]) -> None:
    """This function checks that the async loops ask retry_answer too, within max_retries."""
    policy = http.RetryPolicy(max_retries=1)
    session: Any = _AsyncMethodSession(
        [_BodyResp(200, THROTTLED), _BodyResp(200, THROTTLED)]
    )
    resp = asyncio.run(
        http.arequest_with_retries(
            session, "POST", "u", policy=policy, retry_answer=_throttled_in_body
        )
    )
    assert resp.json() == THROTTLED  # retries used up: returned as is
    assert sleeps == [7.0]
    get: Any = _AsyncSession([_BodyResp(200, THROTTLED), _BodyResp(200, {})])
    done = asyncio.run(
        http.aget_with_retries(get, "u", retry_answer=_throttled_in_body)
    )
    assert done.json() == {}


def _blocked(resp: Any, attempt: int) -> http.AnswerRetry | None:
    """
    This function retries a 429 after a 60-second block, starting the attempt count afresh.

    Args:
        resp (Any): The answer.
        attempt (int): The attempt that got it.

    Returns:
        http.AnswerRetry | None: The retry for a 429, else ``None``.
    """
    del attempt  # the same block whatever the attempt
    return http.AnswerRetry(60.0, restart=True) if resp.status_code == 429 else None


#: Five status and transport retries, and three answer retries of their own.
APART = http.RetryPolicy(max_retries=4, answer_retries=3, jitter=False)


def test_answer_retry_is_public() -> None:
    """This function checks that AnswerRetry is exported and frozen and that RetryEvent.kind is left out of ==."""
    assert {"AnswerRetry", "RetryKind"} <= set(http.__all__)
    retry = http.AnswerRetry(2.0)
    assert not retry.restart
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(retry, "wait", 3.0)  # ruff: ignore[set-attr-with-constant] - assigning the frozen field directly fails type checking
    event = http.RetryEvent("GET", "x", 1.0, 2, 5, "HTTP 200", 200, kind="answer")
    assert event == http.RetryEvent("GET", "x", 1.0, 2, 5, "HTTP 200", 200)
    assert http.RetryEvent("GET", "x", 1.0, 2, 5, "HTTP 503").kind == "status"
    assert http.RetryPolicy().answer_retries is None


def test_answer_retry_restarts_the_count(sleeps: list[float]) -> None:
    """This function checks that a restart gives the 503s after a 429 the whole of max_retries again."""
    events: list[http.RetryEvent] = []
    attempts: list[int] = []
    script = [_Resp(429), *[_Resp(503)] * 4, _Resp(200)]
    resp = http.get_with_retries(
        cast("Any", _Session(script)),
        "u",
        policy=APART,
        retry_answer=_blocked,
        on_retry=events.append,
        before_attempt=attempts.append,
    )
    assert resp.status_code == 200
    assert sleeps == [60.0, 1.0, 2.0, 4.0, 8.0]  # the backoff starts again too
    assert attempts == [1, 1, 2, 3, 4, 5]
    assert [(e.kind, e.attempt, e.attempts) for e in events] == [
        ("answer", 2, 4),
        ("status", 2, 5),
        ("status", 3, 5),
        ("status", 4, 5),
        ("status", 5, 5),
    ]
    shared = http.RetryPolicy(max_retries=4, jitter=False)
    script = [_Resp(429), *[_Resp(503)] * 4, _Resp(200)]
    last = http.get_with_retries(
        cast("Any", _Session(script)),
        "u",
        policy=shared,
        retry_answer=lambda r, _: 60.0 if r.status_code == 429 else None,
    )
    assert last.status_code == 503  # 0.8: the 429 used one of the four retries


def test_answer_retry_restarts_the_transport_budget(sleeps: list[float]) -> None:
    """This function checks that two transport errors fit on each side of a restart, not without one."""
    policy = http.RetryPolicy(max_retries=2, answer_retries=3, jitter=False)
    error = requests.ConnectionError("down")
    script: list[Any] = [error, error, _Resp(429), error, error, _Resp(200)]
    resp = http.request_with_retries(
        cast("Any", _MethodSession(list(script))),
        "POST",
        "u",
        policy=policy,
        retry_answer=_blocked,
    )
    assert resp.status_code == 200
    assert sleeps == [1.0, 2.0, 60.0, 1.0, 2.0]
    sleeps.clear()
    with pytest.raises(requests.ConnectionError):
        http.request_with_retries(
            cast("Any", _MethodSession(list(script))),
            "POST",
            "u",
            policy=policy,
            retry_answer=lambda *_: http.AnswerRetry(60.0),
        )
    assert sleeps == [1.0, 2.0, 60.0]  # no restart: max_retries was used up


def test_answer_budget_runs_out(sleeps: list[float]) -> None:
    """This function checks that, once answer_retries are used, the answer goes to the status rules."""
    asked: list[int] = []

    def _hook(resp: Any, attempt: int) -> http.AnswerRetry | None:
        asked.append(attempt)
        return _blocked(resp, attempt)

    no_429 = dataclasses.replace(APART, answer_retries=2, statuses=frozenset({503}))
    resp = http.get_with_retries(
        cast("Any", _Session([_Resp(429)] * 4)), "u", policy=no_429, retry_answer=_hook
    )
    assert resp.status_code == 429  # returned for the caller to check
    assert asked == [1, 1]
    assert sleeps == [60.0, 60.0]
    events: list[http.RetryEvent] = []
    one = dataclasses.replace(APART, answer_retries=1)
    done = http.get_with_retries(
        cast("Any", _Session([_Resp(429), _Resp(429, "5"), _Resp(200)])),
        "u",
        policy=one,
        retry_answer=_blocked,
        on_retry=events.append,
    )
    assert done.status_code == 200
    assert [(e.kind, e.wait) for e in events] == [("answer", 60.0), ("status", 5.0)]
    for none in (0, -1):
        asked.clear()
        http.get_with_retries(
            cast("Any", _Session([_Resp(200)])),
            "u",
            policy=dataclasses.replace(APART, answer_retries=none),
            retry_answer=_hook,
        )
        assert asked == []


def test_shared_budget_bounds_restarts(sleeps: list[float]) -> None:
    """This function checks that, without answer_retries, restarts stop after max_retries answer retries."""
    session: Any = _Session([_BodyResp(200, THROTTLED)] * 4)
    resp = http.get_with_retries(
        session,
        "u",
        policy=http.RetryPolicy(max_retries=2),
        retry_answer=lambda *_: http.AnswerRetry(7.0, restart=True),
    )
    assert resp.json() == THROTTLED
    assert len(session.calls) == 3
    assert sleeps == [7.0, 7.0]
    events: list[http.RetryEvent] = []
    same: Any = _Session([_BodyResp(200, THROTTLED), _BodyResp(200, {})])
    http.get_with_retries(
        same,
        "u",
        retry_answer=lambda r, _: http.AnswerRetry(-1.0) if r.json() else None,
        on_retry=events.append,
    )
    assert events == [http.RetryEvent("GET", "u", 0.0, 2, 5, "HTTP 200", 200)]


def test_aanswer_retry_restarts_the_count(sleeps: list[float]) -> None:
    """This function checks that the async loops keep the answer budget and restart the same way."""
    events: list[http.RetryEvent] = []
    script = [_Resp(429), *[_Resp(503)] * 4, _Resp(200)]
    resp = asyncio.run(
        http.aget_with_retries(
            cast("Any", _AsyncSession(script)),
            "u",
            policy=APART,
            retry_answer=_blocked,
            on_retry=events.append,
        )
    )
    assert resp.status_code == 200
    assert sleeps == [60.0, 1.0, 2.0, 4.0, 8.0]
    assert [e.kind for e in events] == ["answer", *["status"] * 4]
    sleeps.clear()
    error = httpx.ConnectError("down")
    policy = http.RetryPolicy(max_retries=2, answer_retries=3, jitter=False)
    script2: list[Any] = [error, error, _Resp(429), error, error, _Resp(200)]
    done = asyncio.run(
        http.arequest_with_retries(
            cast("Any", _AsyncMethodSession(script2)),
            "PUT",
            "u",
            policy=policy,
            retry_answer=_blocked,
            on_retry=events.append,
        )
    )
    assert done.status_code == 200
    assert sleeps == [1.0, 2.0, 60.0, 1.0, 2.0]
    assert [e.kind for e in events[5:]] == ["transport", "transport", "answer"] + [
        "transport"
    ] * 2


def test_throttled_retry_follows_growth_and_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that ThrottledRetry grows the backoff by growth and honours the floor."""
    monkeypatch.setattr(http, "_jitter", lambda: 1.0)
    policy = http.RetryPolicy(growth=3.0, retry_after_floor=True)
    retry = http.ThrottledRetry.from_policy(policy)
    once = retry.increment("GET", "/x", response=_u3(500))
    twice = once.increment("GET", "/x", response=_u3(500))
    thrice = twice.increment("GET", "/x", response=_u3(500))
    assert (once.get_backoff_time(), twice.get_backoff_time()) == (1.0, 3.0)
    assert thrice.get_retry_after(_u3(429, Retry_After="5")) == 9.0
    assert once.get_retry_after(_u3(429, Retry_After="5")) == 5.0
    assert once.get_retry_after(_u3(429)) is None


def test_on_answer_sees_every_answer(sleeps: list[float]) -> None:
    """This function checks that on_answer gets each retried answer and the final one, before retry_answer."""
    order: list[tuple[str, int, int]] = []

    def _answer(resp: Any, attempt: int) -> None:
        order.append(("answer", resp.status_code, attempt))

    def _decide(resp: Any, attempt: int) -> float | None:
        order.append(("decide", resp.status_code, attempt))
        return None

    session: Any = _MethodSession(
        [_Resp(503), requests.ConnectionError("x"), _Resp(500), _Resp(200)]
    )
    resp = http.request_with_retries(
        session,
        "POST",
        "u",
        policy=EXACT,
        on_answer=_answer,
        retry_answer=_decide,
    )
    assert resp.status_code == 200
    assert order == [
        ("answer", 503, 1),
        ("decide", 503, 1),
        ("answer", 500, 3),
        ("decide", 500, 3),
        ("answer", 200, 4),
        ("decide", 200, 4),
    ]
    last: list[int] = []
    out_of_retries: Any = _Session([_Resp(503), _Resp(503)])
    http.get_with_retries(
        out_of_retries,
        "u",
        policy=http.RetryPolicy(max_retries=1, jitter=False),
        on_answer=lambda _, n: last.append(n),
    )
    assert last == [1, 2]  # the final answer too, though no retry is left


def test_aon_answer_sees_every_answer(sleeps: list[float]) -> None:
    """This function checks that the async loops call on_answer for every answer."""
    seen: list[tuple[int, int]] = []
    session: Any = _AsyncMethodSession([_Resp(429, "1"), _Resp(201)])
    resp = asyncio.run(
        http.arequest_with_retries(
            session,
            "POST",
            "u",
            on_answer=lambda r, n: seen.append((r.status_code, n)),
        )
    )
    assert resp.status_code == 201
    assert seen == [(429, 1), (201, 2)]
    gets: list[int] = []
    get: Any = _AsyncSession([_Resp(502), _Resp(200)])
    asyncio.run(
        http.aget_with_retries(
            get, "u", policy=EXACT, on_answer=lambda r, _: gets.append(r.status_code)
        )
    )
    assert gets == [502, 200]


def test_describe_answer_words_the_debug_line(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that describe_answer replaces the answer line, that None drops it and that the default is unchanged."""
    lg = logging.getLogger("wrapkit_http_test")
    seen: list[tuple[int, str, float]] = []

    def _size(resp: Any, label: str, seconds: float) -> str:
        seen.append((resp.status_code, label, seconds))
        return f"HTTP {resp.status_code} for {label}: 12 bytes %s"

    with caplog.at_level(logging.DEBUG, logger="wrapkit_http_test"):
        http.get_with_retries(
            cast("Any", _Session([_Resp(200)])), "u", logger=lg, label="plain"
        )
        http.request_with_retries(
            cast("Any", _MethodSession([_Resp(503), _Resp(200)])),
            "POST",
            "u",
            policy=EXACT,
            logger=lg,
            label="sized",
            describe_answer=_size,
        )
        http.get_with_retries(
            cast("Any", _Session([_Resp(200)])),
            "u",
            logger=lg,
            label="quiet",
            describe_answer=lambda *_: None,
        )
    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert [r.name for r in debug] == ["wrapkit_http_test"] * 3
    assert re.fullmatch(r"HTTP 200 for plain in \d+\.\d\ds", debug[0].getMessage())
    assert [r.getMessage() for r in debug[1:]] == [
        "HTTP 503 for sized: 12 bytes %s",
        "HTTP 200 for sized: 12 bytes %s",
    ]
    assert [(s, label) for s, label, _ in seen] == [(503, "sized"), (200, "sized")]
    assert all(isinstance(t, float) and t >= 0 for *_, t in seen)
    assert "quiet" not in caplog.text
    http.get_with_retries(
        cast("Any", _Session([_Resp(200)])), "u", describe_answer=_size
    )
    assert len(seen) == 2  # no logger, no line to word


def test_adescribe_answer(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the async loops word the answer line through describe_answer too."""
    lg = logging.getLogger("wrapkit_ahttp_test")
    with caplog.at_level(logging.DEBUG, logger="wrapkit_ahttp_test"):
        asyncio.run(
            http.aget_with_retries(
                cast("Any", _AsyncSession([_Resp(204)])),
                "u",
                logger=lg,
                label="a",
                describe_answer=lambda r, label, _: f"{label} answered {r.status_code}",
            )
        )
        asyncio.run(
            http.arequest_with_retries(
                cast("Any", _AsyncMethodSession([_Resp(204)])),
                "DELETE",
                "u",
                logger=lg,
                label="b",
                describe_answer=lambda *_: None,
            )
        )
    assert caplog.messages == ["a answered 204"]


def test_ledger_is_read_back_from_disk(tmp_path: Any) -> None:
    """This function checks that a ledger file written earlier is loaded with its recent times."""
    path = tmp_path / "ledger.json"
    now = time.time()
    path.write_text(f"[{now - 90000.0}, {now - 10.0}, {now - 5.0}]", encoding="utf-8")
    ledger = http._DayLedger(2, path)
    assert ledger.times == [now - 10.0, now - 5.0]  # the day-old one is dropped
    with pytest.raises(http.QuotaExhausted):
        ledger.check()


# --------------------------------------------------------------------------- #
# 0.8: overridable waits, on_give_up, before_attempt, certificate retries
# --------------------------------------------------------------------------- #


class LinearPolicy(http.RetryPolicy):
    """This class waits backoff * attempt, a shape growth cannot give."""

    def wait(
        self, attempt: int, status: int | None = None, retry_after: str | None = None
    ) -> float:
        """
        This method returns a linear backoff, or the server's Retry-After.

        Args:
            attempt (int): The attempt that failed.
            status (int | None): Its status.
            retry_after (str | None): Its Retry-After header.

        Returns:
            float: Seconds to wait.
        """
        seconds = self.retry_after(status, retry_after)
        if seconds is not None:
            return min(seconds, self.max_retry_after)
        return min(self.backoff * attempt, self.max_wait)


def test_wait_can_be_overridden(sleeps: list[float]) -> None:
    """This function checks that the retry loops get every wait from policy.wait, sync and async."""
    policy = LinearPolicy(backoff=2.0)
    session: Any = _Session(
        [_Resp(500), requests.Timeout("t"), _Resp(503), _Resp(429, "7"), _Resp(200)]
    )
    assert (
        http.request_with_retries(session, "GET", "u", policy=policy).status_code == 200
    )
    assert sleeps == [2.0, 4.0, 6.0, 7.0]
    sleeps.clear()
    asession: Any = _AsyncSession([_Resp(502), _Resp(502), _Resp(200)])
    asyncio.run(http.aget_with_retries(asession, "u", policy=policy))
    assert sleeps == [2.0, 4.0]


def test_on_give_up_replaces_the_warning(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that on_give_up gets the header, its seconds and the limit, instead of the line."""
    events: list[http.GiveUpEvent] = []
    lg = logging.getLogger("wrapkit_http_test")
    session: Any = _Session([_Resp(429, "300 sec"), _Resp(200)])
    with caplog.at_level(logging.WARNING, logger="wrapkit_http_test"):
        resp = http.get_with_retries(
            session, "u", logger=lg, label="x", on_give_up=events.append
        )
    assert resp.status_code == 429
    assert events == [http.GiveUpEvent("x", "300 sec", 300.0, 120.0)]
    assert not caplog.text
    defaulted = http.RetryPolicy(default_retry_after=600.0)
    bare: Any = _MethodSession([_Resp(503)])
    http.request_with_retries(
        bare, "POST", "u", policy=defaulted, on_give_up=events.append
    )
    assert events[1] == http.GiveUpEvent("u", None, 600.0, 120.0)
    asession: Any = _AsyncMethodSession([_Resp(429, "121")])
    asyncio.run(
        http.arequest_with_retries(asession, "PUT", "u", on_give_up=events.append)
    )
    aget: Any = _AsyncSession([_Resp(503, "500")])
    asyncio.run(http.aget_with_retries(aget, "u", on_give_up=events.append))
    assert [e.seconds for e in events[2:]] == [121.0, 500.0]
    assert sleeps == []
    assert "GiveUpEvent" in http.__all__


def test_on_give_up_on_the_last_attempt(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that, when asked for, the last attempt's long Retry-After reaches on_give_up, marked last."""
    events: list[http.GiveUpEvent] = []
    lg = logging.getLogger("wrapkit_http_test")
    one = http.RetryPolicy(max_retries=1, jitter=False)
    with caplog.at_level(logging.WARNING, logger="wrapkit_http_test"):
        resp = http.get_with_retries(
            cast("Any", _Session([_Resp(503), _Resp(429, "300")])),
            "u",
            policy=one,
            logger=lg,
            label="x",
            on_give_up=events.append,
            give_up_on_last=True,
        )
        http.get_with_retries(
            cast("Any", _Session([_Resp(503), _Resp(429, "300")])),
            "u",
            policy=one,
            logger=lg,
            label="unasked",
            on_give_up=events.append,
        )
        http.get_with_retries(
            cast("Any", _Session([_Resp(429, "300")])),
            "u",
            policy=http.RetryPolicy(max_retries=0),
            logger=lg,
            label="quiet",
        )
        http.get_with_retries(
            cast("Any", _Session([_Resp(503), _Resp(503)])),
            "u",
            policy=one,
            logger=lg,
            label="short",
            on_give_up=events.append,
            give_up_on_last=True,
        )
    assert resp.status_code == 429
    assert events == [http.GiveUpEvent("x", "300", 300.0, 120.0, last=True)]
    assert caplog.messages == [
        "Retrying GET x in 1.0s (attempt 2/2): HTTP 503",
        "Retrying GET unasked in 1.0s (attempt 2/2): HTTP 503",
        "Retrying GET short in 1.0s (attempt 2/2): HTTP 503",
    ]
    assert not http.GiveUpEvent("x", None, None, 120.0).last
    asession: Any = _AsyncMethodSession([_Resp(503, "500")])
    asyncio.run(
        http.arequest_with_retries(
            asession,
            "PUT",
            "u",
            policy=http.RetryPolicy(max_retries=0),
            on_give_up=events.append,
            give_up_on_last=True,
        )
    )
    assert events[1] == http.GiveUpEvent("u", "500", 500.0, 120.0, last=True)


def test_before_attempt_runs_after_the_throttle(sleeps: list[float]) -> None:
    """This function checks that before_attempt gets each attempt number after the throttle wait."""
    order: list[str] = []
    throttle = http.Throttle(None)
    throttle.wait = lambda: order.append("throttle")  # type: ignore[method-assign]
    session: Any = _MethodSession(
        [_Resp(503), requests.ConnectionError("x"), _Resp(200)]
    )
    session_get = session.get

    def _get(url: str, **kwargs: Any) -> Any:
        order.append("send")
        return session_get(url, **kwargs)

    session.get = _get
    http.request_with_retries(
        session,
        "GET",
        "u",
        policy=EXACT,
        throttle=throttle,
        before_attempt=lambda n: order.append(f"attempt {n}"),
    )
    assert order == [
        step for n in (1, 2, 3) for step in ("throttle", f"attempt {n}", "send")
    ]
    seen: list[int] = []
    get: Any = _Session([_Resp(200)])
    http.get_with_retries(get, "u", before_attempt=seen.append)
    asession: Any = _AsyncMethodSession([_Resp(500), _Resp(200)])
    asyncio.run(
        http.arequest_with_retries(
            asession, "POST", "u", policy=EXACT, before_attempt=seen.append
        )
    )
    aget: Any = _AsyncSession([_Resp(200)])
    asyncio.run(http.aget_with_retries(aget, "u", before_attempt=seen.append))
    assert seen == [1, 1, 2, 1]


def test_certificate_errors_can_be_retried(sleeps: list[float]) -> None:
    """This function checks that retry_certificate_errors lifts the veto, sync, async and in urllib3."""
    import ssl  # For the certificate error set as the httpx error's cause

    policy = http.RetryPolicy(retry_certificate_errors=True, jitter=False)
    session: Any = _Session([_cert_failure_requests(), _Resp(200)])
    assert http.get_with_retries(session, "u", policy=policy).status_code == 200
    error = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    asession: Any = _AsyncMethodSession([error, _Resp(200)])
    resp = asyncio.run(http.arequest_with_retries(asession, "POST", "u", policy=policy))
    assert resp.status_code == 200
    assert sleeps == [1.0, 1.0]
    still: Any = _Session([_cert_failure_requests()])
    narrow = http.RetryPolicy(
        retry_certificate_errors=True, transport_errors=(requests.Timeout,)
    )
    with pytest.raises(requests.exceptions.SSLError):
        http.get_with_retries(still, "u", policy=narrow)  # not in transport_errors
    retry = http.ThrottledRetry.from_policy(policy)
    assert retry.increment("GET", "/x", error=_cert_failure_requests()).total == 3
    with pytest.raises(requests.exceptions.SSLError):
        http.ThrottledRetry.from_policy().increment(
            "GET", "/x", error=_cert_failure_requests()
        )


class _Guard:
    """This class is a context manager, sync and async, that records when it is held."""

    def __init__(self, order: list[str]) -> None:
        """
        This method starts released.

        Args:
            order (list[str]): Receives "enter" and "exit".
        """
        self.order = order
        self.held = False

    def __call__(self) -> _Guard:
        """
        This method returns the guard itself, as a guard factory would.

        Returns:
            _Guard: This guard.
        """
        return self

    def __enter__(self) -> None:
        """This method takes the guard."""
        self.held = True
        self.order.append("enter")

    def __exit__(self, *exc: object) -> None:
        """
        This method releases the guard.

        Args:
            *exc (object): The exception, if any.
        """
        self.held = False
        self.order.append("exit")

    async def __aenter__(self) -> None:
        """This method takes the guard."""
        self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        """
        This method releases the guard.

        Args:
            *exc (object): The exception, if any.
        """
        self.__exit__(*exc)


def test_attempt_guard_is_held_only_around_the_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that the guard is held while sending and released through the back-off."""
    order: list[str] = []
    guard = _Guard(order)
    monkeypatch.setattr(
        time, "sleep", lambda _: order.append(f"sleep held={guard.held}")
    )
    throttle = http.Throttle(None)
    throttle.wait = lambda: order.append(f"throttle held={guard.held}")  # type: ignore[method-assign]
    session: Any = _Session([_Resp(503), requests.ConnectionError("x"), _Resp(200)])
    session_get = session.get

    def _get(url: str, **kwargs: Any) -> Any:
        order.append(f"send held={guard.held}")
        return session_get(url, **kwargs)

    session.get = _get
    http.get_with_retries(
        session, "u", policy=EXACT, throttle=throttle, attempt_guard=guard
    )
    attempt = ["throttle held=False", "enter", "send held=True", "exit"]
    assert order == [
        *attempt,
        "sleep held=False",
        *attempt,
        "sleep held=False",
        *attempt,
    ]
    plain: Any = _MethodSession([_Resp(200)])
    order.clear()
    http.request_with_retries(plain, "POST", "u", attempt_guard=guard)
    assert order == ["enter", "exit"]


def test_async_attempt_guard_is_held_only_around_the_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that the async loops hold an async guard around each send only."""
    order: list[str] = []
    guard = _Guard(order)

    async def _asleep(seconds: float) -> None:
        order.append(f"sleep held={guard.held}")

    monkeypatch.setattr(asyncio, "sleep", _asleep)
    session: Any = _AsyncMethodSession([httpx.ReadTimeout("t"), _Resp(500), _Resp(200)])
    session_request = session.request

    async def _request(method: str, url: str, **kwargs: Any) -> Any:
        order.append(f"send held={guard.held}")
        return await session_request(method, url, **kwargs)

    session.request = _request
    asyncio.run(
        http.arequest_with_retries(
            session, "POST", "u", policy=EXACT, attempt_guard=guard
        )
    )
    attempt = ["enter", "send held=True", "exit"]
    assert order == [
        *attempt,
        "sleep held=False",
        *attempt,
        "sleep held=False",
        *attempt,
    ]
    order.clear()
    get: Any = _AsyncSession([_Resp(200)])
    asyncio.run(http.aget_with_retries(get, "u", attempt_guard=guard))
    assert order == ["enter", "exit"]
