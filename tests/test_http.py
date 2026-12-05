"""Tests for :mod:`wrapkit.http` (no network: sessions are fakes)."""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from typing import Any, cast

import httpx
import pytest
import requests

from wrapkit import http


class _Resp:
    """A minimal stand-in for a requests or httpx response."""

    def __init__(self, status: int, retry_after: str | None = None) -> None:
        """
        Build the response.

        Args:
            status (int): HTTP status.
            retry_after (str | None): ``Retry-After`` header value.
        """
        self.status_code = status
        self.headers = {"Retry-After": retry_after} if retry_after else {}


class _Session:
    """Replays a script of responses and exceptions."""

    def __init__(self, script: list[Any]) -> None:
        """
        Keep the script.

        Args:
            script (list[Any]): Responses to return or exceptions to raise.
        """
        self.script = script
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> Any:
        """
        Return or raise the next scripted item.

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
    """Async twin of :class:`_Session`."""

    async def get(self, url: str, **kwargs: Any) -> Any:
        """
        Return or raise the next scripted item.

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
    Record sleeps (sync and async) instead of sleeping.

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
    """Waits double from the backoff and stop at the cap."""
    assert [EXACT.wait(a) for a in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 8.0]
    assert EXACT.wait(10) == 30.0


def test_wait_retry_after() -> None:
    """A numeric Retry-After on 429/503 wins in full up to its own cap."""
    assert EXACT.wait(1, 429, "5") == 5.0
    assert EXACT.wait(1, 503, "60") == 60.0  # not cut to max_wait (30)
    assert EXACT.wait(1, 503, "120") == 120.0
    assert EXACT.wait(1, 503, "600") == 120.0
    assert EXACT.wait(1, 429, "-3") == 1.0
    assert EXACT.wait(2, 429, "Wed, 21 Oct 2015 07:28:00 GMT") == 2.0
    assert EXACT.wait(1, 429, "nan") == 1.0
    assert EXACT.wait(1, 500, "5") == 1.0


def test_wait_jitter_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """Jitter multiplies the backoff."""
    monkeypatch.setattr(http, "_jitter", lambda: 1.2)
    assert http.RetryPolicy().wait(2) == pytest.approx(2.4)
    assert 0.8 <= http._jitter() <= 1.2


def test_get_retries_status_then_succeeds(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """A 503 is retried, logged with the label only, then the 200 returned."""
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
    """When retries run out, the last response is returned as is."""
    policy = http.RetryPolicy(max_retries=1, jitter=False)
    session: Any = _Session([_Resp(500), _Resp(502)])
    resp = http.get_with_retries(session, "u", policy=policy)
    assert resp.status_code == 502
    assert sleeps == [1.0]


def test_get_non_retry_status_returns_at_once(sleeps: list[float]) -> None:
    """A 404 is not retried."""
    session: Any = _Session([_Resp(404)])
    assert http.get_with_retries(session, "u").status_code == 404
    assert sleeps == []


def test_get_retries_transport_error(sleeps: list[float]) -> None:
    """A connection error is retried; the default policy jitters the wait."""
    session: Any = _Session([requests.ConnectionError("down"), _Resp(200)])
    assert http.get_with_retries(session, "u").status_code == 200
    assert len(sleeps) == 1
    assert 0.8 <= sleeps[0] <= 1.2


def test_get_raises_unretryable_error(sleeps: list[float]) -> None:
    """An invalid URL fails at once."""
    session: Any = _Session([requests.exceptions.InvalidURL("bad")])
    with pytest.raises(requests.exceptions.InvalidURL):
        http.get_with_retries(session, "u")
    assert sleeps == []


def test_get_raises_after_retries(sleeps: list[float]) -> None:
    """A persistent timeout is raised once retries are used up."""
    policy = http.RetryPolicy(max_retries=2, jitter=False)
    session: Any = _Session([requests.Timeout("t")] * 3)
    with pytest.raises(requests.Timeout):
        http.get_with_retries(session, "u", policy=policy)
    assert sleeps == [1.0, 2.0]


def test_get_waits_on_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    """The throttle runs before every attempt."""
    calls: list[str] = []
    throttle = http.Throttle(None)
    monkeypatch.setattr(throttle, "wait", lambda: calls.append("wait"))
    session: Any = _Session([_Resp(200)])
    http.get_with_retries(session, "u", throttle=throttle)
    assert calls == ["wait"]


def test_throttle_spaces_requests(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first request never waits; a close second sleeps the shortfall."""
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
    """No rate means no sleeps."""
    throttle = http.Throttle(None)
    throttle.wait()
    throttle.wait()
    assert sleeps == []


def test_async_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    """The async throttle sleeps the shortfall without blocking."""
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
    """The async loop retries a 429 and a network error, then returns."""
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
    """Unretryable and persistent async errors are raised."""
    bad: Any = _AsyncSession([httpx.UnsupportedProtocol("no")])
    with pytest.raises(httpx.UnsupportedProtocol):
        asyncio.run(http.aget_with_retries(bad, "u"))
    policy = http.RetryPolicy(max_retries=1, jitter=False)
    down: Any = _AsyncSession([httpx.ReadTimeout("t"), httpx.ReadTimeout("t")])
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(http.aget_with_retries(down, "u", policy=policy))
    assert sleeps == [1.0]


def test_aget_last_status(sleeps: list[float]) -> None:
    """With retries off the first bad answer comes back."""
    policy = http.RetryPolicy(max_retries=0)
    session: Any = _AsyncSession([_Resp(503)])
    resp = asyncio.run(http.aget_with_retries(session, "u", policy=policy))
    assert resp.status_code == 503
    assert sleeps == []


def test_user_agent() -> None:
    """The User-Agent follows the browser-like pattern."""
    assert http.user_agent("x-wrapper", "1.0", "https://x.org/") == (
        "Mozilla/5.0 (compatible; x-wrapper/1.0; +https://x.org/)"
    )


def _cert_failure_requests() -> requests.exceptions.SSLError:
    """
    Build the error chain requests raises for a failed certificate check.

    Returns:
        requests.exceptions.SSLError: SSLError(MaxRetryError(reason=SSLError(...))).
    """
    import ssl

    from urllib3.exceptions import MaxRetryError
    from urllib3.exceptions import SSLError as Urllib3SSLError

    verify = ssl.SSLCertVerificationError(1, "certificate verify failed")
    reason = Urllib3SSLError(verify)
    return requests.exceptions.SSLError(MaxRetryError(cast("Any", None), "/x", reason))


def test_get_does_not_retry_certificate_failure(sleeps: list[float]) -> None:
    """A failed certificate check fails at once; other SSL errors are retried."""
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
    """An httpx error keeps the certificate error as its cause; no retry."""
    import ssl

    error = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    session: Any = _AsyncSession([error])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(http.aget_with_retries(session, "u"))
    assert sleeps == []


def test_async_throttle_serves_several_event_loops() -> None:
    """A throttle reused under a second asyncio.run() still queues callers."""
    throttle = http.AsyncThrottle(1000.0)

    async def _burst() -> None:
        await asyncio.gather(*(throttle.await_turn() for _ in range(3)))

    asyncio.run(_burst())
    asyncio.run(_burst())


def test_get_gives_up_on_long_retry_after(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """A Retry-After beyond max_retry_after returns the answer, no early retry."""
    session: Any = _Session([_Resp(429, "3600"), _Resp(200)])
    lg = logging.getLogger("wrapkit_http_test")
    with caplog.at_level(logging.WARNING, logger="wrapkit_http_test"):
        resp = http.get_with_retries(session, "u", logger=lg, label="lbl")
    assert resp.status_code == 429
    assert sleeps == []
    assert len(session.calls) == 1
    assert "lbl: server asks to retry after 3600s" in caplog.text


def test_get_waits_out_retry_after_above_max_wait(sleeps: list[float]) -> None:
    """A 60 s Retry-After is waited in full, not cut to max_wait."""
    session: Any = _Session([_Resp(429, "60"), _Resp(200)])
    assert http.get_with_retries(session, "u").status_code == 200
    assert sleeps == [60.0]


def test_aget_gives_up_on_long_retry_after(sleeps: list[float]) -> None:
    """The async twin also returns at once on a too-long Retry-After."""
    client: Any = _AsyncSession([_Resp(503, "500"), _Resp(200)])
    resp = asyncio.run(http.aget_with_retries(client, "u"))
    assert resp.status_code == 503
    assert sleeps == []


def test_retry_after_helpers() -> None:
    """retry_after parses only applicable numeric values; gives_up compares."""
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
    Fake monotonic and wall clocks that sleeps advance.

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
    """Spacing comes from the strictest of second, minute and hour limits."""
    assert http.RateLimit(requests_per_second=2.0).interval == 0.5
    assert http.RateLimit(per_minute=30).interval == 2.0
    assert http.RateLimit(requests_per_second=5, per_hour=1000).interval == 3.6
    assert http.RateLimit(per_day=25).interval == 0.0
    assert http.RateLimit().describe() == "no limit"
    text = http.RateLimit(per_minute=30, per_day=25, source="https://x").describe()
    assert text == "1 request every 2 s; 25 per day (https://x)"


@pytest.mark.parametrize("field", ["requests_per_second", "per_minute", "per_day"])
def test_rate_limit_rejects_non_positive(field: str) -> None:
    """A zero or negative limit is a mistake."""
    with pytest.raises(ValueError, match=field):
        http.RateLimit(**cast("dict[str, Any]", {field: 0}))


def test_throttle_refuses_faster_than_limit(clock: dict[str, Any]) -> None:
    """Asking for more than the provider allows raises; slower is fine."""
    limit = http.RateLimit(requests_per_second=1.0, source="docs")
    with pytest.raises(http.RateLimitError, match="exceeds the provider's limit"):
        http.Throttle(2.0, limit=limit)
    assert http.Throttle(0.5, limit=limit).interval == 2.0
    assert http.Throttle(1.0, limit=limit).interval == 1.0


def test_throttle_limit_cannot_be_disabled(clock: dict[str, Any]) -> None:
    """With a limit, None or 0 means "the limit's rate", never "no throttle"."""
    limit = http.RateLimit(per_minute=60)
    for rate in (None, 0):
        throttle = http.Throttle(rate, limit=limit)
        throttle.wait()
        throttle.wait()
    assert clock["sleeps"] == [1.0, 1.0]


def test_throttles_with_one_key_share_the_budget(clock: dict[str, Any]) -> None:
    """Two clients of one provider never send faster than the limit together."""
    limit = http.RateLimit(requests_per_second=1.0)
    first = http.Throttle(limit=limit, key="host")
    second = http.Throttle(limit=limit, key="host")
    other = http.Throttle(limit=limit, key="other-host")
    first.wait()
    second.wait()
    other.wait()
    assert clock["sleeps"] == [1.0]


def test_daily_quota_raises_and_persists(clock: dict[str, Any], tmp_path: Any) -> None:
    """The quota raises before sending, survives a restart, and rolls over."""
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
    """Without a key the count is kept in memory only."""
    throttle = http.Throttle(limit=http.RateLimit(per_day=1))
    throttle.wait()
    with pytest.raises(http.QuotaExhausted):
        throttle.wait()


def test_unreadable_ledger_starts_afresh(clock: dict[str, Any], tmp_path: Any) -> None:
    """A corrupt ledger file is ignored rather than blocking requests."""
    (tmp_path / "k.json").write_text("not json", encoding="utf-8")
    throttle = http.Throttle(
        limit=http.RateLimit(per_day=1), key="k", ledger_dir=tmp_path
    )
    throttle.wait()


def test_ledger_default_dir_and_safe_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default ledger lives under ~/.cache/wrapkit; keys are sanitised."""
    path = http._ledger_path("api.x.org/v1", None)
    assert path is not None
    assert path.parent.parts[-3:] == (".cache", "wrapkit", "rate_limits")
    assert path.name == "api.x.org_v1.json"
    assert http._ledger_path(None, None) is None


def test_async_throttle_enforces_limit_and_quota(clock: dict[str, Any]) -> None:
    """The async twin keeps the spacing and the daily quota."""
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
    """A per-day limit alone counts requests but never spaces them."""
    throttle = http.Throttle(limit=http.RateLimit(per_day=5))
    throttle.wait()
    throttle.wait()
    assert clock["sleeps"] == []


def test_async_throttles_with_one_key_queue_together(clock: dict[str, Any]) -> None:
    """Two AsyncThrottles of one key in one loop never send at the same instant."""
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
    """Two clients of one key count against one quota; the stricter one wins."""
    first = http.Throttle(limit=http.RateLimit(per_day=3), key="q", ledger_dir=tmp_path)
    second = http.Throttle(
        limit=http.RateLimit(per_day=2), key="q", ledger_dir=tmp_path
    )
    first.wait()
    second.wait()
    with pytest.raises(http.QuotaExhausted, match="quota of 2"):
        first.wait()
