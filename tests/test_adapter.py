"""
This module tests retries inside a urllib3 adapter: ``retries="adapter"`` and its helpers.

Requests go to a local server (``wrapkit_http_server``) and every wait lands
on the fake clock of ``wrapkit_sleeps``, urllib3's own included, so the
waits asserted are exact. The urllib3 rules the tests rely on were checked
against urllib3's ``Retry``: no wait before the first retry, then
``backoff_factor * 2 ** (n - 1)`` (urllib3 skips the sleep of 0, so the
first wait leaves no entry); ``Retry-After`` in whole seconds or as an HTTP
date on any retried answer, up to ``retry_after_max`` (6 hours by default),
and anything else in it fails the request; ``RetryError`` from ``requests``
when retries run out with ``raise_on_status``.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import asyncio  # For running the async client check
import email.utils  # For the HTTP date given as Retry-After
from typing import (
    TYPE_CHECKING,  # For imports needed only by the type checker
    Any,  # For loosely typed settings and stubs
    ClassVar,  # For the client class settings
    cast,  # For passing stubs and bad values on purpose
    override,  # For the client hooks the test classes override
)

import httpx  # For the httpx client given to an async client
import pytest  # For fixtures, log capture and raises()
import requests  # For sessions, responses and requests' RetryError
from requests.adapters import (
    HTTPAdapter,  # For mounting a caller's own retry on a session
    Retry,  # For the caller's own urllib3 retry and its defaults
)

from wrapkit import http  # For adapter_session() and gate_session()
from wrapkit.client import (
    AsyncBaseClient,  # For checking that async clients refuse adapter mode
    BaseClient,  # For the adapter-mode client classes under test
)
from wrapkit.http import (
    RateLimit,  # For the client's published limit
    RedirectGate,  # For finding the redirect gates on a session
    RetryPolicy,  # For the retry rules
    Throttle,  # For the throttles the retries wait on
    ThrottledRetry,  # For the urllib3 retry under test
)
from wrapkit.testing import ScriptedServer  # For a second local server

if TYPE_CHECKING:
    from collections.abc import Mapping  # For the urllib3 argument and header hints

pytest_plugins = ["wrapkit.testing"]

#: urllib3 retry arguments of a typical adapter-mode wrapper.
ARGS: Mapping[str, Any] = {
    "total": 3,
    "backoff_factor": 1.0,
    "status_forcelist": (429, 500, 502, 503, 504),
    "allowed_methods": {"GET"},
}

KEY = "secret-key-123456"


@pytest.fixture(autouse=True)
def _fresh(wrapkit_fresh_throttles: None) -> None:
    """This function gives every test fresh throttle state."""


def _replies(server: ScriptedServer, *statuses: int) -> None:
    """
    This function queues empty answers with these statuses.

    Args:
        server (ScriptedServer): The server.
        *statuses (int): The statuses, in order.
    """
    for status in statuses:
        server.reply(status)


def _retry_of(session: requests.Session, url: str = "https://api.example.org/") -> Any:
    """
    This function returns the urllib3 retry of the adapter a session uses for a URL.

    Args:
        session (requests.Session): The session.
        url (str): The URL.

    Returns:
        Any: The adapter's ``max_retries``.
    """
    adapter: Any = session.get_adapter(url)
    return adapter.max_retries


def _gates(session: requests.Session) -> list[RedirectGate]:
    """
    This function returns the redirect gates among a session's response hooks.

    Args:
        session (requests.Session): The session.

    Returns:
        list[RedirectGate]: The gates.
    """
    return [h for h in session.hooks["response"] if isinstance(h, RedirectGate)]


# --------------------------------------------------------------------------- #
# wrapkit.http: ThrottledRetry.from_args, RedirectGate, gate_session
# --------------------------------------------------------------------------- #


def _guard_hook(session: requests.Session) -> object:
    """
    This function returns the response hook of the redirect guard wrapkit attaches to a session.

    Args:
        session (requests.Session): The session.

    Returns:
        object: The guard's ``requests`` hook.
    """
    return vars(session)["_wrapkit_key_guard"].requests_hook


def test_from_args_follows_urllib3_backoff(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that, on three 503s then a 200, urllib3 waits 0, 2 and 4 s (no jitter)."""
    _replies(wrapkit_http_server, 503, 503, 503, 200)
    with http.adapter_session(None, retry_args=ARGS) as session:
        resp = session.get(f"{wrapkit_http_server.url}/data")
    assert resp.status_code == 200
    assert wrapkit_sleeps == [2.0, 4.0]  # the wait of 0 is not slept
    assert len(wrapkit_http_server.requests) == 4


def test_from_args_raises_retry_error_when_retries_run_out(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a fourth 503 ends the retries with requests' RetryError."""
    _replies(wrapkit_http_server, 503)  # repeats
    with (
        http.adapter_session(None, retry_args=ARGS) as session,
        pytest.raises(requests.exceptions.RetryError),
    ):
        session.get(f"{wrapkit_http_server.url}/data")
    assert wrapkit_sleeps == [2.0, 4.0]
    assert len(wrapkit_http_server.requests) == 4


def test_from_args_reads_retry_after_as_urllib3_does(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that Retry-After is read as urllib3 reads it: seconds in full, on any retried status, a 413, HTTP dates; units fail."""
    server = wrapkit_http_server
    url = f"{server.url}/data"
    with http.adapter_session(None, retry_args=ARGS) as session:
        server.reply(503, headers={"Retry-After": "300"})
        server.reply(500, headers={"Retry-After": "7"})
        server.reply(413, headers={"Retry-After": "9"})  # not in status_forcelist
        server.reply(200)
        assert session.get(url).status_code == 200
        assert wrapkit_sleeps == [300.0, 7.0, 9.0]
        wrapkit_sleeps.clear()
        now = vars(http)["time"].time()  # the fake wall clock
        when = email.utils.formatdate(now + 300, usegmt=True)
        server.reply(429, headers={"Retry-After": when})
        server.reply(200)
        assert session.get(url).status_code == 200
        (waited,) = wrapkit_sleeps
        assert 298.0 < waited <= 300.0
        wrapkit_sleeps.clear()
        server.reply(503, headers={"Retry-After": "30 seconds"})
        with pytest.raises(requests.exceptions.InvalidHeader):
            session.get(url)
        assert wrapkit_sleeps == []


def test_from_args_ends_retries_on_a_retry_after_past_its_cap(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a Retry-After over max_retry_after (600 s by default), in seconds or as a date, is not waited out."""
    server = wrapkit_http_server
    url = f"{server.url}/data"
    now = vars(http)["time"].time()  # the fake wall clock
    later = email.utils.formatdate(now + 3600, usegmt=True)
    with http.adapter_session(None, retry_args=ARGS) as session:
        for header in ("3600", later):
            server.reply(503, headers={"Retry-After": header})
            with pytest.raises(requests.exceptions.RetryError, match="too long"):
                session.get(url)
        assert wrapkit_sleeps == []
        assert len(server.requests) == 2
    args = {**ARGS, "max_retry_after": 7200}
    with http.adapter_session(None, retry_args=args) as session:
        server.reply(503, headers={"Retry-After": "3600"})
        server.reply(200)
        assert session.get(url).status_code == 200
        assert wrapkit_sleeps == [3600.0]
    wrapkit_sleeps.clear()
    args = {**ARGS, "respect_retry_after_header": False}
    with http.adapter_session(None, retry_args=args) as session:
        server.reply(503, headers={"Retry-After": "3600"})
        server.reply(200)
        assert session.get(url).status_code == 200
        assert wrapkit_sleeps == []  # ignored: urllib3's first backoff is 0


def test_gate_session_caps_the_callers_retry_after(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a gated session ends its retries on a Retry-After past max_retry_after."""
    server = wrapkit_http_server
    session = requests.Session()
    own = Retry(total=2, status_forcelist=(503,), raise_on_status=False)
    session.mount("http://", HTTPAdapter(max_retries=own))
    http.gate_session(session, Throttle(None), max_retry_after=60)
    server.reply(503, headers={"Retry-After": "61"})
    assert session.get(f"{server.url}/data").status_code == 503
    assert wrapkit_sleeps == []
    server.reply(503, headers={"Retry-After": "60"})
    server.reply(200)
    assert session.get(f"{server.url}/data").status_code == 200
    assert wrapkit_sleeps == [60.0]
    session.close()


def test_from_args_never_retries_refused_statuses(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a refused 429 comes back at once, Retry-After or not."""
    wrapkit_http_server.reply(429, headers={"Retry-After": "5"})
    wrapkit_http_server.reply(200)
    with http.adapter_session(None, retry_args=ARGS, refused={429}) as session:
        resp = session.get(f"{wrapkit_http_server.url}/data")
    assert resp.status_code == 429
    assert wrapkit_sleeps == []
    assert len(wrapkit_http_server.requests) == 1


def test_from_args_waits_on_the_throttle_after_urllib3(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that each retry waits urllib3's backoff, then the rest of the throttle's interval."""
    throttle = Throttle(0.5, key="from-args")  # one request every 2 s
    _replies(wrapkit_http_server, 503, 503, 200)
    with http.adapter_session(throttle, retry_args=ARGS) as session:
        throttle.wait()  # the first attempt is the caller's to throttle
        assert session.get(f"{wrapkit_http_server.url}/data").status_code == 200
    # Retry 1: no backoff, 2 s for the throttle; retry 2: 2 s backoff, the
    # throttle's interval has then passed.
    assert wrapkit_sleeps == [2.0, 2.0]


def test_throttled_retry_refused_and_from_args() -> None:
    """This function checks that refused statuses are looked at first, survive new() and work with a policy too."""
    throttle = Throttle(None)
    retry = ThrottledRetry.from_args(throttle, refused=[429], total=2)
    assert retry.policy is None
    assert retry.throttle is throttle
    assert retry.refused == frozenset({429})
    assert not retry.is_retry("GET", 429, has_retry_after=True)
    assert retry.is_retry("GET", 503, has_retry_after=True)
    copy = retry.new(total=1)
    assert (copy.refused, copy.throttle, copy.total) == (frozenset({429}), throttle, 1)
    with pytest.raises(TypeError):
        ThrottledRetry.from_args(throttle, policy=RetryPolicy())
    built = ThrottledRetry.from_policy(
        RetryPolicy(), throttle, raise_on_status=True, refused={503}
    )
    assert built.raise_on_status is True
    assert not built.is_retry("GET", 503)
    assert built.is_retry("GET", 502)


def test_from_policy_and_adapter_session_defaults_unchanged() -> None:
    """This function checks that, without the new arguments, from_policy and adapter_session build what 0.8 built."""
    retry = ThrottledRetry.from_policy()
    assert retry.raise_on_status is False
    assert retry.refused == frozenset()
    assert ThrottledRetry(total=2).refused == frozenset()
    with http.adapter_session(None) as session:
        built = _retry_of(session)
        assert isinstance(built, ThrottledRetry)
        assert built.policy == RetryPolicy()
        assert built.raise_on_status is False
        assert session.hooks["response"] == []
        assert session.headers["Accept"] == "*/*"


def test_adapter_session_headers_and_redirect_gate() -> None:
    """This function checks that headers are set, that user_agent wins over theirs and that a gate needs a throttle."""
    throttle = Throttle(None)
    with http.adapter_session(
        throttle,
        retry_args=ARGS,
        headers={"Accept": "application/json", "User-Agent": "theirs"},
        user_agent="ours/1",
        throttle_redirects=True,
    ) as session:
        assert session.headers["Accept"] == "application/json"
        assert session.headers["User-Agent"] == "ours/1"
        assert [g.throttle for g in _gates(session)] == [throttle]
        retry = _retry_of(session)
        assert retry.total == 3
        assert retry.backoff_factor == 1.0
        assert retry.policy is None
    with http.adapter_session(None, throttle_redirects=True) as session:
        assert _gates(session) == []


def test_redirect_gate_waits_before_a_redirect(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a followed redirect waits on the throttle, and does not without the gate."""
    server = wrapkit_http_server
    for gated, expected in ((False, []), (True, [2.0])):
        throttle = Throttle(0.5, key=f"redirects-{gated}")  # every 2 s
        server.reply(302, headers={"Location": "/next"})
        server.reply(200, "done")
        with http.adapter_session(
            throttle, retry_args=ARGS, throttle_redirects=gated
        ) as session:
            throttle.wait()  # the first attempt, which never waits
            resp = session.get(f"{server.url}/start")
        assert resp.text == "done"
        assert wrapkit_sleeps == expected
    assert [r.path for r in server.requests] == ["/start", "/next"] * 2


def test_gate_session_keeps_the_callers_retry_settings() -> None:
    """This function checks that the caller's settings and counts survive and that the throttle and refused are set."""
    throttle = Throttle(None)
    session = requests.Session()
    own = Retry(
        total=7, backoff_factor=0.5, status_forcelist=(500,), raise_on_status=False
    )
    session.mount("https://", HTTPAdapter(max_retries=own))
    other = object()
    session.hooks["response"] = [other]
    http.gate_session(session, throttle, refused={429})
    retry = _retry_of(session)
    assert isinstance(retry, ThrottledRetry)
    assert (retry.total, retry.backoff_factor, retry.raise_on_status) == (7, 0.5, False)
    assert set(retry.status_forcelist) == {500}
    assert (retry.throttle, retry.policy, retry.refused) == (
        throttle,
        None,
        frozenset({429}),
    )
    assert retry.max_retry_after == 600.0
    assert retry.new().max_retry_after == 600.0
    assert not retry.is_retry("GET", 429, has_retry_after=True)
    assert retry.is_retry("GET", 500)
    http.gate_session(session, throttle, refused={429})
    assert len(_gates(session)) == 1
    assert session.hooks["response"][0] is other
    again = _retry_of(session)
    assert (again.total, again.backoff_factor, again.throttle) == (7, 0.5, throttle)
    http.gate_session(session, throttle, throttle_redirects=False)
    assert _gates(session) == []
    assert session.hooks["response"] == [other]
    session.close()


def test_gate_session_with_a_subclass_and_odd_sessions() -> None:
    """This function checks that a retry_class is used and that a single hook, a stub and foreign adapters are handled."""

    class _Counting(ThrottledRetry):
        """This class is a subclass to install."""

    throttle = Throttle(None)
    session = requests.Session()

    def _hook(response: requests.Response, *_: Any, **__: Any) -> None:
        """This function is a hook set on its own, not in a list."""

    session.hooks["response"] = cast("Any", _hook)
    session.adapters["odd://"] = cast("Any", object())
    http.gate_session(session, throttle, retry_class=_Counting)
    assert isinstance(_retry_of(session), _Counting)
    assert session.hooks["response"][0] is _hook
    assert len(_gates(session)) == 1
    del session.adapters["odd://"]
    session.close()
    stub = object()
    http.gate_session(cast("Any", stub), throttle)
    bare: Any = type("Bare", (), {"hooks": {}, "adapters": {}})()
    http.gate_session(bare, throttle, throttle_redirects=False)
    assert bare.hooks == {}


def test_gate_session_keeps_the_rules_of_a_wrapkit_session(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that gating a session adapter_session built only adds the throttle to its rules."""
    server = wrapkit_http_server
    policy = RetryPolicy(max_retries=1, jitter=False)
    with http.adapter_session(None, policy, refused={502}) as session:
        throttle = Throttle(None)
        http.gate_session(session, throttle, refused={429})
        retry = _retry_of(session)
        assert (retry.policy, retry.throttle) == (policy, throttle)
        assert retry.refused == frozenset({429, 502})
        server.reply(503, headers={"Retry-After": "30 seconds"})
        server.reply(503)
        assert session.get(f"{server.url}/data").status_code == 503
        server.reply(503, headers={"Retry-After": "300"})
        assert session.get(f"{server.url}/data").status_code == 503
        assert wrapkit_sleeps == [30.0]


def test_gate_session_keeps_or_sets_the_longest_wait() -> None:
    """This function checks that a wrapkit session's max_retry_after stays unless one is given, and its class too."""

    class _Counting(ThrottledRetry):
        """This class is a retry class of the session's own."""

    args = {**ARGS, "max_retry_after": 3600.0}
    with http.adapter_session(None, retry_args=args, retry_class=_Counting) as session:
        http.gate_session(session, Throttle(None))
        assert type(_retry_of(session)) is _Counting
        assert _retry_of(session).max_retry_after == 3600.0
        http.gate_session(session, Throttle(None), max_retry_after=60)
        assert _retry_of(session).max_retry_after == 60


# --------------------------------------------------------------------------- #
# wrapkit.client: the "adapter" retry mode
# --------------------------------------------------------------------------- #


def _client(server: ScriptedServer, **settings: Any) -> type[BaseClient]:
    """
    This function builds an adapter-mode client class for the local server.

    Args:
        server (ScriptedServer): The server.
        **settings (Any): Class attributes to set.

    Returns:
        type[BaseClient]: The class.
    """
    attrs: dict[str, Any] = {
        "default_base_url": server.url,
        "adapter_retry_args": ARGS,
        "key_params": ("key",),
        **settings,
    }
    return type("AdapterClient", (BaseClient,), attrs)


def test_adapter_mode_retries_inside_urllib3(
    wrapkit_http_server: ScriptedServer,
    wrapkit_sleeps: list[float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that _send sends once and that urllib3 retries with its own waits."""
    _replies(wrapkit_http_server, 503, 503, 503, 200)
    with _client(wrapkit_http_server)(retries="adapter") as client:
        assert client._policy.max_retries == 0
        resp = client._send("GET", "data")
    assert resp.status_code == 200
    assert wrapkit_sleeps == [2.0, 4.0]
    assert len(wrapkit_http_server.requests) == 4
    assert "Retrying" not in caplog.text  # wrapkit's own loop did not retry


def test_adapter_mode_retry_error_is_masked(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that, with retries used up, _send raises a RetryError without the key, from None."""
    _replies(wrapkit_http_server, 503)
    client = _client(wrapkit_http_server)(retries="adapter", api_key=KEY)
    with client, pytest.raises(requests.exceptions.RetryError) as caught:
        client._send("GET", "data", params={"key": KEY})
    assert type(caught.value) is requests.exceptions.RetryError
    assert KEY not in str(caught.value)
    assert "***" in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert wrapkit_sleeps == [2.0, 4.0]


def test_adapter_mode_retry_after_and_refused(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that Retry-After is waited in full and that a refused 429 goes to _check at once."""
    server = wrapkit_http_server
    server.reply(503, headers={"Retry-After": "300"})
    server.reply(200)
    with _client(server, refused_statuses=frozenset({429}))(
        retries="adapter"
    ) as client:
        assert client._send("GET", "data").status_code == 200
        assert wrapkit_sleeps == [300.0]
        server.reply(429, headers={"Retry-After": "1"})
        with pytest.raises(RuntimeError, match="HTTP 429"):
            client._send("GET", "data")
    assert wrapkit_sleeps == [300.0]
    assert len(server.requests) == 3


def test_adapter_mode_throttles_redirects(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that, with throttle_redirects, a redirect waits on the client's throttle."""
    server = wrapkit_http_server
    limit = RateLimit(requests_per_second=0.5)
    for gated, expected in ((True, [2.0]), (False, [])):
        server.reply(302, headers={"Location": "/next"})
        server.reply(200, "done")
        cls = _client(server, throttle_redirects=gated)
        with cls(retries="adapter", throttle=Throttle(limit=limit)) as client:
            assert client._send("GET", "start").text == "done"
        assert wrapkit_sleeps == expected
        wrapkit_sleeps.clear()


def test_default_mode_throttles_redirects(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that throttle_redirects works in the default retry mode, on the request's own throttle."""
    server = wrapkit_http_server
    limit = RateLimit(requests_per_second=0.5)
    seen: list[int] = []
    for gated, expected in ((True, [2.0]), (False, [])):
        cls = _client(server, throttle_redirects=gated)
        theirs = requests.Session()
        theirs.hooks["response"] = [
            lambda resp, *_, **__: seen.append(resp.status_code)
        ]
        for session in (None, theirs):
            server.reply(302, headers={"Location": "/next"})
            server.reply(200, "done")
            own = Throttle(limit=limit)
            with cls(session=session) as client:
                before = list(client.session.hooks["response"])
                assert client._send("GET", "start", throttle=own).text == "done"
                # Nothing is left on the session: another client may use it.
                assert client.session.hooks["response"] == before
            assert own._state.last is not None
            assert wrapkit_sleeps == expected
            wrapkit_sleeps.clear()
        theirs.close()
    assert seen == [302, 200] * 2  # the session's own hooks still run


def test_key_stays_on_its_host_when_redirects_wait(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a paced redirect within the host keeps the key header, and one to another host drops it."""
    other = ScriptedServer()
    try:
        port = other.url.rsplit(":", 1)[1]
        wrapkit_http_server.reply(302, headers={"Location": "/next"})
        wrapkit_http_server.reply(
            302, headers={"Location": f"http://localhost:{port}/"}
        )
        other.reply(200, "ok")
        cls = _client(
            wrapkit_http_server,
            throttle_redirects=True,
            key_header="X-Key",
            key_params=(),
        )
        own = Throttle(limit=RateLimit(requests_per_second=0.5))
        with cls(api_key="made-up-key-123") as client:
            assert client._send("GET", "start", throttle=own).text == "ok"
        kept = [r.headers.get("X-Key") for r in wrapkit_http_server.requests]
        assert kept == ["made-up-key-123"] * 2
        assert [r.headers.get("X-Key") for r in other.requests] == [None]
        assert wrapkit_sleeps == [2.0, 2.0]
    finally:
        other.close()


def test_default_mode_counts_only_followed_redirects(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a redirect the caller does not follow takes no slot."""
    server = wrapkit_http_server
    server.reply(302, headers={"Location": "/next"})
    cls = _client(server, throttle_redirects=True, _check=lambda *_, **__: None)
    with cls(throttle=Throttle(0.5)) as client:
        client._send("GET", "start", allow_redirects=False)
    assert wrapkit_sleeps == []
    assert len(server.requests) == 1


def test_adapter_mode_from_the_policy(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that, without adapter_retry_args, the adapter follows the retry policy."""
    server = wrapkit_http_server
    policy = RetryPolicy(max_retries=2, jitter=False)
    cls = _client(server, adapter_retry_args=None, retry_policy=policy)
    _replies(server, 503, 503, 200)
    with cls(retries="adapter") as client:
        retry = _retry_of(client.session)
        assert retry.policy == policy
        assert set(retry.allowed_methods) == set(Retry.DEFAULT_ALLOWED_METHODS)
        assert client._send("GET", "data").status_code == 200
    assert wrapkit_sleeps == [1.0, 2.0]  # the policy's waits, not urllib3's
    wrapkit_sleeps.clear()
    strict = _client(
        server,
        adapter_retry_args=None,
        retry_policy=policy,
        adapter_raise_on_status=True,
        retry_methods=frozenset({"GET", "POST"}),
    )
    _replies(server, 503)
    with strict(retries="adapter", max_retries=1) as client:
        retry = _retry_of(client.session)
        assert retry.policy.max_retries == 1
        assert set(retry.allowed_methods) == {"GET", "POST"}
        with pytest.raises(requests.exceptions.RetryError):
            client._send("POST", "data")
    assert wrapkit_sleeps == [1.0]


def test_adapter_mode_max_retries_replaces_total() -> None:
    """This function checks that the max_retries option replaces total in adapter_retry_args."""

    class _Client(BaseClient):
        """This class is an adapter-mode client with urllib3 arguments."""

        default_base_url = "https://api.example.org"
        adapter_retry_args: ClassVar[Mapping[str, Any] | None] = ARGS

    with _Client(retries="adapter", max_retries=1) as client:
        assert _retry_of(client.session).total == 1
    with _Client(retries="adapter") as client:
        assert _retry_of(client.session).total == 3
    assert ARGS["total"] == 3


def test_adapter_mode_policy_hook_keeps_its_count() -> None:
    """This function checks that a _retry_policy override still feeds the adapter its own count."""

    class _Client(BaseClient):
        """This class is a client whose retry rules are chosen per instance."""

        default_base_url = "https://api.example.org"

        @override
        def _retry_policy(self) -> RetryPolicy:
            """
            This method returns a policy of five retries.

            Returns:
                RetryPolicy: The rules.
            """
            return RetryPolicy(max_retries=5)

    with _Client(retries="adapter") as client:
        assert _retry_of(client.session).total == 5
        assert client._policy.max_retries == 0
    with _Client(retries="adapter", max_retries=2) as client:
        assert _retry_of(client.session).total == 2


def test_adapter_mode_leaves_a_callers_session_by_default() -> None:
    """This function checks that a session passed in or assigned keeps its adapters, and gets no hook but the redirect guard."""
    cls = _client_for_api(throttle_redirects=True, refused_statuses=frozenset({429}))
    given = requests.Session()
    before = _retry_of(given)
    with cls(retries="adapter", session=given) as client:
        assert _retry_of(client.session) is before
        assert given.hooks["response"] == [_guard_hook(given)]
        later = requests.Session()
        client.session = later
        assert not isinstance(_retry_of(later), ThrottledRetry)
        assert later.hooks["response"] == [_guard_hook(later)]
    given.close()
    later.close()


def test_adapter_mode_gates_a_callers_session() -> None:
    """This function checks that, with caller_session="gate", the caller's retries wait on the throttle."""
    cls = _client_for_api(
        caller_session="gate",
        throttle_redirects=True,
        refused_statuses=frozenset({429}),
    )
    given = requests.Session()
    given.mount(
        "https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=0.25))
    )
    with cls(retries="adapter", session=given) as client:
        retry = _retry_of(given)
        assert isinstance(retry, ThrottledRetry)
        assert (retry.total, retry.backoff_factor) == (6, 0.25)
        assert retry.throttle is client._throttle
        assert retry.refused == frozenset({429})
        assert len(_gates(given)) == 1
        second = cls(retries="adapter", session=given)  # gates it again
        assert len(_gates(given)) == 1
        later = requests.Session()
        client.session = later
        assert isinstance(_retry_of(later), ThrottledRetry)
        assert len(_gates(later)) == 1
        second.close()
    given.close()
    later.close()


def _client_for_api(**settings: Any) -> type[BaseClient]:
    """
    This function builds an adapter-mode client class for a made-up host.

    Args:
        **settings (Any): Class attributes to set.

    Returns:
        type[BaseClient]: The class.
    """
    attrs: dict[str, Any] = {
        "default_base_url": "https://api.example.org",
        "adapter_retry_args": ARGS,
        **settings,
    }
    return type("ApiClient", (BaseClient,), attrs)


def test_session_headers_only_on_an_owned_session() -> None:
    """This function checks that session_headers go on a session the client creates, in any retry mode."""
    headers = {"Accept": "application/json"}
    for mode in ("wrapkit", "session", "adapter"):
        cls = _client_for_api(session_headers=headers)
        with cls(retries=mode) as client:
            assert client.session.headers["Accept"] == "application/json"
        given = requests.Session()
        with cls(retries=mode, session=given) as client:
            assert client.session.headers["Accept"] == "*/*"
        given.close()

    class _Async(AsyncBaseClient):
        """This class is an async client with session headers."""

        session_headers: ClassVar[Mapping[str, str]] = headers

    async def _run() -> tuple[str, str]:
        """This function reads the header of an owned and of a given httpx client."""
        async with _Async() as owned, httpx.AsyncClient() as given:
            theirs = _Async(session=given)
            return owned.session.headers["Accept"], theirs.session.headers["Accept"]

    assert asyncio.run(_run()) == ("application/json", "*/*")


def test_adapter_mode_is_sync_only() -> None:
    """This function checks that AsyncBaseClient refuses "adapter" and that BaseClient names all three modes."""
    with pytest.raises(
        ValueError, match=r"retries must be 'wrapkit' or 'session', got 'adapter'\."
    ):
        AsyncBaseClient(retries="adapter")
    with pytest.raises(
        ValueError,
        match=r"retries must be 'wrapkit', 'session' or 'adapter', got 'urllib3'\.",
    ):
        BaseClient(retries=cast("Any", "urllib3"))


def test_adapter_throttle_hook_is_used_not_throttle_for() -> None:
    """This function checks that the adapter waits on _adapter_throttle() and that _throttle_for is not called."""
    own = Throttle(None)
    calls: list[str] = []

    class _Client(BaseClient):
        """This class overrides both throttle hooks, as wrappers with a public throttle do."""

        default_base_url = "https://api.example.org"
        adapter_retry_args: ClassVar[Mapping[str, Any] | None] = ARGS
        caller_session: ClassVar[Any] = "gate"
        throttle: Throttle

        @override
        def _throttle_for(self, path_or_url: str) -> Throttle:
            """
            This method returns a throttle set only after ``super().__init__``.

            Args:
                path_or_url (str): The request.

            Returns:
                Throttle: The public throttle.
            """
            calls.append(path_or_url)
            return self.throttle

        @override
        def _adapter_throttle(self) -> Throttle:
            """
            This method returns the throttle urllib3's retries wait on.

            Returns:
                Throttle: The test's own.
            """
            return own

    with _Client(retries="adapter") as client:
        client.throttle = own
        assert _retry_of(client.session).throttle is own
        assert calls == []
    given = requests.Session()
    with _Client(retries="adapter", session=given):
        assert _retry_of(given).throttle is own
    given.close()
    assert calls == []
    with _client_for_api()(retries="adapter") as plain:
        assert _retry_of(plain.session).throttle is plain._throttle


def test_session_mode_unchanged() -> None:
    """This function checks that retries="session" leaves the client's own session as 0.8 did."""
    with _client_for_api(throttle_redirects=True)(retries="session") as client:
        retry = _retry_of(client.session)
        assert not isinstance(retry, ThrottledRetry)
        assert retry.total == 0
        assert client.session.hooks["response"] == [_guard_hook(client.session)]
        assert client._policy.max_retries == 0
    with _client_for_api()(retries="wrapkit") as client:
        assert client._policy.max_retries == RetryPolicy().max_retries
        assert not isinstance(_retry_of(client.session), ThrottledRetry)
