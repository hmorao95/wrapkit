"""Tests for :mod:`wrapkit.client` (no network: sessions are fakes)."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

import httpx
import pytest
import requests
from requests.structures import CaseInsensitiveDict

from wrapkit import client as wk
from wrapkit import http
from wrapkit.cache import DEFAULT_CACHE_DIR
from wrapkit.log import package_logger

if TYPE_CHECKING:
    from pathlib import Path

KEY = "sekret-key-123456"
LOGGER = "wrapkit_client_test"


class ExampleError(RuntimeError):
    """The example wrapper's error."""


class Example(wk.BaseClient):
    """A wrapper client as a subclass declares it."""

    distribution = "wrapkit"
    project_url = "https://example.org/project"
    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_env: ClassVar[str | tuple[str, ...]] = "WK_TEST_KEY"
    key_params = ("api_key",)


class AsyncExample(wk.AsyncBaseClient):
    """The async twin of :class:`Example`."""

    distribution = "wrapkit"
    project_url = "https://example.org/project"
    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_env = ("WK_TEST_KEY_A", "WK_TEST_KEY_B")
    key_params = ("api_key",)


def _resp(
    status: int = 200,
    body: bytes | str = b"",
    headers: dict[str, str] | None = None,
    reason: str = "",
) -> requests.Response:
    """
    Build a ``requests`` answer.

    Args:
        status (int): HTTP status.
        body (bytes | str): The body; a str is encoded as UTF-8.
        headers (dict[str, str] | None): Headers.
        reason (str): The reason phrase.

    Returns:
        requests.Response: The answer.
    """
    resp = requests.Response()
    resp.status_code = status
    resp.headers = CaseInsensitiveDict(headers or {})
    resp.raw = io.BytesIO(body.encode() if isinstance(body, str) else body)
    resp.reason = reason
    resp.url = "https://api.example.org/v1/x"
    return resp


class _Session:
    """A ``requests.Session`` stand-in that replays a script."""

    def __init__(self, *script: Any, agent: str | None = None) -> None:
        """
        Keep the script.

        Args:
            *script (Any): Answers to return or exceptions to raise.
            agent (str | None): The session's own User-Agent; requests'
                stock one when ``None``.
        """
        self.script = list(script)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.headers = requests.utils.default_headers()
        if agent is not None:
            self.headers["User-Agent"] = agent
        self.closed = False

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        """
        Record the call, then return or raise the next scripted item.

        Args:
            method (str): The HTTP method.
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next answer.

        Raises:
            Exception: The next scripted exception.
        """
        self.calls.append((method, url, kwargs))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return cast("httpx.Response", item)

    def get(self, url: str, **kwargs: Any) -> Any:
        """
        GET through :meth:`request`.

        Args:
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next answer.
        """
        return self.request("GET", url, **kwargs)

    def close(self) -> None:
        """Record the close."""
        self.closed = True


def _session(*script: Any, agent: str | None = None) -> Any:
    """
    Build a fake session, typed loosely to stand in for ``requests.Session``.

    Args:
        *script (Any): Answers to return or exceptions to raise.
        agent (str | None): The session's own User-Agent.

    Returns:
        Any: The fake.
    """
    return _Session(*script, agent=agent)


@pytest.fixture(autouse=True)
def fresh(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """
    Isolate the throttles and environment; record sleeps instead of sleeping.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patches.

    Returns:
        list[float]: The recorded waits.
    """
    monkeypatch.setattr(http, "_SHARED", {})
    for name in ("WK_TEST_KEY", "WK_TEST_KEY_A", "WK_TEST_KEY_B"):
        monkeypatch.delenv(name, raising=False)
    waits: list[float] = []
    monkeypatch.setattr(time, "sleep", waits.append)

    async def _asleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _asleep)
    return waits


# --------------------------------------------------------------------------- #
# Key, repr, options
# --------------------------------------------------------------------------- #


def test_key_from_env_and_repr_hides_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The key comes from the environment, stripped; repr never shows it."""
    monkeypatch.setenv("WK_TEST_KEY", f"  {KEY} ")
    client = Example()
    assert client._require_key() == KEY
    assert repr(client) == "Example(api_key=set, timeout=30.0)"
    assert KEY not in repr(client)


def test_key_from_argument_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """An api_key argument is used instead of the environment."""
    monkeypatch.setenv("WK_TEST_KEY", "from-env-123456")
    assert Example(api_key=f" {KEY}\n")._require_key() == KEY


def test_empty_key_means_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """'' (or blank) is no key, and does not fall back to the environment."""
    monkeypatch.setenv("WK_TEST_KEY", KEY)
    client = Example(api_key="", timeout=5)
    assert repr(client) == "Example(api_key=unset, timeout=5)"
    with pytest.raises(
        ExampleError, match=r"No API key: pass api_key=\.\.\. or set WK_TEST_KEY\."
    ):
        client._require_key()
    monkeypatch.setenv("WK_TEST_KEY", "   ")
    assert repr(Example()) == "Example(api_key=unset, timeout=30.0)"


def test_key_from_the_first_set_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """With several variables the first non-empty one wins."""
    monkeypatch.setenv("WK_TEST_KEY_A", " ")
    monkeypatch.setenv("WK_TEST_KEY_B", KEY)
    assert AsyncExample()._require_key() == KEY


def test_required_key_and_custom_message() -> None:
    """key_required raises at construction, with the subclass's message."""

    class Strict(Example):
        """Needs a key."""

        key_required = True
        missing_key_message = "Get a key at the provider."

    with pytest.raises(ExampleError, match=r"Get a key at the provider\."):
        Strict()

    class NoEnv(Example):
        """Has no environment variable."""

        key_env = ()

    with pytest.raises(ExampleError, match=r"^No API key: pass api_key=\.\.\.\.$"):
        NoEnv()._require_key()


def test_options_are_checked() -> None:
    """Unknown options and retry modes are refused."""
    with pytest.raises(TypeError, match="unexpected option"):
        Example(**cast("Any", {"colour": "red"}))
    with pytest.raises(ValueError, match="retries must be"):
        Example(retries=cast("Any", "urllib3"))


def test_user_agent_names_the_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    """The User-Agent carries the installed version, or 0 when not installed."""
    client = Example()
    assert client.user_agent.startswith("Mozilla/5.0 (compatible; wrapkit/")
    assert client.user_agent.endswith("; +https://example.org/project)")

    class Missing(Example):
        """A distribution that is not installed."""

        distribution = "no-such-distribution-wk"

    assert "no-such-distribution-wk/0;" in Missing().user_agent


def test_url_joining() -> None:
    """Paths are joined to the base URL; full URLs are kept."""
    client = Example(base_url="https://h.example/api/")
    assert client._url("/series") == "https://h.example/api/series"
    assert client._url("series") == "https://h.example/api/series"
    assert client._url("") == "https://h.example/api/"
    assert client._url("https://other.example/x") == "https://other.example/x"

    class NoBase(Example):
        """Has no base URL."""

        default_base_url = ""

    assert NoBase()._url("x") == "x"


def test_throttle_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default throttle follows the limit and the host; a prebuilt one wins."""

    class Limited(Example):
        """Has a published limit."""

        rate_limit = http.RateLimit(requests_per_second=1.0)

    client = Limited()
    assert client._throttle.interval == 1.0
    assert client._throttle_key() == "api.example.org"
    assert client._throttle._state is http._SHARED["api.example.org"]
    assert Limited(requests_per_second=0.5)._throttle.interval == 2.0
    with pytest.raises(http.RateLimitError):
        Limited(requests_per_second=5.0)
    own = http.Throttle(None)
    assert Limited(throttle=own)._throttle_for("x") is own

    class Keyed(Limited):
        """Shares a named budget."""

        throttle_key = "budget"

    assert Keyed()._throttle_key() == "budget"


def test_max_retries_option() -> None:
    """max_retries overrides the class policy's count, keeping its subclass."""

    class Policy(http.RetryPolicy):
        """A policy subclass."""

    class Custom(Example):
        """Has its own policy."""

        retry_policy = Policy(backoff=2.0)

    client = Custom(max_retries=1)
    assert isinstance(client._policy, Policy)
    assert (client._policy.max_retries, client._policy.backoff) == (1, 2.0)
    assert Custom(retries="session")._policy.max_retries == 0


# --------------------------------------------------------------------------- #
# _send
# --------------------------------------------------------------------------- #


def test_send_logs_without_the_key(caplog: pytest.LogCaptureFixture) -> None:
    """The request line hides the key parameter; the key goes to the server."""
    session = _session(_resp(200, '{"ok": true}'))
    client = Example(session=session, api_key=KEY)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        resp = client._send(
            "get", "series", params={"code": "X", "api_key": KEY}, label="series X"
        )
    assert client._decode_json(resp, "series X") == {"ok": True}
    assert "GET series X code=X" in caplog.text
    assert KEY not in caplog.text
    method, url, kwargs = session.calls[0]
    assert (method, url) == ("GET", "https://api.example.org/v1/series")
    assert kwargs["params"] == {"code": "X", "api_key": KEY}
    assert kwargs["timeout"] == 30.0
    assert resp.encoding == "utf-8"


def test_send_posts_a_body() -> None:
    """A JSON or raw body reaches the session; absent options are not passed."""
    session = _session(_resp(201), _resp(200))
    client = Example(session=session)
    client._send("POST", "items", json={"a": 1})
    client._send("PUT", "items/1", data=b"raw", headers={"X-Test": "1"})
    assert session.calls[0][0] == "POST"
    assert session.calls[0][2]["json"] == {"a": 1}
    assert "params" not in session.calls[0][2]
    assert session.calls[1][2]["data"] == b"raw"
    assert session.calls[1][2]["headers"]["X-Test"] == "1"


def test_user_agent_on_a_caller_session() -> None:
    """A stock session gets the User-Agent; one with its own keeps it."""
    stock = _session(_resp(), _resp())
    client = Example(session=stock)
    client._send("GET", "x")
    client._send("GET", "x", headers={"User-Agent": "caller/2"})
    assert stock.calls[0][2]["headers"] == {"User-Agent": client.user_agent}
    assert stock.calls[1][2]["headers"] == {"User-Agent": "caller/2"}
    own = _session(_resp(), _resp(), agent="mine/1")
    mine = Example(session=own)
    mine._send("GET", "x")
    mine._send("GET", "x", headers={"Accept": "text/csv"})
    assert "headers" not in own.calls[0][2]
    assert own.calls[1][2]["headers"] == {"Accept": "text/csv"}
    assert mine._headers(None, b"python-requests/2") == {"User-Agent": mine.user_agent}


def test_user_agent_on_an_owned_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client's own session sends the User-Agent too."""
    client = Example()
    fake = _session(_resp())
    monkeypatch.setattr(client.session, "request", fake.request)
    client._send("GET", "x")
    assert fake.calls[0][2]["headers"]["User-Agent"] == client.user_agent


def test_send_retries_with_wrapkit(fresh: list[float]) -> None:
    """By default a 503 is retried by request_with_retries."""
    session = _session(_resp(503, headers={"Retry-After": "2"}), _resp(200))
    client = Example(session=session)
    assert client._send("GET", "x").status_code == 200
    assert fresh == [2.0]
    assert len(session.calls) == 2


def test_retries_session_makes_one_request(fresh: list[float]) -> None:
    """retries='session' leaves retrying to the session: one request only."""
    session = _session(_resp(503, b"busy"), _resp(200))
    client = Example(session=session, retries="session")
    with pytest.raises(ExampleError, match="HTTP 503 for x: busy"):
        client._send("GET", "x")
    assert len(session.calls) == 1
    assert fresh == []


def test_transport_error_masks_the_key() -> None:
    """A transport error keeps its type, loses the key and its chain."""
    error = requests.ConnectionError(f"Max retries exceeded: /x?api_key={KEY}")
    session = _session(error)
    client = Example(session=session, api_key=KEY, max_retries=0)
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x", params=[("api_key", KEY)])
    assert KEY not in str(caught.value)
    assert "api_key=***" in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_transport_error_of_an_odd_type() -> None:
    """An error type that cannot be rebuilt from a message becomes RequestException."""

    class Odd(requests.RequestException):
        """Needs two arguments."""

        def __init__(self, a: str, b: str) -> None:
            """
            Keep both.

            Args:
                a (str): First.
                b (str): Second.
            """
            super().__init__(f"{a} {b}")

    client = Example(session=_session(Odd("x", KEY)), api_key=KEY)
    with pytest.raises(requests.RequestException) as caught:
        client._send("GET", "x")
    assert type(caught.value) is requests.RequestException
    assert str(caught.value) == "x ***"


def test_error_status_raises_the_error_class() -> None:
    """_check turns a 4xx into the error class, with the key masked."""
    body = json.dumps({"error": {"message": f"bad key {KEY}"}})
    client = Example(session=_session(_resp(401, body)), api_key=KEY)
    with pytest.raises(ExampleError) as caught:
        client._send("GET", "x", label="lbl")
    assert str(caught.value) == "HTTP 401 for lbl: bad key ***"


def test_json_rejects_non_json() -> None:
    """_decode_json raises the error class for an answer that is not JSON."""
    client = Example(session=_session(_resp(200, "<html>oops</html>")))
    resp = client._send("GET", "x")
    with pytest.raises(
        ExampleError, match="Answer for x is not JSON: <html>oops</html>"
    ):
        client._decode_json(resp, "x")


def test_encoding_can_be_left_alone() -> None:
    """response_encoding = None keeps the library's encoding."""

    class Raw(Example):
        """Leaves encodings alone."""

        response_encoding = None

    resp = Raw(session=_session(_resp(200, "x")))._send("GET", "x")
    assert resp.encoding is None


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


def test_cache_is_off_by_default() -> None:
    """Without cache_dir, cache=True still sends every request."""
    session = _session(_resp(200, "1"), _resp(200, "2"))
    client = Example(session=session)
    assert client._cache is None
    assert client._send("GET", "x", cache=True).text == "1"
    assert client._send("GET", "x", cache=True).text == "2"


def test_cache_serves_get_answers(tmp_path: Path) -> None:
    """A cached GET is answered from disk; the key is left out of file names."""
    session = _session(
        _resp(200, "é", headers={"Content-Type": "text/plain"}),
        _resp(200, "fresh"),
    )
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    params = [("code", "X"), ("api_key", KEY)]
    first = client._send("GET", "x", params=params, cache=True)
    second = client._send("GET", "x", params=params, cache=True)
    assert first.text == second.text == "é"
    assert second.status_code == 200
    assert second.headers["content-type"] == "text/plain"
    assert second.url == "https://api.example.org/v1/x"
    assert len(session.calls) == 1
    assert client._send("GET", "x", params=params).text == "fresh"
    assert len(session.calls) == 2
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert KEY not in files[0].read_text(encoding="utf-8")


def test_cache_respects_ttl_and_default_dir(tmp_path: Path, home: Path) -> None:
    """cache_ttl=0 never hits; DEFAULT_CACHE_DIR resolves under the home."""
    session = _session(_resp(200, "1"), _resp(200, "2"))
    client = Example(session=session, cache_dir=tmp_path, cache_ttl=0)
    client._send("GET", "x", cache=True)
    assert client._send("GET", "x", cache=True).text == "2"
    default = Example(cache_dir=DEFAULT_CACHE_DIR)
    assert default._cache is not None
    assert default._cache.directory == home / ".cache" / LOGGER


def test_cache_ignores_foreign_entries(tmp_path: Path) -> None:
    """An entry that is not a stored answer is a miss."""
    client = Example(session=_session(_resp(200, "net")), cache_dir=tmp_path)
    assert client._cache is not None
    client._cache.put("https://api.example.org/v1/x", [], ["not", "an", "answer"])
    assert client._send("GET", "x", cache=True).text == "net"


# --------------------------------------------------------------------------- #
# Session ownership
# --------------------------------------------------------------------------- #


def test_close_only_an_owned_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """close() and the with block close the client's own session only."""
    fake = _Session()
    given = cast("Any", fake)
    client = Example(session=given)
    assert client.session is client._session is given
    with client:
        pass
    assert not fake.closed
    closed: list[bool] = []
    with Example() as owned:
        assert isinstance(owned.session, requests.Session)
        monkeypatch.setattr(owned.session, "close", lambda: closed.append(True))
    assert closed == [True]


# --------------------------------------------------------------------------- #
# error_text and is_challenge
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('{"message": "  bad\\n request "}', "bad request"),
        ('{"detail": "nope", "message": ""}', "nope"),
        ('{"error": {"message": "nested"}}', "nested"),
        ('{"errorCode": 42}', "42"),
        ('{"other": "x"}', '{"other": "x"}'),
        ("[1, 2]", "[1, 2]"),
        ("plain text", "plain text"),
        ("", "Teapot"),
    ],
)
def test_error_text(body: str, expected: str) -> None:
    """The message comes from JSON fields, else the text, else the reason."""
    assert wk.error_text(_resp(418, body, reason="Teapot")) == expected


def test_error_text_limits_and_fallbacks() -> None:
    """Long text is cut; with nothing at all, 'no details'."""
    assert wk.error_text(_resp(500, "x" * 50), limit=10) == "x" * 10
    assert wk.error_text(_resp(500, "")) == "no details"
    assert wk.error_text(_resp(500, '{"code": "E1"}'), keys=("code",)) == "E1"
    reply = httpx.Response(502, content=b"")
    assert wk.error_text(reply) == "Bad Gateway"


def test_is_challenge() -> None:
    """A challenge is flagged by header, or by HTML words on 403/429/503."""
    html = {"Content-Type": "text/html; charset=utf-8"}
    assert wk.is_challenge(_resp(200, headers={"cf-mitigated": "challenge"}))
    assert wk.is_challenge(_resp(403, "<p>Just a moment...</p>", html))
    assert wk.is_challenge(_resp(503, "  <html>Please complete the CAPTCHA"))
    assert not wk.is_challenge(_resp(404, "<html>captcha</html>", html))
    assert not wk.is_challenge(_resp(403, '{"message": "challenge"}'))
    assert not wk.is_challenge(_resp(403, "<html>Forbidden</html>", html))
    assert wk.is_challenge(
        _resp(418, "<html>robot</html>", html),
        markers=("robot",),
        statuses=frozenset({418}),
    )
    reply = httpx.Response(429, content=b"<html>verify you are human</html>")
    assert wk.is_challenge(reply)


# --------------------------------------------------------------------------- #
# AsyncBaseClient
# --------------------------------------------------------------------------- #


def _transport(*script: Any) -> tuple[httpx.AsyncClient, list[httpx.Request]]:
    """
    Build an httpx client that answers from a script.

    Args:
        *script (Any): ``httpx.Response`` objects or exceptions.

    Returns:
        tuple[httpx.AsyncClient, list[httpx.Request]]: The client and the
        requests it received.
    """
    queue = list(script)
    seen: list[httpx.Request] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return cast("httpx.Response", item)

    return httpx.AsyncClient(transport=httpx.MockTransport(_handle)), seen


def test_async_send_mirrors_the_sync_client(caplog: pytest.LogCaptureFixture) -> None:
    """URL, key-free log line, User-Agent, encoding, JSON, retries."""
    session, seen = _transport(
        httpx.Response(503, headers={"Retry-After": "1"}),
        httpx.Response(200, json={"ok": 1}),
    )
    client = AsyncExample(session=session, api_key=KEY)

    async def _run() -> Any:
        async with client:
            with caplog.at_level(logging.DEBUG, logger=LOGGER):
                resp = await client._send(
                    "GET", "series", params=[("api_key", KEY), ("q", "1")]
                )
            return client._decode_json(resp, "series")

    assert asyncio.run(_run()) == {"ok": 1}
    assert str(seen[0].url) == f"https://api.example.org/v1/series?api_key={KEY}&q=1"
    assert seen[0].headers["User-Agent"] == client.user_agent
    assert "GET series q=1" in caplog.text
    assert KEY not in caplog.text
    assert repr(client) == "AsyncExample(api_key=set, timeout=30.0)"
    assert client.session is session
    assert not session.is_closed  # not the client's to close


def test_async_post_and_session_retries(fresh: list[float]) -> None:
    """retries='session' sends once; a POST body reaches the server."""
    session, seen = _transport(httpx.Response(503, text="busy"))
    client = AsyncExample(session=session, retries="session")
    with pytest.raises(ExampleError, match="HTTP 503 for items: busy"):
        asyncio.run(client._send("POST", "items", json={"a": 1}, data={"b": "2"}))
    assert len(seen) == 1
    assert fresh == []
    assert seen[0].method == "POST"


def test_async_transport_error_masks_the_key() -> None:
    """An httpx transport error keeps its type and loses the key."""

    class Odd(httpx.HTTPError):
        """Needs two arguments."""

        def __init__(self, a: str, b: str) -> None:
            """
            Keep both.

            Args:
                a (str): First.
                b (str): Second.
            """
            super().__init__(f"{a} {b}")

    session, _ = _transport(
        httpx.ConnectError(f"refused ?api_key={KEY}"), Odd("odd", KEY)
    )
    client = AsyncExample(session=session, api_key=KEY, max_retries=0)
    with pytest.raises(httpx.ConnectError) as caught:
        asyncio.run(client._send("GET", "x"))
    assert KEY not in str(caught.value)
    assert caught.value.__cause__ is None
    with pytest.raises(httpx.HTTPError) as odd:
        asyncio.run(client._send("GET", "x"))
    assert type(odd.value) is httpx.HTTPError
    assert str(odd.value) == "odd ***"


def test_async_cache_and_encoding(tmp_path: Path) -> None:
    """GET answers are cached; a caller's own User-Agent is kept."""
    session, seen = _transport(
        httpx.Response(200, content="é".encode(), headers={"X-A": "1"})
    )
    session.headers["User-Agent"] = "mine/1"
    client = AsyncExample(session=session, cache_dir=tmp_path)

    async def _run() -> tuple[httpx.Response, httpx.Response]:
        first = await client._send("GET", "x", cache=True)
        second = await client._send("GET", "x", cache=True)
        return first, second

    first, second = asyncio.run(_run())
    assert first.text == second.text == "é"
    assert second.headers["x-a"] == "1"
    assert len(seen) == 1
    assert seen[0].headers["User-Agent"] == "mine/1"

    class Raw(AsyncExample):
        """Leaves encodings alone."""

        response_encoding = None

    raw_session, _ = _transport(httpx.Response(200, content=b"x"))
    resp = asyncio.run(Raw(session=raw_session)._send("GET", "x"))
    assert resp.encoding == "utf-8"  # httpx's own default for undeclared text


def test_async_close_only_an_owned_client() -> None:
    """aclose() closes the client's own httpx client only."""
    owned = AsyncExample()
    own_throttle = http.AsyncThrottle(None)
    assert AsyncExample(throttle=own_throttle)._throttle_for("x") is own_throttle

    async def _run() -> None:
        async with owned:
            assert not owned.session.is_closed

    asyncio.run(_run())
    assert owned.session.is_closed


class _Probe(Example):
    """Checks that a subclass may add class attributes freely."""

    extra: ClassVar[int] = 1


def test_subclasses_share_one_filter_per_logger() -> None:
    """Classes with one logger and key parameters share their redaction filter."""
    assert _Probe._redact is Example._redact
    assert AsyncExample._redact is Example._redact
    assert wk.BaseClient._redact is not Example._redact


# --------------------------------------------------------------------------- #
# 0.7 hooks
# --------------------------------------------------------------------------- #

#: The cache key wrapkit 0.6 gave GET x?code=X (with the key left out).
GET_KEY_06 = "ca8a4e5d776994bc83b6f2049495c367f4e47451b5475895fd12cc3ad8da66b1"


class Keyless(wk.BaseClient):
    """A client of an API without keys."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError


class HeaderKey(wk.BaseClient):
    """Sends its optional key in a header."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_env: ClassVar[str | tuple[str, ...]] = "WK_TEST_KEY"
    key_header = "X-ClientId"


class AsyncHeaderKey(wk.AsyncBaseClient):
    """The async twin of :class:`HeaderKey`."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_header = "X-ClientId"


class Typed(wk.BaseClient):
    """A sync subclass typed against requests alone: no httpx, no cast."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError

    @override
    def _check(self, resp: requests.Response, label: str) -> None:
        """
        Raise for an answer that is not ok.

        Args:
            resp (requests.Response): The answer.
            label (str): Name of the request.

        Raises:
            ExampleError: If the answer is not ok.
        """
        if not resp.ok:
            msg = f"{label} failed: {resp.reason}"
            raise ExampleError(msg)

    @override
    def _cacheable(self, resp: requests.Response) -> bool:
        """
        Keep ``null`` answers out of the cache.

        Args:
            resp (requests.Response): The answer.

        Returns:
            bool: Whether it is worth caching.
        """
        return resp.content != b"null"

    def value(self, name: str) -> object:
        """
        Read one value.

        Args:
            name (str): The value's name.

        Returns:
            object: The value.
        """
        resp = self._send(
            "GET", "values", params={"name": name}, label=name, cache=True
        )
        decoded: dict[str, object] | None = self._decode_json(resp, name)
        return None if decoded is None else decoded["value"]


class AsyncTyped(wk.AsyncBaseClient):
    """An async subclass typed against httpx alone."""

    error_class = ExampleError

    @override
    def _check(self, resp: httpx.Response, label: str) -> None:
        """
        Raise for an answer that is not a success.

        Args:
            resp (httpx.Response): The answer.
            label (str): Name of the request.

        Raises:
            ExampleError: If the answer is not a success.
        """
        if not resp.is_success:
            msg = f"{label} failed: {resp.reason_phrase}"
            raise ExampleError(msg)


def test_repr_with_and_without_a_key() -> None:
    """The repr names the key state only for classes that declare a key."""
    assert repr(Keyless()) == "Keyless(timeout=30.0)"
    assert repr(Keyless(timeout=2.5)) == "Keyless(timeout=2.5)"
    assert repr(HeaderKey(api_key=KEY)) == "HeaderKey(api_key=set, timeout=30.0)"
    assert repr(AsyncHeaderKey()) == "AsyncHeaderKey(api_key=unset, timeout=30.0)"

    class Lang(Keyless):
        """Shows a setting of its own."""

        def _repr_fields(self) -> dict[str, object]:
            """
            Add the language.

            Returns:
                dict[str, object]: The fields.
            """
            return {**super()._repr_fields(), "lang": "pt"}

    assert repr(Lang()) == "Lang(timeout=30.0, lang='pt')"


def test_force_user_agent() -> None:
    """force_user_agent replaces a session's own agent; caller headers still win."""

    class Forced(Example):
        """Always sends its own User-Agent."""

        force_user_agent = True

    session = _session(_resp(), _resp(), agent="mine/1")
    client = Forced(session=session)
    client._send("GET", "x")
    client._send("GET", "x", headers={"user-agent": "caller/3"})
    assert session.calls[0][2]["headers"] == {"User-Agent": client.user_agent}
    assert session.calls[1][2]["headers"] == {"user-agent": "caller/3"}
    plain = _session(_resp(), agent="mine/1")
    Example(session=plain)._send("GET", "x")
    assert "headers" not in plain.calls[0][2]


def test_typed_sync_subclass(tmp_path: Path) -> None:
    """A subclass typed against requests checks, decodes and filters the cache."""
    session = _session(
        _resp(200, '{"value": 7}'),
        _resp(200, "null"),
        _resp(200, "null"),
        _resp(404, reason="Not Found"),
    )
    client = Typed(session=session, cache_dir=tmp_path)
    assert client.value("a") == 7
    assert client.value("a") == 7  # cached
    assert client.value("b") is None
    assert client.value("b") is None  # null answers are not cached
    assert len(session.calls) == 3
    assert len(list(tmp_path.iterdir())) == 1
    with pytest.raises(ExampleError, match="c failed: Not Found"):
        client.value("c")
    assert not hasattr(wk.BaseClient, "_json")


def test_typed_async_subclass() -> None:
    """An async subclass's _check takes an httpx answer."""
    session, _ = _transport(httpx.Response(404))
    client = AsyncTyped(session=session)
    with pytest.raises(ExampleError, match="x failed: Not Found"):
        asyncio.run(client._send("GET", "https://api.example.org/x", label="x"))


def test_header_key_is_sent_and_masked(caplog: pytest.LogCaptureFixture) -> None:
    """key_header carries the key; caller headers win; logs and errors mask it."""
    body = json.dumps({"message": f"bad client id {KEY}"})
    session = _session(_resp(200, "{}"), _resp(200, "{}"), _resp(403, body))
    client = HeaderKey(session=session, api_key=KEY)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        client._send("GET", "x")
        client._send("GET", "x", headers={"x-clientid": "other"})
        with pytest.raises(ExampleError) as caught:
            client._send("GET", "x")
        client.logger.warning("key was %s", KEY)
    assert session.calls[0][2]["headers"] == {
        "User-Agent": client.user_agent,
        "X-ClientId": KEY,
    }
    assert session.calls[1][2]["headers"] == {
        "User-Agent": client.user_agent,
        "x-clientid": "other",
    }
    assert str(caught.value) == "HTTP 403 for x: bad client id ***"
    assert KEY not in caplog.text
    assert "key was ***" in caplog.text
    keyless = _session(_resp())
    HeaderKey(session=keyless)._send("GET", "x")
    assert keyless.calls[0][2]["headers"] == {"User-Agent": HeaderKey().user_agent}
    mine = _session(_resp(), agent="mine/1")
    HeaderKey(session=mine, api_key=KEY)._send("GET", "x")
    assert mine.calls[0][2]["headers"] == {"X-ClientId": KEY}


def test_async_header_key() -> None:
    """The async client sends the key header too."""
    session, seen = _transport(httpx.Response(200))
    asyncio.run(AsyncHeaderKey(session=session, api_key=KEY)._send("GET", "x"))
    assert seen[0].headers["X-ClientId"] == KEY


class Tiered(Example):
    """Has a higher limit, and its own budget, for callers with a key."""

    def _rate_limit(self) -> http.RateLimit | None:
        """
        Choose the limit by the key.

        Returns:
            http.RateLimit | None: The limit.
        """
        rate = 5.0 if self._api_key else 1.0
        return http.RateLimit(requests_per_second=rate)

    def _throttle_key(self) -> str | None:
        """
        Keep keyed and anonymous callers apart.

        Returns:
            str | None: The throttle key.
        """
        return "tiered-key" if self._api_key else "tiered-anon"


class AsyncTiered(AsyncExample):
    """The async twin of :class:`Tiered`."""

    def _rate_limit(self) -> http.RateLimit | None:
        """
        Choose the limit by the key.

        Returns:
            http.RateLimit | None: The limit.
        """
        return http.RateLimit(requests_per_second=5.0 if self._api_key else 1.0)


def test_rate_limit_per_instance() -> None:
    """_rate_limit and _throttle_key see the key; requests_per_second obeys it."""
    keyed = Tiered(api_key=KEY)
    anonymous = Tiered()
    assert keyed._throttle.interval == 0.2
    assert anonymous._throttle.interval == 1.0
    assert keyed._throttle._state is http._SHARED["tiered-key"]
    assert anonymous._throttle._state is http._SHARED["tiered-anon"]
    assert Tiered(api_key=KEY, requests_per_second=2.0)._throttle.interval == 0.5
    with pytest.raises(http.RateLimitError):
        Tiered(requests_per_second=2.0)
    assert AsyncTiered(api_key=KEY)._throttle.interval == 0.2
    with pytest.raises(http.RateLimitError):
        AsyncTiered(requests_per_second=2.0)


class _CountingThrottle(http.AsyncThrottle):
    """A throttle that counts its turns, sync and async."""

    def __init__(self) -> None:
        """Start with no turn."""
        super().__init__(None)
        self.turns = 0

    def wait(self) -> None:
        """Count a sync turn."""
        self.turns += 1

    async def await_turn(self) -> None:
        """Count an async turn."""
        self.turns += 1


def test_per_request_throttle() -> None:
    """A throttle passed to _send replaces _throttle_for's for that request."""
    session = _session(_resp(), _resp())
    own = _CountingThrottle()
    default = _CountingThrottle()
    client = Example(session=session, throttle=default)
    client._send("GET", "x", throttle=own)
    client._send("GET", "x")
    assert (own.turns, default.turns) == (1, 1)
    transport, _ = _transport(httpx.Response(200), httpx.Response(200))
    other = _CountingThrottle()
    async_default = _CountingThrottle()
    async_client = AsyncExample(session=transport, throttle=async_default)

    async def _run() -> None:
        await async_client._send("GET", "x", throttle=other)
        await async_client._send("GET", "x")

    asyncio.run(_run())
    assert (other.turns, async_default.turns) == (1, 1)


def test_stream_passes_through_and_refuses_cache(tmp_path: Path) -> None:
    """stream=True reaches requests, leaves the body unread and cannot cache."""
    session = _session(_resp(200, b"chunk"), _resp(200), _resp(404, "gone"))
    client = Example(session=session, cache_dir=tmp_path)
    resp = client._send("GET", "file", stream=True)
    assert session.calls[0][2]["stream"] is True
    assert resp.__dict__["_content"] is False  # _check did not read the body
    assert b"".join(resp.iter_content(2)) == b"chunk"
    client._send("GET", "file")
    assert "stream" not in session.calls[1][2]
    with pytest.raises(ValueError, match="stream=True cannot be combined"):
        client._send("GET", "file", stream=True, cache=True)
    assert len(session.calls) == 2
    with pytest.raises(ExampleError, match="HTTP 404 for file: gone"):
        client._send("GET", "file", stream=True)


def test_get_cache_keys_are_those_of_0_6(tmp_path: Path) -> None:
    """A GET entry keeps the file name wrapkit 0.6 gave it."""
    session = _session(_resp(200, "1"))
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    url = "https://api.example.org/v1/x"
    pairs = [("code", "X"), ("api_key", KEY)]
    assert client._cache_key("GET", url, pairs, None) == GET_KEY_06
    assert client._cache_key("GET", url, pairs, b"ignored") == GET_KEY_06
    client._send("GET", "x", params=pairs, cache=True)
    assert [f.name for f in tmp_path.iterdir()] == [f"{GET_KEY_06}.json"]


def test_post_cache_is_keyed_by_the_body(tmp_path: Path) -> None:
    """A POST is cached per method, URL, parameters and body, without the key."""
    session = _session(*(_resp(200, str(n)) for n in range(6)))
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    assert client._send("POST", "q", json={"a": 1, "b": 2}, cache=True).text == "0"
    hit = client._send("POST", "q", json={"b": 2, "a": 1}, cache=True)
    assert hit.text == "0"
    keyed = client._send("POST", "q", json={"a": 1, "b": 2, "api_key": KEY}, cache=True)
    assert keyed.text == "0"
    assert client._send("POST", "q", json={"a": 2}, cache=True).text == "1"
    assert client._send("PUT", "q", json={"a": 2}, cache=True).text == "2"
    assert client._send("POST", "q", data="a=2", cache=True).text == "3"
    assert client._send("POST", "q", data=b"a=2", cache=True).text == "4"
    assert client._send("POST", "q", data=b"a=2", cache=True).text == "4"
    assert client._send("POST", "q", cache=True).text == "5"
    assert len(session.calls) == 6
    assert all(KEY not in f.read_text("utf-8") for f in tmp_path.iterdir())
    with pytest.raises(ValueError, match="got object"):
        client._send("POST", "q", data=object(), cache=True)
    assert len(session.calls) == 6


def test_cache_key_hook_runs_only_with_a_cache(tmp_path: Path) -> None:
    """_cache_key is not called without a cache; a key it returns is checked."""

    class Unsafe(Example):
        """Returns a key that would leave the directory."""

        @override
        def _cache_key(
            self,
            method: str,
            url: str,
            pairs: list[tuple[str, Any]],
            body: object,
        ) -> str:
            """
            Return a path.

            Args:
                method (str): Ignored.
                url (str): Ignored.
                pairs (list[tuple[str, Any]]): Ignored.
                body (object): Ignored.

            Returns:
                str: A bad key.
            """
            del method, url, pairs, body
            return "../escape"

    assert Unsafe(session=_session(_resp()))._send("GET", "x", cache=True)
    with pytest.raises(ValueError, match="cache key must be"):
        Unsafe(session=_session(), cache_dir=tmp_path)._send("GET", "x", cache=True)


def test_set_cookie_is_never_cached(tmp_path: Path) -> None:
    """Set-Cookie headers are not stored, and are dropped from 0.6 entries."""
    cookies = {"Set-Cookie": "s=1", "set-cookie2": "t=2", "X-A": "1"}
    session = _session(_resp(200, "fresh", headers=cookies))
    client = Example(session=session, cache_dir=tmp_path)
    assert client._send("GET", "x", cache=True).headers["Set-Cookie"] == "s=1"
    stored = next(tmp_path.iterdir()).read_text("utf-8")
    assert "cookie" not in stored.lower()
    again = client._send("GET", "x", cache=True)
    assert dict(again.headers) == {"X-A": "1"}
    assert client._cache is not None
    old = {
        "status": 200,
        "headers": {"SET-COOKIE": "old=1", "Content-Type": "text/plain"},
        "content": "b2xk",
        "url": "https://api.example.org/v1/y",
    }
    client._cache.put("https://api.example.org/v1/y", [], old)
    from_06 = client._send("GET", "y", cache=True)
    assert from_06.text == "old"
    assert dict(from_06.headers) == {"Content-Type": "text/plain"}
    async_client = AsyncExample(session=_transport()[0], cache_dir=tmp_path)
    async_old = asyncio.run(async_client._send("GET", "y", cache=True))
    assert async_old.text == "old"
    assert "set-cookie" not in async_old.headers


def test_cached_url_drops_the_key_parameter(tmp_path: Path) -> None:
    """A key sent as a query parameter is not written to the cache with the URL."""
    answer = _resp(200, "fresh")
    answer.url = "https://api.example.org/v1/x?code=A&api_key=s3cret-key&lang=en"
    session = _session(answer)
    client = Example(session=session, cache_dir=tmp_path)
    client._send("GET", "x", params=[("code", "A")], cache=True)
    stored = next(tmp_path.iterdir()).read_text("utf-8")
    assert "s3cret-key" not in stored
    assert "code=A&lang=en" in stored
    again = client._send("GET", "x", params=[("code", "A")], cache=True)
    assert again.url == "https://api.example.org/v1/x?code=A&lang=en"


def test_url_without_key_parameters_is_unchanged() -> None:
    """A URL with none of the key parameters comes back as it was."""
    url = "https://api.example.org/v1/x?a=1&b=%20"
    assert wk._without_params(url, ("api_key",)) == url
    assert wk._without_params(url, ()) == url


def test_async_post_cache(tmp_path: Path) -> None:
    """The async client caches POST answers by body and skips uncacheable ones."""

    class Skips(AsyncExample):
        """Keeps empty answers out of the cache."""

        @override
        def _cacheable(self, resp: httpx.Response) -> bool:
            """
            Refuse empty answers.

            Args:
                resp (httpx.Response): The answer.

            Returns:
                bool: Whether it has a body.
            """
            return bool(resp.content)

    session, seen = _transport(
        httpx.Response(200, content=b"1"),
        httpx.Response(200, content=b""),
        httpx.Response(200, content=b""),
    )
    client = Skips(session=session, cache_dir=tmp_path)

    async def _run() -> list[httpx.Response]:
        return [
            await client._send("POST", "q", json={"a": 1}, cache=True),
            await client._send("POST", "q", json={"a": 1}, cache=True),
            await client._send("POST", "q", json={"a": 2}, cache=True),
            await client._send("POST", "q", json={"a": 2}, cache=True),
        ]

    answers = asyncio.run(_run())
    assert [r.text for r in answers] == ["1", "1", "", ""]
    assert answers[1].request.method == "POST"
    assert len(seen) == 3


def test_log_label_and_announce_body(
    caplog: pytest.LogCaptureFixture, fresh: list[float]
) -> None:
    """log_label names the request line; label the retry lines; the hook sees the body."""
    bodies: list[object] = []

    class Rpc(Example):
        """Records the bodies it announces."""

        def _announce(
            self,
            method: str,
            label: str,
            pairs: list[tuple[str, Any]],
            body: object = None,
        ) -> None:
            """
            Record the body, then log as usual.

            Args:
                method (str): The HTTP method.
                label (str): Name of the request.
                pairs (list[tuple[str, Any]]): Its parameters.
                body (object): Its body.
            """
            bodies.append(body)
            super()._announce(method, label, pairs, body)

    session = _session(_resp(503), _resp(200), _resp(200))
    client = Rpc(session=session)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        client._send(
            "POST", "rpc", json={"m": "getData"}, label="rpc", log_label="rpc getData"
        )
        client._send("POST", "rpc", data=b"raw")
    assert "POST rpc getData" in caplog.text
    assert "Retrying POST rpc in" in caplog.text
    assert "getData" not in caplog.text.split("Retrying", 1)[1]
    assert bodies == [{"m": "getData"}, b"raw"]
    assert fresh


def test_async_log_label(caplog: pytest.LogCaptureFixture) -> None:
    """The async client logs the request line under log_label."""
    session, _ = _transport(httpx.Response(200))
    client = AsyncExample(session=session)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        asyncio.run(client._send("GET", "x", log_label="the x"))
    assert "GET the x" in caplog.text
    assert "HTTP 200 for x" in caplog.text
