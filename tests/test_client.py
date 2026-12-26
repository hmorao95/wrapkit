"""This module tests :mod:`wrapkit.client` (no network: sessions are fakes)."""

from __future__ import annotations  # For postponed evaluation of annotations

import asyncio  # For running the async clients and recording their sleeps
import base64  # For the bodies of stored answers
import codecs  # For the byte-order marks an answer may start with
import contextlib  # For the attempt guards' context managers
import dataclasses  # For copying give-up events and retry policies
import datetime as dt  # For dates as parameter and form values
import enum  # For a flag as a form value
import functools  # For a stand-in session factory
import gc  # For checking that a masked copy holds no original error
import gzip  # For answers compressed as a server sends them
import hashlib  # For the digests a provenance record holds
import io  # For the raw bodies of the fake answers
import itertools  # For numbering made-up secrets
import json  # For the JSON bodies of the fake answers
import logging  # For the log levels that caplog captures
import math  # For an unbounded maximum wait
import os  # For setting a cache entry's file time
import pickle  # For pickling a masked copy  # ruff: ignore[suspicious-pickle-import]
import re  # For matching the timed answer line
import shutil  # For deleting a cache folder while a client lives
import sys  # For making threads take turns more often
import threading  # For the process-wide lock of the capped client
import time  # For recording sleeps instead of sleeping
import traceback  # For checking that printed tracebacks hide the key
import weakref  # For checking that a dropped answer is freed
import zlib  # For answers compressed with deflate
from decimal import Decimal  # For decimals as form values
from types import MappingProxyType  # For read-only rate_limits tables
from typing import (
    TYPE_CHECKING,  # For imports needed by type hints only
    Any,  # For loosely typed fakes and arguments
    ClassVar,  # For class attribute hints
    Unpack,  # For typing **options as client options
    cast,  # For passing fakes where real types are expected
    override,  # For marking the hook overrides
)
from urllib.parse import (
    parse_qsl,  # For reading the query a client sent
    quote,  # For the percent-encoded key an answer may quote
    urlencode,  # For an address that holds the key in its query
)

import httpx  # For the async clients' answers, errors and transports
import numpy as np  # For arrays as parameter values
import pytest  # For fixtures, raises, marks and log capture
import requests  # For the sync answers, sessions and errors
from requests.adapters import HTTPAdapter  # For answers requests builds itself
from requests.structures import CaseInsensitiveDict  # For the fake answers' headers
from urllib3 import HTTPResponse  # For answers requests builds itself
from urllib3.exceptions import (
    MaxRetryError,  # For the error requests wraps when retries run out
    NewConnectionError,  # For the refused connection under it
    ProtocolError,  # For a connection cut while a body is read
)

from wrapkit import client as wk  # For the module under test
from wrapkit import http  # For rate limits, retry policies and shared throttles
from wrapkit.cache import (
    DEFAULT_CACHE_DIR,  # For the default cache directory under the home
    DiskCache,  # For checking the type of a client's cache
    cache_key,  # For the names 0.11.8 gave cache entries
)
from wrapkit.log import package_logger  # For the example clients' loggers
from wrapkit.provenance import (
    Recorder,  # For a recorder shared by two clients
    session_recorder,  # For the process-wide log
)
from wrapkit.snapshot import (
    Snapshot,  # For recording and replaying answers
    SnapshotMiss,  # For a request the snapshot does not hold
)
from wrapkit.testing import ScriptedServer  # For a second local server to redirect to

if TYPE_CHECKING:
    from collections.abc import (
        Callable,  # For the compression functions' type hint
        Iterator,  # For the body of an answer that is cut
        Mapping,  # For the rate_limits table hints
    )
    from pathlib import Path  # For the tmp_path and home argument hints

    from wrapkit.provenance import Retrieval  # For the record of an answer

pytest_plugins = ["wrapkit.testing"]

KEY = "sekret-key-123456"
LOGGER = "wrapkit_client_test"


class ExampleError(RuntimeError):
    """This class is the example wrapper's error."""


class Example(wk.BaseClient):
    """This class is a wrapper client as a subclass declares it."""

    distribution = "wrapkit"
    project_url = "https://example.org/project"
    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_env: ClassVar[str | tuple[str, ...]] = "WK_TEST_KEY"
    key_params = ("api_key",)


class AsyncExample(wk.AsyncBaseClient):
    """This class is the async twin of :class:`Example`."""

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
    This function builds a ``requests`` answer.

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
    """This class is a ``requests.Session`` stand-in that replays a script."""

    def __init__(self, *script: Any, agent: str | None = None) -> None:
        """
        This method keeps the script.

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
        This method records the call, then returns or raises the next scripted item.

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
        This method sends a GET through :meth:`request`.

        Args:
            url (str): The URL.
            **kwargs (Any): Recorded keyword arguments.

        Returns:
            Any: The next answer.
        """
        return self.request("GET", url, **kwargs)

    def close(self) -> None:
        """This method records the close."""
        self.closed = True


def _session(*script: Any, agent: str | None = None) -> Any:
    """
    This function builds a fake session, typed loosely to stand in for ``requests.Session``.

    Args:
        *script (Any): Answers to return or exceptions to raise.
        agent (str | None): The session's own User-Agent.

    Returns:
        Any: The fake.
    """
    return _Session(*script, agent=agent)


class _Wire(HTTPAdapter):
    """This class is the transport of a real ``requests`` session: it notes each request and answers from a script."""

    def __init__(self, *script: requests.Response) -> None:
        """
        This method keeps the script.

        Args:
            *script (requests.Response): Answers to return; ``200`` and no
                body once they are used up.
        """
        super().__init__()
        self.script = list(script)
        self.seen: list[requests.PreparedRequest] = []

    @override
    def send(
        self, request: requests.PreparedRequest, *args: Any, **kwargs: Any
    ) -> requests.Response:
        """
        This method answers one request.

        Args:
            request (requests.PreparedRequest): The request as it would be sent.
            *args (Any): Ignored.
            **kwargs (Any): Ignored.

        Returns:
            requests.Response: The next answer.
        """
        # A copy: the redirect guard removes headers from the request once sent.
        self.seen.append(request.copy())
        resp = self.script.pop(0) if self.script else _resp()
        resp.url, resp.request = str(request.url), request
        return resp


def _wired(*script: requests.Response) -> tuple[requests.Session, _Wire]:
    """
    This function builds a real ``requests`` session that never reaches the network.

    Args:
        *script (requests.Response): The answers it gives.

    Returns:
        tuple[requests.Session, _Wire]: The session and its transport.
    """
    session, wire = requests.Session(), _Wire(*script)
    session.mount("https://", wire)
    session.mount("http://", wire)
    return session, wire


@pytest.fixture(autouse=True)
def fresh(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """
    This function isolates the throttles and environment; it records sleeps instead of sleeping.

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
    """This function checks that the key comes from the environment, stripped; repr never shows it."""
    monkeypatch.setenv("WK_TEST_KEY", f"  {KEY} ")
    client = Example()
    assert client._require_key() == KEY
    assert repr(client) == "Example(api_key=set, timeout=30.0)"
    assert KEY not in repr(client)


def test_key_from_argument_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that an api_key argument is used instead of the environment."""
    monkeypatch.setenv("WK_TEST_KEY", "from-env-123456")
    assert Example(api_key=f" {KEY}\n")._require_key() == KEY


def test_empty_key_means_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that '' (or blank) is no key, and does not fall back to the environment."""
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
    """This function checks that, with several variables, the first non-empty one wins."""
    monkeypatch.setenv("WK_TEST_KEY_A", " ")
    monkeypatch.setenv("WK_TEST_KEY_B", KEY)
    assert AsyncExample()._require_key() == KEY


def test_required_key_and_custom_message() -> None:
    """This function checks that key_required raises at construction, with the subclass's message."""

    class Strict(Example):
        """This class needs a key."""

        key_required = True
        missing_key_message = "Get a key at the provider."

    with pytest.raises(ExampleError, match=r"Get a key at the provider\."):
        Strict()

    class NoEnv(Example):
        """This class has no environment variable."""

        key_env = ()

    with pytest.raises(ExampleError, match=r"^No API key: pass api_key=\.\.\.\.$"):
        NoEnv()._require_key()


def test_options_are_checked() -> None:
    """This function checks that unknown options and retry modes are refused."""
    with pytest.raises(TypeError, match="unexpected option"):
        Example(**cast("Any", {"colour": "red"}))
    with pytest.raises(ValueError, match="retries must be"):
        Example(retries=cast("Any", "urllib3"))


def test_user_agent_names_the_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the User-Agent carries the installed version, or 0 when not installed."""
    client = Example()
    assert client.user_agent.startswith("Mozilla/5.0 (compatible; wrapkit/")
    assert client.user_agent.endswith("; +https://example.org/project)")

    class Missing(Example):
        """This class names a distribution that is not installed."""

        distribution = "no-such-distribution-wk"

    assert "no-such-distribution-wk/0;" in Missing().user_agent


def test_url_joining() -> None:
    """This function checks that paths are joined to the base URL and full URLs are kept."""
    client = Example(base_url="https://h.example/api/")
    assert client._url("/series") == "https://h.example/api/series"
    assert client._url("series") == "https://h.example/api/series"
    assert client._url("") == "https://h.example/api/"
    assert client._url("https://other.example/x") == "https://other.example/x"
    assert client._url("HTTPS://Other.example/x") == "HTTPS://Other.example/x"
    assert client._url("Http://other.example/x") == "Http://other.example/x"

    class NoBase(Example):
        """This class has no base URL."""

        default_base_url = ""

    assert NoBase()._url("x") == "x"


def test_throttle_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the default throttle follows the limit and the host; a prebuilt one wins."""

    class Limited(Example):
        """This class has a published limit."""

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
        """This class shares a named budget."""

        throttle_key = "budget"

    assert Keyed()._throttle_key() == "budget"


def test_max_retries_option() -> None:
    """This function checks that max_retries overrides the class policy's count, keeping its subclass."""

    class Policy(http.RetryPolicy):
        """This class is a policy subclass."""

    class Custom(Example):
        """This class has its own policy."""

        retry_policy = Policy(backoff=2.0)

    client = Custom(max_retries=1)
    assert isinstance(client._policy, Policy)
    assert (client._policy.max_retries, client._policy.backoff) == (1, 2.0)
    assert Custom(retries="session")._policy.max_retries == 0


# --------------------------------------------------------------------------- #
# _send
# --------------------------------------------------------------------------- #


def test_send_logs_without_the_key(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the request line hides the key parameter; the key goes to the server."""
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
    """This function checks that a JSON or raw body reaches the session; absent options are not passed."""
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
    """This function checks that a stock session gets the User-Agent; one with its own keeps it."""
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
    """This function checks that the client's own session sends the User-Agent too."""
    client = Example()
    fake = _session(_resp())
    monkeypatch.setattr(client.session, "request", fake.request)
    client._send("GET", "x")
    assert fake.calls[0][2]["headers"]["User-Agent"] == client.user_agent


def test_send_retries_with_wrapkit(fresh: list[float]) -> None:
    """This function checks that, by default, a 503 is retried by request_with_retries."""
    session = _session(_resp(503, headers={"Retry-After": "2"}), _resp(200))
    client = Example(session=session)
    assert client._send("GET", "x").status_code == 200
    assert fresh == [2.0]
    assert len(session.calls) == 2


def test_retries_session_makes_one_request(fresh: list[float]) -> None:
    """This function checks that retries='session' leaves retrying to the session: one request only."""
    session = _session(_resp(503, b"busy"), _resp(200))
    client = Example(session=session, retries="session")
    with pytest.raises(ExampleError, match="HTTP 503 for x: busy"):
        client._send("GET", "x")
    assert len(session.calls) == 1
    assert fresh == []


def test_transport_error_masks_the_key() -> None:
    """This function checks that a transport error keeps its type and loses the key and its chain."""
    error = requests.ConnectionError(f"Max retries exceeded: /x?api_key={KEY}")
    session = _session(error)
    client = Example(session=session, api_key=KEY, max_retries=0)
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x", params=[("api_key", KEY)])
    assert KEY not in str(caught.value)
    assert "api_key=***" in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_transport_error_keeps_no_secret_in_its_request() -> None:
    """This function checks that the copy's request has the masked URL only; its response is dropped."""
    sent = requests.Request(
        "GET", f"https://example.org/x?api_key={KEY}", headers={"X-ClientId": KEY}
    ).prepare()
    answer = requests.Response()
    answer.request = sent
    error = requests.ConnectionError("refused", request=sent, response=answer)
    client = Example(session=_session(error), api_key=KEY, max_retries=0)
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x", params=[("api_key", KEY)])
    request = caught.value.request
    assert isinstance(request, requests.PreparedRequest)
    assert request.method == "GET"
    assert request.url == "https://example.org/x?api_key=***"
    assert not request.headers
    assert request.body is None
    assert caught.value.response is None


def test_transport_error_without_a_request() -> None:
    """This function checks that an error raised before a request was built keeps no request."""
    client = Example(session=_session(requests.ConnectionError("down")), max_retries=0)
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x")
    assert caught.value.request is None


def test_transport_error_of_an_odd_type() -> None:
    """This function checks that an error type that cannot be rebuilt from a message becomes RequestException."""

    class Odd(requests.RequestException):
        """This class needs two arguments."""

        def __init__(self, a: str, b: str) -> None:
            """
            This method keeps both.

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
    """This function checks that _check turns a 4xx into the error class, with the key masked."""
    body = json.dumps({"error": {"message": f"bad key {KEY}"}})
    client = Example(session=_session(_resp(401, body)), api_key=KEY)
    with pytest.raises(ExampleError) as caught:
        client._send("GET", "x", label="lbl")
    assert str(caught.value) == "HTTP 401 for lbl: bad key ***"


def test_json_rejects_non_json() -> None:
    """This function checks that _decode_json raises the error class for an answer that is not JSON."""
    client = Example(session=_session(_resp(200, "<html>oops</html>")))
    resp = client._send("GET", "x")
    with pytest.raises(
        ExampleError, match="Answer for x is not JSON: <html>oops</html>"
    ):
        client._decode_json(resp, "x")


def test_encoding_can_be_left_alone() -> None:
    """This function checks that response_encoding = None keeps the library's encoding."""

    class Raw(Example):
        """This class leaves encodings alone."""

        response_encoding = None

    resp = Raw(session=_session(_resp(200, "x")))._send("GET", "x")
    assert resp.encoding is None


def _both_clients(
    status: int, body: bytes, encoding: str | None, headers: dict[str, str]
) -> tuple[list[object], list[str]]:
    """
    This function reads one JSON answer with a sync and an async client.

    Args:
        status (int): The answer's status.
        body (bytes): Its body.
        encoding (str | None): The clients' ``response_encoding``.
        headers (dict[str, str]): Its headers.

    Returns:
        tuple[list[object], list[str]]: What each client's ``_decode_json``
        returned, and the message of each error; the sync client's first.
    """

    class Sync(Example):
        """This class reads answers in the encoding given."""

        response_encoding = encoding

    class Async(AsyncExample):
        """This class is the async twin."""

        response_encoding = encoding

    values: list[object] = []
    errors: list[str] = []
    client = Sync(session=_session(_resp(status, body, headers)))
    try:
        values.append(client._decode_json(client._send("GET", "x"), "x"))
    except ExampleError as exc:
        errors.append(str(exc))
    session, _ = _transport(httpx.Response(status, content=body, headers=headers))
    twin = Async(session=session)
    try:
        values.append(twin._decode_json(asyncio.run(twin._send("GET", "x")), "x"))
    except ExampleError as exc:
        errors.append(str(exc))
    return values, errors


@pytest.mark.parametrize("declared", [{}, {"Content-Type": "application/json"}])
@pytest.mark.parametrize("encoding", ["utf-8", "latin-1", None])
@pytest.mark.parametrize(
    ("mark", "codec"),
    [
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (b"", "utf-16-le"),  # told by the NUL bytes ASCII leaves in UTF-16
        (b"", "utf-16-be"),
    ],
)
def test_json_that_shows_its_own_encoding(
    mark: bytes, codec: str, encoding: str | None, declared: dict[str, str]
) -> None:
    """This function checks that a byte-order mark and UTF-16 are read by both clients, whatever encoding is set."""
    body = mark + '{"message": "São Tomé"}'.encode(codec)
    value = {"message": "São Tomé"}
    assert _both_clients(200, body, encoding, declared) == ([value, value], [])
    message = "HTTP 400 for x: São Tomé"
    assert _both_clients(400, body, encoding, declared) == ([], [message, message])


@pytest.mark.parametrize(
    ("encoding", "name"),
    [
        ("latin-1", "São Tomé"),
        ("utf-8", "São Tomé"),
        ("gbk", "联通"),  # these bytes are also valid UTF-8, for another text
    ],
)
def test_response_encoding_is_that_of_json_too(encoding: str, name: str) -> None:
    """This function checks that both clients decode a JSON answer with response_encoding."""
    body = json.dumps({"name": name}, ensure_ascii=False).encode(encoding)
    value = {"name": name}
    assert _both_clients(200, body, encoding, {}) == ([value, value], [])


@pytest.mark.parametrize("encoding", ["latin-1", "utf-8"])
def test_response_encoding_is_that_of_an_error_answer_too(encoding: str) -> None:
    """This function checks that both clients find the message of a JSON error answer in response_encoding."""
    body = '{"message": "Código inválido"}'.encode(encoding)
    message = "HTTP 400 for x: Código inválido"
    assert _both_clients(400, body, encoding, {}) == ([], [message, message])


def test_json_in_the_wrong_encoding_reads_alike() -> None:
    """This function checks that bytes response_encoding cannot decode are replaced by both clients."""
    body = '{"name": "São"}'.encode("latin-1")
    value = {"name": "S\ufffdo"}
    assert _both_clients(200, body, "utf-8", {}) == ([value, value], [])


def test_text_that_is_not_json_is_shown_without_its_mark() -> None:
    """This function checks that a byte-order mark is left out of the messages that quote an answer."""
    page = codecs.BOM_UTF8 + b"<p>closed</p>"
    message = "Answer for x is not JSON: <p>closed</p>"
    assert _both_clients(200, page, "utf-8", {}) == ([], [message, message])
    message = "HTTP 404 for x: <p>closed</p>"
    assert _both_clients(404, page, "utf-8", {}) == ([], [message, message])


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


def test_cache_is_off_by_default() -> None:
    """This function checks that, without cache_dir, cache=True still sends every request."""
    session = _session(_resp(200, "1"), _resp(200, "2"))
    client = Example(session=session)
    assert client._cache is None
    assert client._send("GET", "x", cache=True).text == "1"
    assert client._send("GET", "x", cache=True).text == "2"


def test_cache_serves_get_answers(tmp_path: Path) -> None:
    """This function checks that a cached GET is answered from disk; the key is left out of file names."""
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
    """This function checks that cache_ttl=0 never hits; DEFAULT_CACHE_DIR resolves under the home."""
    session = _session(_resp(200, "1"), _resp(200, "2"))
    client = Example(session=session, cache_dir=tmp_path, cache_ttl=0)
    client._send("GET", "x", cache=True)
    assert client._send("GET", "x", cache=True).text == "2"
    default = Example(cache_dir=DEFAULT_CACHE_DIR)
    assert default._cache is not None
    assert default._cache.directory == home / ".cache" / LOGGER


def test_cache_deleted_while_a_client_lives_is_made_again(tmp_path: Path) -> None:
    """This function checks that a client whose cache folder was deleted fetches, stores and hits again."""
    folder = tmp_path / "cache"
    session = _session(_resp(200, "1"), _resp(200, "2"))
    client = Example(session=session, cache_dir=folder)
    client._send("GET", "x", cache=True)
    shutil.rmtree(folder)
    assert client._send("GET", "x", cache=True).text == "2"
    assert client._send("GET", "x", cache=True).text == "2"


@pytest.mark.parametrize("form", ["value", "pairs"])
def test_iterators_in_params_are_sent_whole_and_cached_apart(
    tmp_path: Path, form: str
) -> None:
    """This function checks that a generator is not used up by the log line or the key, nor keyed by its address."""

    def _params(codes: str) -> Any:
        """
        This function gives some codes in a form that can be read only once.

        Args:
            codes (str): The codes, one letter each.

        Returns:
            Any: The request's parameters.
        """
        if form == "value":
            return {"id": iter(codes)}
        return (("id", code) for code in codes)

    sent = [httpx.Response(200, text=str(n)) for n in range(2)]
    session, seen = _transport(*sent)
    client = AsyncExample(session=session, cache_dir=tmp_path / "async")

    async def _run() -> list[str]:
        """
        This function asks for two lists of codes, and for the first again.

        Returns:
            list[str]: The bodies.
        """
        return [
            (await client._send("GET", "x", params=_params(codes), cache=True)).text
            for codes in ("AB", "CD", "AB")
        ]

    assert asyncio.run(_run()) == ["0", "1", "0"]
    assert [request.url.query for request in seen] == [b"id=A&id=B", b"id=C&id=D"]

    fake = _session(_resp(200, "0"), _resp(200, "1"))
    sync = Example(session=fake, cache_dir=tmp_path / "sync")
    texts = [
        sync._send("GET", "x", params=_params(codes), cache=True).text
        for codes in ("AB", "CD", "AB")
    ]
    assert texts == ["0", "1", "0"]
    urls = [
        requests.Request("GET", url, params=options["params"]).prepare().url
        for _, url, options in fake.calls
    ]
    assert [str(url).partition("?")[2] for url in urls] == ["id=A&id=B", "id=C&id=D"]


def _refuse_to_store(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """
    This function makes every cache write fail, as when the entry stays in use on Windows.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patch after the test.
        path (str): The file the error names.
    """

    def _put(*_a: object, **_k: object) -> None:
        """This function raises instead of storing."""
        raise PermissionError(13, "Access is denied", path)

    monkeypatch.setattr(DiskCache, "put", _put)


def test_answer_that_cannot_be_cached_is_still_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a failed cache write is one warning without the key, not a lost answer."""
    client = Example(
        session=_session(_resp(200, "1"), _resp(200, "2")),
        cache_dir=tmp_path,
        api_key=KEY,
    )
    with monkeypatch.context() as patch:
        _refuse_to_store(patch, f"cache/{KEY}/entry.json")
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            assert client._send("GET", f"x/{KEY}", cache=True).text == "1"
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "The answer for x/*** could not be stored in the cache:"
        " [Errno 13] Access is denied: 'cache/***/entry.json'"
    )
    # Nothing was stored, so the next call asks again, and is cached.
    assert client._send("GET", f"x/{KEY}", cache=True).text == "2"
    assert client._send("GET", f"x/{KEY}", cache=True).text == "2"


def test_async_answer_that_cannot_be_cached_is_still_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that the async client returns such an answer too."""
    session, _ = _transport(httpx.Response(200, content=b"net"))
    client = AsyncExample(session=session, cache_dir=tmp_path)
    _refuse_to_store(monkeypatch, "entry.json")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert asyncio.run(client._send("GET", "x", cache=True)).text == "net"
    assert "could not be stored in the cache" in caplog.text


def test_cache_ignores_foreign_entries(tmp_path: Path) -> None:
    """This function checks that an entry that is not a stored answer is a miss."""
    client = Example(session=_session(_resp(200, "net")), cache_dir=tmp_path)
    assert client._cache is not None
    client._cache.put("https://api.example.org/v1/x", [], ["not", "an", "answer"])
    assert client._send("GET", "x", cache=True).text == "net"


@pytest.mark.parametrize(
    "entry",
    [
        {"rows": [1, 2]},
        {"status": "200", "headers": {}, "content": "", "url": "u"},
        {"status": True, "headers": {}, "content": "", "url": "u"},
        {"status": 200, "headers": [], "content": "", "url": "u"},
        {"status": 200, "headers": {"A": 1}, "content": "", "url": "u"},
        {"status": 200, "headers": {}, "content": 5, "url": "u"},
        {"status": 200, "headers": {}, "content": "not base64!", "url": "u"},
        {"status": 200, "headers": {}, "content": "", "url": None},
    ],
)
def test_cache_entry_in_another_format_is_a_miss(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, entry: dict[str, Any]
) -> None:
    """This function checks that an object without wrapkit's fields is a miss, logged, then overwritten."""
    client = Example(
        session=_session(_resp(200, "net"), _resp(200, "x")), cache_dir=tmp_path
    )
    assert client._cache is not None
    client._cache.put("https://api.example.org/v1/x", [], entry)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert client._send("GET", "x", cache=True, label="X").text == "net"
    assert "Cache entry for X is not a stored answer; treated as a miss" in caplog.text
    assert client._send("GET", "x", cache=True).text == "net"  # stored over it


def test_async_cache_entry_in_another_format_is_a_miss(tmp_path: Path) -> None:
    """This function checks that the async client treats such an entry as a miss too."""
    session, seen = _transport(httpx.Response(200, content=b"net"))
    client = AsyncExample(session=session, cache_dir=tmp_path)
    assert client._cache is not None
    client._cache.put("https://api.example.org/v1/x", [], {"rows": []})
    assert asyncio.run(client._send("GET", "x", cache=True)).text == "net"
    assert asyncio.run(client._send("GET", "x", cache=True)).text == "net"
    assert len(seen) == 1


# --------------------------------------------------------------------------- #
# Session ownership
# --------------------------------------------------------------------------- #


def test_close_only_an_owned_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that close() and the with block close the client's own session only."""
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
        (
            '{"error": true, "reason": "Bad date"}',
            '{"error": true, "reason": "Bad date"}',
        ),
        ('{"error": true, "message": "Not found"}', "Not found"),
        ('{"message": false, "detail": "nope"}', "nope"),
        ('{"error": {"message": true}, "errorCode": 7}', "7"),
        ('{"error": true}', '{"error": true}'),
        ('{"message": ["Invalid key."]}', '{"message": ["Invalid key."]}'),
        ('{"other": "x"}', '{"other": "x"}'),
        ("[1, 2]", "[1, 2]"),
        ("plain text", "plain text"),
        ("", "Teapot"),
    ],
)
def test_error_text(body: str, expected: str) -> None:
    """This function checks that the message comes from JSON fields, else the text, else the reason."""
    assert wk.error_text(_resp(418, body, reason="Teapot")) == expected


def test_error_text_limits_and_fallbacks() -> None:
    """This function checks that long text is cut; with nothing at all, 'no details'."""
    assert wk.error_text(_resp(500, "x" * 50), limit=10) == "x" * 10
    assert wk.error_text(_resp(500, "")) == "no details"
    assert wk.error_text(_resp(500, '{"code": "E1"}'), keys=("code",)) == "E1"
    reply = httpx.Response(502, content=b"")
    assert wk.error_text(reply) == "Bad Gateway"


def test_error_text_masks_before_cutting() -> None:
    """This function checks that a key straddling the cut is masked whole, not left half visible."""
    body = "a" * 290 + KEY + " tail"
    assert "sekret" in wk.error_text(_resp(401, body))
    masked = wk.error_text(_resp(401, body), redact=lambda t: t.replace(KEY, "***"))
    assert masked == "a" * 290 + "*** tail"
    client = HeaderKey(api_key=KEY, session=_session(_resp(401, body)))
    with pytest.raises(ExampleError) as raised:
        client._send("GET", "x")
    assert "sekret" not in str(raised.value)
    assert str(raised.value).endswith("*** tail")
    client = HeaderKey(api_key=KEY, session=_session(_resp(200, "b" * 190 + KEY)))
    with pytest.raises(ExampleError) as raised:
        client._decode_json(client._send("GET", "y"), "y")
    assert "sekret" not in str(raised.value)
    assert str(raised.value).endswith("b" * 190 + "***")


def test_is_challenge() -> None:
    """This function checks that a challenge is flagged by header, or by HTML words on 403/429/503."""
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
    This function builds an httpx client that answers from a script.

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
    """This function checks the URL, key-free log line, User-Agent, encoding, JSON, retries."""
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


#: Addresses and parameters: what is in the query and how requests writes it.
QUERIES: list[tuple[str, Any, str | None]] = [
    ("x", None, ""),
    ("x", {}, ""),
    ("x?", None, ""),
    ("x?page=2&geo=PT", None, "page=2&geo=PT"),
    ("x?page=2&geo=PT", {}, "page=2&geo=PT"),
    ("x?page=2&geo=PT", [("api_key", "K")], "page=2&geo=PT&api_key=K"),
    ("x?a=1&a=2", {"a": 3}, "a=1&a=2&a=3"),
    ("x", [("a", 1), ("b", 2), ("a", 3)], "a=1&b=2&a=3"),
    ("x", {"geo": ["PT", "ES"]}, "geo=PT&geo=ES"),
    ("x", [("geo", ["PT", "ES"])], "geo=PT&geo=ES"),
    ("x", [("geo", ("PT", None, 5))], "geo=PT&geo=5"),
    ("x", {"geo": []}, ""),
    ("x", {"start": None, "geo": "PT"}, "geo=PT"),
    ("x?a=1", {"start": None}, "a=1"),
    ("x?q=&flag", {"r": ""}, "q=&flag&r="),
    ("x", {"latest": True, "old": False, "n": 1.5}, "latest=True&old=False&n=1.5"),
    ("x", {"q": "a b+c&d=e#f%20/?"}, "q=a+b%2Bc%26d%3De%23f%2520%2F%3F"),
    ("x?q=a b+c", {"r": "d e"}, "q=a%20b+c&r=d+e"),
    ("x?q=São&r=%C3%A3", {"Município": "Évora"}, None),
    ("x?q=100%", {"p": "100%"}, "q=100%25&p=100%25"),
    ("x?q=5%zz", {"p": "%zz"}, "q=5%25zz&p=%25zz"),
    ("x?a=1;b=2", {"c": "3;4"}, "a=1;b=2&c=3%3B4"),
    ("x?a=1#part?b=2", {"c": 3}, "a=1&c=3"),
    ("x?$skip=5&f=a|b,c'd", {"$top": "a|b"}, "$skip=5&f=a%7Cb,c'd&%24top=a%7Cb"),
    ("x?q=a%7eb%2fc", {"r": "~"}, "q=a~b%2Fc&r=~"),
    ("x", {"raw": b"b c", "n": "1\n2"}, "raw=b+c&n=1%0A2"),
    ("x", [("", "v"), ("k", "")], "=v&k="),
    ("https://other.example/y?a=1", {"b": 2}, "a=1&b=2"),
]


@pytest.mark.parametrize(("path", "params", "expected"), QUERIES)
def test_both_clients_send_and_record_the_same_query(
    path: str, params: Any, expected: str | None
) -> None:
    """This function checks that the async client sends the query the sync one sends, and that both record it."""
    session, wire = _wired()
    client = Example(session=session)
    client._send("GET", path, params=params)
    transport, seen = _transport(httpx.Response(200))
    twin = AsyncExample(session=transport)
    asyncio.run(twin._send("GET", path, params=params))
    query = (wire.seen[0].path_url).partition("?")[2]
    assert seen[0].url.query.decode() == query
    assert seen[0].url.path == httpx.URL(str(wire.seen[0].url)).path
    if expected is not None:
        assert query == expected
    assert client.recorder is not None
    assert twin.recorder is not None
    (item,), (twin_item,) = client.recorder.retrievals(), twin.recorder.retrievals()
    assert (item.url, item.params) == (twin_item.url, twin_item.params)
    own = parse_qsl(path.partition("#")[0].partition("?")[2], keep_blank_values=True)
    named = [*own, *item.params]
    assert [p for p in named if p[0] != "api_key"] == [
        p for p in parse_qsl(query, keep_blank_values=True) if p[0] != "api_key"
    ]


def test_iterators_given_as_parameters_are_sent_and_recorded() -> None:
    """This function checks that parameters that can be read only once reach every attempt, the key and the record."""
    session, wire = _wired(_resp(503), _resp(200))
    client = Example(session=session)
    client._send("GET", "x", params={"id": map(str, range(3)), "a": 1})
    assert [r.path_url for r in wire.seen] == ["/v1/x?id=0&id=1&id=2&a=1"] * 2
    client._send("GET", "x", params=cast("Any", zip("ab", (1, 2), strict=True)))
    assert wire.seen[-1].path_url == "/v1/x?a=1&b=2"
    assert client.recorder is not None
    first, second = client.recorder.retrievals()
    assert first.params == (("id", "0"), ("id", "1"), ("id", "2"), ("a", "1"))
    assert second.params == (("a", "1"), ("b", "2"))


@pytest.mark.parametrize("body", [{"json": {"q": "GDP"}}, {"data": {"q": "GDP"}}])
def test_async_get_with_a_body(body: dict[str, Any]) -> None:
    """This function checks that an async GET sends its body, as the sync one does."""
    session, wire = _wired()
    Example(session=session)._send("GET", "x", **body)
    transport, seen = _transport(httpx.Response(200))
    asyncio.run(AsyncExample(session=transport)._send("GET", "x", **body))
    assert seen[0].method == "GET"
    sent, twin = wire.seen[0].body, seen[0].content
    if "json" in body:
        assert json.loads(cast("Any", sent)) == json.loads(twin) == body["json"]
    else:
        assert sent == twin.decode() == "q=GDP"


def test_async_client_keeps_the_parameters_of_its_httpx_client() -> None:
    """This function checks that parameters set on the ``httpx`` client are added, and give way to the request's own."""
    transport, seen = _transport(httpx.Response(200), httpx.Response(200))
    transport.params = httpx.QueryParams({"lang": "en", "v": "1"})
    client = AsyncExample(session=transport)
    asyncio.run(client._send("GET", "x?page=2", params={"lang": "pt"}))
    asyncio.run(client._send("GET", "x"))
    assert dict(seen[0].url.params) == {"lang": "pt", "v": "1", "page": "2"}
    assert dict(seen[1].url.params) == {"lang": "en", "v": "1"}


def test_parameter_forms_keep_their_cache_key(tmp_path: Path) -> None:
    """This function checks that lists, ``None`` and booleans are cached under the names they had in 0.11.8."""
    params = {"geo": ["PT", "ES"], "start": None, "latest": True}
    url = "https://api.example.org/v1/x"
    old = cache_key(url, list(params.items()), hidden=("api_key",))
    client = Example(session=_session(_resp(200, "1")), cache_dir=tmp_path)
    client._send("GET", "x", params=params, cache=True)
    twin = AsyncExample(session=_transport()[0], cache_dir=tmp_path)
    assert asyncio.run(twin._send("GET", "x", params=params, cache=True)).text == "1"
    assert [f.stem for f in tmp_path.iterdir()] == [old]


def test_async_post_and_session_retries(fresh: list[float]) -> None:
    """This function checks that retries='session' sends once; a POST body reaches the server."""
    session, seen = _transport(httpx.Response(503, text="busy"))
    client = AsyncExample(session=session, retries="session")
    with pytest.raises(ExampleError, match="HTTP 503 for items: busy"):
        asyncio.run(client._send("POST", "items", json={"a": 1}, data={"b": "2"}))
    assert len(seen) == 1
    assert fresh == []
    assert seen[0].method == "POST"


def test_async_transport_error_masks_the_key() -> None:
    """This function checks that an httpx transport error keeps its type and loses the key."""

    class Odd(httpx.HTTPError):
        """This class needs two arguments."""

        def __init__(self, a: str, b: str) -> None:
            """
            This method keeps both.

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
    """This function checks that GET answers are cached; a caller's own User-Agent is kept."""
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
        """This class leaves encodings alone."""

        response_encoding = None

    raw_session, _ = _transport(httpx.Response(200, content=b"x"))
    resp = asyncio.run(Raw(session=raw_session)._send("GET", "x"))
    assert resp.encoding == "utf-8"  # httpx's own default for undeclared text


def test_async_close_only_an_owned_client() -> None:
    """This function checks that aclose() closes the client's own httpx client only."""
    owned = AsyncExample()
    own_throttle = http.AsyncThrottle(None)
    assert AsyncExample(throttle=own_throttle)._throttle_for("x") is own_throttle

    async def _run() -> None:
        async with owned:
            assert not owned.session.is_closed

    asyncio.run(_run())
    assert owned.session.is_closed


class _Probe(Example):
    """This class checks that a subclass may add class attributes freely."""

    extra: ClassVar[int] = 1


def test_subclasses_share_one_filter_per_logger() -> None:
    """This function checks that classes with one logger and key parameters share their redaction filter."""
    assert _Probe._redact is Example._redact
    assert AsyncExample._redact is Example._redact
    assert wk.BaseClient._redact is not Example._redact


# --------------------------------------------------------------------------- #
# 0.7 hooks
# --------------------------------------------------------------------------- #

#: The cache key wrapkit 0.6 gave GET x?code=X (with the key left out).
GET_KEY_06 = "ca8a4e5d776994bc83b6f2049495c367f4e47451b5475895fd12cc3ad8da66b1"


class Keyless(wk.BaseClient):
    """This class is a client of an API without keys."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError


class HeaderKey(wk.BaseClient):
    """This class sends its optional key in a header."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_env: ClassVar[str | tuple[str, ...]] = "WK_TEST_KEY"
    key_header = "X-ClientId"


class AsyncHeaderKey(wk.AsyncBaseClient):
    """This class is the async twin of :class:`HeaderKey`."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_header = "X-ClientId"


class Typed(wk.BaseClient):
    """This class is a sync subclass typed against requests alone: no httpx, no cast."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError

    @override
    def _check(self, resp: requests.Response, label: str) -> None:
        """
        This method raises for an answer that is not ok.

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
        This method keeps ``null`` answers out of the cache.

        Args:
            resp (requests.Response): The answer.

        Returns:
            bool: Whether it is worth caching.
        """
        return resp.content != b"null"

    def value(self, name: str) -> object:
        """
        This method reads one value.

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
    """This class is an async subclass typed against httpx alone."""

    error_class = ExampleError

    @override
    def _check(self, resp: httpx.Response, label: str) -> None:
        """
        This method raises for an answer that is not a success.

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
    """This function checks that the repr names the key state only for classes that declare a key."""
    assert repr(Keyless()) == "Keyless(timeout=30.0)"
    assert repr(Keyless(timeout=2.5)) == "Keyless(timeout=2.5)"
    assert repr(HeaderKey(api_key=KEY)) == "HeaderKey(api_key=set, timeout=30.0)"
    assert repr(AsyncHeaderKey()) == "AsyncHeaderKey(api_key=unset, timeout=30.0)"

    class Lang(Keyless):
        """This class shows a setting of its own."""

        def _repr_fields(self) -> dict[str, object]:
            """
            This method adds the language.

            Returns:
                dict[str, object]: The fields.
            """
            return {**super()._repr_fields(), "lang": "pt"}

    assert repr(Lang()) == "Lang(timeout=30.0, lang='pt')"


class Tokened(HeaderKey):
    """This class calls its key ``token``, as its public parameter does."""

    key_repr_name = "token"


class AsyncTokened(AsyncHeaderKey):
    """This class is the async twin of :class:`Tokened`."""

    key_repr_name = "app_token"


def test_key_repr_name() -> None:
    """This function checks that key_repr_name renames the key's field; a keyless client still has none."""
    assert repr(Tokened(api_key=KEY)) == "Tokened(token=set, timeout=30.0)"
    assert repr(AsyncTokened()) == "AsyncTokened(app_token=unset, timeout=30.0)"
    assert KEY not in repr(Tokened(api_key=KEY))

    class Plain(Keyless):
        """This class names a key it does not declare."""

        key_repr_name = "token"

    assert repr(Plain()) == "Plain(timeout=30.0)"
    assert wk.BaseClient.key_repr_name == "api_key"


def test_force_user_agent() -> None:
    """This function checks that force_user_agent replaces a session's own agent; caller headers still win."""

    class Forced(Example):
        """This class always sends its own User-Agent."""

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


class Branded(Example):
    """This class puts its User-Agent on the session it creates."""

    session_user_agent = True


class AsyncBranded(AsyncExample):
    """This class is the async twin of :class:`Branded`."""

    session_user_agent = True


def test_session_user_agent() -> None:
    """This function checks that only a session the client creates gets the User-Agent in its headers."""
    owned = Branded()
    assert owned.session.headers["User-Agent"] == owned.user_agent
    mine = requests.Session()
    mine.headers["User-Agent"] = "mine/1"
    assert Branded(session=mine).session.headers["User-Agent"] == "mine/1"
    plain = Example()
    assert str(plain.session.headers["User-Agent"]).startswith("python-requests/")
    async_owned = AsyncBranded()
    assert async_owned.session.headers["User-Agent"] == async_owned.user_agent
    theirs = httpx.AsyncClient(headers={"User-Agent": "theirs/1"})
    assert AsyncBranded(session=theirs).session.headers["User-Agent"] == "theirs/1"
    assert AsyncExample().session.headers["User-Agent"].startswith("python-httpx/")
    assert not wk.BaseClient.session_user_agent


def test_typed_sync_subclass(tmp_path: Path) -> None:
    """This function checks that a subclass typed against requests checks, decodes and filters the cache."""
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
    """This function checks that an async subclass's _check takes an httpx answer."""
    session, _ = _transport(httpx.Response(404))
    client = AsyncTyped(session=session)
    with pytest.raises(ExampleError, match="x failed: Not Found"):
        asyncio.run(client._send("GET", "https://api.example.org/x", label="x"))


def test_header_key_is_sent_and_masked(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that key_header carries the key; caller headers win; logs and errors mask it."""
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
    """This function checks that the async client sends the key header too."""
    session, seen = _transport(httpx.Response(200))
    asyncio.run(AsyncHeaderKey(session=session, api_key=KEY)._send("GET", "x"))
    assert seen[0].headers["X-ClientId"] == KEY


class Authorized(HeaderKey):
    """This class sends its key in the ``Authorization`` header."""

    key_header = "Authorization"


@pytest.fixture
def netrc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    This function gives the test a ``.netrc`` with a password for two hosts.

    Args:
        tmp_path (Path): Where the file goes.
        monkeypatch (pytest.MonkeyPatch): Names it in the environment.
    """
    file = tmp_path / "netrc"
    hosts = ("api.example.org", "files.example.org")
    file.write_text("".join(f"machine {h} login me password pw\n" for h in hosts))
    monkeypatch.setenv("NETRC", str(file))


BASIC = "Basic bWU6cHc="  # me:pw


@pytest.mark.usefixtures("netrc")
def test_netrc_does_not_replace_the_key() -> None:
    """This function checks that a key sent in Authorization wins over .netrc, also after a redirect within the origin."""
    moved = _resp(302, headers={"Location": "/v1/moved"})
    away = _resp(302, headers={"Location": "https://files.example.org/f"})
    session, wire = _wired(moved, away, _resp(200, "ok"))
    client = Authorized(session=session, api_key=KEY)
    assert client._send("GET", "x").text == "ok"
    # On the other host the key is dropped and its own .netrc entry applies.
    assert [r.headers.get("Authorization") for r in wire.seen] == [KEY, KEY, BASIC]
    client._send("GET", "x", headers={"authorization": f"Bearer {KEY}"})
    assert wire.seen[-1].headers["Authorization"] == f"Bearer {KEY}"


@pytest.mark.usefixtures("netrc")
def test_netrc_still_signs_requests_without_a_key() -> None:
    """This function checks that .netrc, and an ``auth`` of the caller's session, work as with ``requests`` alone."""
    session, wire = _wired(_resp(302, headers={"Location": "/v1/moved"}))
    HeaderKey(session=session, api_key=KEY)._send("GET", "x")
    Authorized(session=session)._send("GET", "x")
    Authorized(session=session, api_key=KEY)._send("GET", "https://files.example.org/")
    assert [r.headers.get("Authorization") for r in wire.seen] == [BASIC] * 4
    assert wire.seen[0].headers["X-ClientId"] == KEY
    session.auth = ("own", "auth")
    Authorized(session=session, api_key=KEY)._send("GET", "x")
    assert wire.seen[-1].headers["Authorization"] == "Basic b3duOmF1dGg="


@pytest.mark.usefixtures("netrc")
def test_environment_proxy_is_used_next_to_netrc(
    wrapkit_http_server: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a request whose key .netrc must not replace still goes through the proxy of the environment."""
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, wrapkit_http_server.url)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    wrapkit_http_server.reply(200, "proxied")
    client = Authorized(api_key=KEY, base_url="http://api.example.org/v1")
    assert client._send("GET", "x").text == "proxied"
    (received,) = wrapkit_http_server.requests
    assert received.headers["Authorization"] == KEY


@pytest.mark.parametrize(
    ("bad", "sync_too"),
    [
        ("sekret-key\n123456", True),
        ("sekret-key\r\n123456", True),
        ("sekret-key\x00123456", True),
        ("sekret-key\x7f123456", True),
        ("\u201csekret-key-123456\u201d", True),  # curly quotes
        ("sekret-key-ção-1", False),  # Latin-1, which requests sends and httpx does not
        ("a\nb", True),  # too short to be masked
    ],
)
def test_key_that_no_header_can_hold_is_refused(bad: str, sync_too: bool) -> None:
    """This function checks that such a key is refused before anything is sent, without showing it."""
    session, wire = _wired()
    client = HeaderKey(session=session, api_key=bad)
    transport, seen = _transport(httpx.Response(200))
    twin = AsyncHeaderKey(session=transport, api_key=bad)
    with pytest.raises(ExampleError, match="cannot be sent in the header") as caught:
        asyncio.run(twin._send("GET", "x"))
    messages = [str(caught.value)]
    if sync_too:
        with pytest.raises(ExampleError, match="X-ClientId") as refused:
            client._send("GET", "x")
        messages.append(str(refused.value))
        with pytest.raises(ExampleError, match="Authorization"):
            client._send(
                "GET",
                "x",
                headers={"X-ClientId": "", "Authorization": f"Bearer {bad}"},
            )
        assert wire.seen == []
    else:
        client._send("GET", "x")
        assert wire.seen[0].headers["X-ClientId"] == bad
    assert seen == []
    for message in messages:
        assert "sekret" not in message
        assert "123456" not in message
        assert bad not in message


def test_key_with_a_line_break_is_no_matter_outside_a_header(tmp_path: Path) -> None:
    """This function checks that such a key is still sent as a parameter, and does not stop a replay."""
    session, wire = _wired(_resp(200, "ok"))
    bad = "sekret-key\n123456"
    client = Example(session=session, api_key=bad)
    client._send("GET", "x", params={"api_key": bad})
    assert wire.seen[0].path_url == "/v1/x?api_key=sekret-key%0A123456"
    HeaderKey(
        session=_session(_resp(200, "data")), snapshot=Snapshot(tmp_path, "record")
    )._send("GET", "x")
    replaying = HeaderKey(
        session=_session(), api_key=bad, snapshot=Snapshot(tmp_path, "replay")
    )
    assert replaying._send("GET", "x").text == "data"


class Tiered(Example):
    """This class has a higher limit, and its own budget, for callers with a key."""

    def _rate_limit(self) -> http.RateLimit | None:
        """
        This method chooses the limit by the key.

        Returns:
            http.RateLimit | None: The limit.
        """
        rate = 5.0 if self._api_key else 1.0
        return http.RateLimit(requests_per_second=rate)

    def _throttle_key(self) -> str | None:
        """
        This method keeps keyed and anonymous callers apart.

        Returns:
            str | None: The throttle key.
        """
        return "tiered-key" if self._api_key else "tiered-anon"


class AsyncTiered(AsyncExample):
    """This class is the async twin of :class:`Tiered`."""

    def _rate_limit(self) -> http.RateLimit | None:
        """
        This method chooses the limit by the key.

        Returns:
            http.RateLimit | None: The limit.
        """
        return http.RateLimit(requests_per_second=5.0 if self._api_key else 1.0)


def test_rate_limit_per_instance() -> None:
    """This function checks that _rate_limit and _throttle_key see the key; requests_per_second obeys it."""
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
    """This class is a throttle that counts its turns, sync and async."""

    def __init__(self) -> None:
        """This method starts with no turn."""
        super().__init__(None)
        self.turns = 0

    def wait(self) -> None:
        """This method counts a sync turn."""
        self.turns += 1

    async def await_turn(self) -> None:
        """This method counts an async turn."""
        self.turns += 1


def test_per_request_throttle() -> None:
    """This function checks that a throttle passed to _send replaces _throttle_for's for that request."""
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
    """This function checks that stream=True reaches requests, leaves the body unread and cannot cache."""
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


class _CutBody(io.RawIOBase):
    """This class is the body of an answer whose connection is cut after four bytes."""

    def stream(self, *args: Any, **kwargs: Any) -> Iterator[bytes]:  # ruff: ignore[unused-self] - a method of urllib3's answer
        """
        This method gives the body as ``urllib3`` does.

        Args:
            *args (Any): Ignored.
            **kwargs (Any): Ignored.

        Yields:
            bytes: The part that arrived.

        Raises:
            ProtocolError: Where the connection is cut; it quotes the key.
        """
        del args, kwargs
        yield b"part"
        msg = f"Connection broken: ?api_key={KEY}"
        raise ProtocolError(msg)


def _cut(status: int) -> requests.Response:
    """
    This function builds a streamed answer whose body breaks off.

    Args:
        status (int): HTTP status.

    Returns:
        requests.Response: The answer.
    """
    resp = _resp(status, reason="Broken")
    resp.raw = _CutBody()
    return resp


@pytest.mark.parametrize(
    "read",
    [
        lambda resp: list(resp.iter_content(2)),
        lambda resp: list(resp.iter_lines()),
        list,
        lambda resp: resp.content,
        lambda resp: resp.text,
    ],
)
def test_cut_download_is_the_wrappers_error(
    read: Callable[[requests.Response], object],
) -> None:
    """This function checks that a connection cut while the caller reads the file goes through _transport_error."""
    client = Wrapping(session=_session(_cut(200)), api_key=KEY)
    with pytest.raises(ExampleError, match="Request to file failed") as caught:
        read(client._send("GET", "x", label="file", stream=True))
    assert KEY not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    plain = Example(session=_session(_cut(200)), api_key=KEY)
    with pytest.raises(requests.exceptions.ChunkedEncodingError) as raised:
        read(plain._send("GET", "x", stream=True))
    assert str(raised.value) == "Connection broken: ?api_key=***"
    chained = Chained(session=_session(_cut(200)), api_key=KEY)
    with pytest.raises(requests.exceptions.ChunkedEncodingError) as linked:
        read(chained._send("GET", "x", stream=True))
    assert isinstance(linked.value.__cause__, wk.TransportCause)


def test_download_delivers_what_arrived_before_the_cut() -> None:
    """This function checks that the parts of a file that arrived reach the caller before the error."""
    resp = Wrapping(session=_session(_cut(200)))._send("GET", "x", stream=True)
    parts = resp.iter_content(4)
    assert next(parts) == b"part"
    with pytest.raises(ExampleError):
        next(parts)


def test_streamed_answer_is_used_like_any_other() -> None:
    """This function checks reading an answer nothing else refers to, a pickled copy, and a session's own class."""
    client = Example(session=_session(_resp(200, b"abcd"), _resp(200, b"abcd")))
    assert list(client._send("GET", "x", stream=True).iter_content(2)) == [b"ab", b"cd"]
    sent = pickle.dumps(client._send("GET", "x", stream=True))
    copied = pickle.loads(sent)  # ruff: ignore[suspicious-pickle-usage] - our own object
    assert type(copied) is requests.Response
    assert copied.content == b"abcd"

    class Own(requests.Response):
        """This class is the answer of a session that has its own."""

    own = Own()
    own.status_code = 200
    own.raw = io.BytesIO(b"abcd")
    resp = Example(session=_session(own))._send("GET", "x", stream=True)
    assert type(resp) is Own
    assert resp.content == b"abcd"


def test_unread_download_is_let_go() -> None:
    """This function checks that the client leaves no cycle that would hold a dropped answer's connection."""
    resp = Example(session=_session(_resp(200, b"x")))._send("GET", "x", stream=True)
    gone = weakref.ref(resp)
    gc.disable()
    try:
        del resp
        assert gone() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("record", [False, True])
def test_cut_error_answer_keeps_its_status(tmp_path: Path, *, record: bool) -> None:
    """This function checks that a streamed error answer cut in its body still raises error_class with the status."""
    snapshot = Snapshot(tmp_path, "record") if record else None
    client = Wrapping(session=_session(_cut(404)), snapshot=snapshot)
    with pytest.raises(ExampleError, match=r"^HTTP 404 for x: part$"):
        client._send("GET", "x", stream=True)
    assert list(tmp_path.rglob("*.json")) == []  # half an answer is not archived


@pytest.mark.parametrize("record", [False, True])
def test_cut_answer_is_never_taken_for_a_whole_one(
    tmp_path: Path, *, record: bool
) -> None:
    """This function checks an error answer _check lets pass, and a file read only to archive it."""

    class Tolerant(Wrapping):
        """This class reads a 404 as an empty answer."""

        @override
        def _check(self, resp: requests.Response, label: str) -> None:
            """
            This method reads the answer and accepts it.

            Args:
                resp (requests.Response): The answer.
                label (str): Its name.
            """
            assert resp.status_code == 200 or resp.text == "part"

    snapshot = Snapshot(tmp_path, "record") if record else None
    statuses = (404, 200) if record else (404,)
    for status in statuses:
        client = Tolerant(session=_session(_cut(status)), snapshot=snapshot)
        with pytest.raises(ExampleError, match="Request to x failed"):
            client._send("GET", "x", stream=True)
    assert list(tmp_path.rglob("*.json")) == []


def test_connection_cut_by_a_server(wrapkit_http_server: ScriptedServer) -> None:
    """This function checks both clients against a server that closes the connection in the middle of an answer."""
    cut = {"Content-Length": "100", "Connection": "close"}
    url = wrapkit_http_server.url
    client = Wrapping(base_url=url, max_retries=0)
    wrapkit_http_server.reply(500, "part", headers=cut)
    with pytest.raises(ExampleError, match=r"^HTTP 500 for x: "):
        client._send("GET", "x", stream=True)
    with pytest.raises(ExampleError, match="Request to x failed"):
        client._send("GET", "x")
    wrapkit_http_server.reply(200, "part", headers=cut)
    resp = client._send("GET", "x", stream=True)
    with pytest.raises(ExampleError, match="Request to x failed"):
        list(resp.iter_content(1024))

    async def _run() -> None:
        """This function sends one request."""
        async with AsyncWrapping(base_url=url, max_retries=0) as twin:
            await twin._send("GET", "x")

    for status in (200, 500):
        wrapkit_http_server.reply(status, "part", headers=cut)
        with pytest.raises(ExampleError, match="Request to x failed"):
            asyncio.run(_run())


def test_get_cache_keys_are_those_of_0_6(tmp_path: Path) -> None:
    """This function checks that a GET entry keeps the file name wrapkit 0.6 gave it."""
    session = _session(_resp(200, "1"))
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    url = "https://api.example.org/v1/x"
    pairs = [("code", "X"), ("api_key", KEY)]
    assert client._cache_key("GET", url, pairs, None) == GET_KEY_06
    assert client._cache_key("GET", url, pairs, b"") == GET_KEY_06
    client._send("GET", "x", params=pairs, cache=True)
    assert [f.name for f in tmp_path.iterdir()] == [f"{GET_KEY_06}.json"]


def test_post_cache_is_keyed_by_the_body(tmp_path: Path) -> None:
    """This function checks that a POST is cached per method, URL, parameters and body, without the key."""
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


def test_get_cache_is_keyed_by_the_body(tmp_path: Path) -> None:
    """This function checks that two GETs with different bodies do not share an answer."""
    session = _session(*(_resp(200, str(n)) for n in range(3)))
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    for _ in range(2):
        assert client._send("GET", "q", json={"a": 1}, cache=True).text == "0"
        assert client._send("GET", "q", json={"a": 2}, cache=True).text == "1"
        assert client._send("GET", "q", cache=True).text == "2"
    keyed = client._send("GET", "q", json={"a": 1, "api_key": KEY}, cache=True)
    assert keyed.text == "0"


def test_redirects_not_followed_are_cached_apart(tmp_path: Path) -> None:
    """This function checks that the redirect itself never answers a request that follows it, or the reverse."""
    session = _session(
        _resp(302, headers={"Location": "https://x.test/"}), _resp(200, "page")
    )
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    pairs = [("code", "X")]
    for _ in range(2):
        for follow, status in ((False, 302), (True, 200), (None, 200)):
            resp = client._send(
                "GET", "x", params=pairs, allow_redirects=follow, cache=True
            )
            assert resp.status_code == status
    assert f"{GET_KEY_06}.json" in {f.name for f in tmp_path.iterdir()}


def test_form_values_json_does_not_know_are_keyed_by_their_text(
    tmp_path: Path,
) -> None:
    """This function checks that a form body with a date, a Decimal or a numpy number is cached by its values."""

    class Scope(enum.Flag):
        """This class is a flag: its members are made of members, without end."""

        READ = 1
        WRITE = 2

    session = _session(*(_resp(200, str(n)) for n in range(8)))
    client = Example(session=session, cache_dir=tmp_path)
    forms: list[dict[str, Any]] = [
        {"day": dt.date(2026, 1, 1)},
        {"day": dt.date(2026, 1, 2)},
        {"p": Decimal("1.50")},
        {"n": np.int64(1)},
        {"n": np.arange(1100)},
        {"n": np.where(np.arange(1100) == 550, 0, np.arange(1100))},
        {"s": Scope.READ},
        {"s": Scope.READ | Scope.WRITE},
    ]
    for _ in range(2):
        for number, form in enumerate(forms):
            answer = client._send("POST", "q", data=form, cache=True)
            assert answer.text == str(number)
    assert client._send("POST", "q", data={"day": "2026-01-01"}, cache=True).text == "0"


def test_cache_key_hook_runs_only_with_a_cache(tmp_path: Path) -> None:
    """This function checks that _cache_key is not called without a cache; a key it returns is checked."""

    class Unsafe(Example):
        """This class returns a key that would leave the directory."""

        @override
        def _cache_key(
            self,
            method: str,
            url: str,
            pairs: list[tuple[str, Any]],
            body: object,
        ) -> str:
            """
            This method returns a path.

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
    """This function checks that Set-Cookie headers are not stored, and are dropped from 0.6 entries."""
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
    """This function checks that a key sent as a query parameter is not written to the cache with the URL."""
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
    """This function checks that a URL with none of the key parameters comes back as it was."""
    url = "https://api.example.org/v1/x?a=1&b=%20"
    assert wk._without_params(url, ("api_key",)) == url
    assert wk._without_params(url, ()) == url


def test_async_post_cache(tmp_path: Path) -> None:
    """This function checks that the async client caches POST answers by body and skips uncacheable ones."""

    class Skips(AsyncExample):
        """This class keeps empty answers out of the cache."""

        @override
        def _cacheable(self, resp: httpx.Response) -> bool:
            """
            This method refuses empty answers.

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
    """This function checks that log_label names the request line; label the retry lines; the hook sees the body."""
    bodies: list[object] = []

    class Rpc(Example):
        """This class records the bodies it announces."""

        def _announce(
            self,
            method: str,
            label: str,
            pairs: list[tuple[str, Any]],
            body: object = None,
        ) -> None:
            """
            This method records the body, then logs as usual.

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
    """This function checks that the async client logs the request line under log_label."""
    session, _ = _transport(httpx.Response(200))
    client = AsyncExample(session=session)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        asyncio.run(client._send("GET", "x", log_label="the x"))
    assert "GET the x" in caplog.text
    assert "HTTP 200 for x" in caplog.text


# --------------------------------------------------------------------------- #
# 0.8 hooks and options
# --------------------------------------------------------------------------- #


class Backoff(Example):
    """This class takes its backoff base from the constructor, as some wrappers do."""

    def __init__(
        self, *, backoff_base: float = 2.0, **options: Unpack[wk.ClientOptions]
    ) -> None:
        """
        This method keeps the base, then sets the client up.

        Args:
            backoff_base (float): Waits are 1, base, base**2, ...
            **options (Unpack[wk.ClientOptions]): The client's options.
        """
        self.backoff_base = backoff_base
        super().__init__(**options)

    @override
    def _retry_policy(self) -> http.RetryPolicy:
        """
        This method builds the policy from the instance's base.

        Returns:
            http.RetryPolicy: Exact waits growing by the base, without a cap.
        """
        return http.RetryPolicy(
            max_retries=3,
            growth=self.backoff_base,
            jitter=False,
            max_wait=math.inf,
        )


def test_retry_policy_hook_sees_the_instance(fresh: list[float]) -> None:
    """This function checks that _retry_policy reads attributes set before super().__init__."""
    session = _session(_resp(500), _resp(500), _resp(500), _resp(200))
    client = Backoff(backoff_base=3.0, session=session)
    assert client._send("GET", "x").status_code == 200
    assert fresh == [1.0, 3.0, 9.0]
    assert client._policy.growth == 3.0


def test_retry_options_win_over_the_hook() -> None:
    """This function checks that max_retries and retries='session' still apply to a custom policy."""
    assert Backoff(max_retries=0)._policy.max_retries == 0
    assert Backoff(max_retries=7)._policy.max_retries == 7
    session_mode = Backoff(retries="session", backoff_base=5.0)._policy
    assert (session_mode.max_retries, session_mode.growth) == (0, 5.0)
    assert Example()._retry_policy() == Example.retry_policy
    assert Example(max_retries=2)._retry_policy().max_retries == 2
    assert Example(retries="session")._retry_policy().max_retries == 0


def test_stable_attributes_keep_their_names_and_types(tmp_path: Path) -> None:
    """This function checks that _policy, _throttle and _cache are readable on both clients."""
    sync = Example(cache_dir=tmp_path)
    assert isinstance(sync._policy, http.RetryPolicy)
    assert isinstance(sync._throttle, http.Throttle)
    assert not isinstance(sync._throttle, http.AsyncThrottle)
    assert isinstance(sync._cache, DiskCache)
    assert Example()._cache is None
    asynchronous = AsyncExample(cache_dir=tmp_path)
    assert isinstance(asynchronous._policy, http.RetryPolicy)
    assert isinstance(asynchronous._throttle, http.AsyncThrottle)
    assert isinstance(asynchronous._cache, DiskCache)
    assert AsyncExample()._cache is None
    for client in (sync, asynchronous):
        assert {"_policy", "_throttle", "_cache"} <= set(vars(client))


THROTTLED = {"error": {"code": 429, "message": "Too many requests. Retry after 3 sec"}}


def _throttled_wait(text: str) -> float | None:
    """
    This function reads the wait out of a throttling error reported in a 200 answer.

    Args:
        text (str): The answer's body.

    Returns:
        float | None: The seconds asked for, or ``None``.
    """
    try:
        body = json.loads(text)
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("code") == 429:
        return float(str(error["message"]).split()[-2])
    return None


class InBand(Example):
    """This class reads throttling reported inside a 200 answer."""

    @override
    def _retry_answer(self, resp: requests.Response, attempt: int) -> float | None:
        """
        This method retries a throttled 200 after the wait it names.

        Args:
            resp (requests.Response): The answer.
            attempt (int): The attempt that got it.

        Returns:
            float | None: The wait, or ``None``.
        """
        return _throttled_wait(resp.text)


class AsyncInBand(AsyncExample):
    """This class is the async twin of :class:`InBand`."""

    @override
    def _retry_answer(self, resp: httpx.Response, attempt: int) -> float | None:
        """
        This method retries a throttled 200 after the wait it names.

        Args:
            resp (httpx.Response): The answer.
            attempt (int): The attempt that got it.

        Returns:
            float | None: The wait, or ``None``.
        """
        return _throttled_wait(resp.text)


def test_retry_answer_hook(
    fresh: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a throttled 200 is retried after its wait; the default hook retries nothing."""
    throttled = json.dumps(THROTTLED)
    session = _session(_resp(200, throttled), _resp(200, '{"ok": 1}'))
    client = InBand(session=session)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        resp = client._send("GET", "x", label="series X")
    assert client._decode_json(resp, "x") == {"ok": 1}
    assert fresh == [3.0]
    assert "Retrying GET series X in 3.0s (attempt 2/5): HTTP 200" in caplog.text
    capped = _session(_resp(200, throttled), _resp(200, throttled))
    last = InBand(session=capped, max_retries=1)._send("GET", "x")
    assert json.loads(last.text) == THROTTLED  # no retry left: returned as is
    assert len(capped.calls) == 2
    plain = _session(_resp(200, throttled))
    assert Example(session=plain)._send("GET", "x").status_code == 200
    assert Example()._retry_answer(_resp(200, throttled), 1) is None


def test_async_retry_answer_hook(fresh: list[float]) -> None:
    """This function checks that the async hook may read the text; the answer is still returned encoded."""
    latin = {"Content-Type": "text/plain; charset=iso-8859-1"}
    session, seen = _transport(
        httpx.Response(200, json=THROTTLED),
        httpx.Response(200, content="é".encode(), headers=latin),
    )
    resp = asyncio.run(AsyncInBand(session=session)._send("GET", "x"))
    assert len(seen) == 2
    assert fresh == [3.0]
    assert resp.encoding == "utf-8"
    assert resp.text == "é"


class Picky(Example):
    """This class retries a transport error once only, whatever the policy allows."""

    @override
    def _retry_error(self, exc: BaseException, attempt: int) -> bool:
        """
        This method allows the first retry only.

        Args:
            exc (BaseException): The error.
            attempt (int): The attempt that raised it.

        Returns:
            bool: Whether to retry.
        """
        return attempt == 1 and KEY not in str(exc)


class AsyncPicky(AsyncExample):
    """This class is the async twin of :class:`Picky`."""

    @override
    def _retry_error(self, exc: BaseException, attempt: int) -> bool:
        """
        This method allows the first retry only.

        Args:
            exc (BaseException): The error.
            attempt (int): The attempt that raised it.

        Returns:
            bool: Whether to retry.
        """
        return attempt == 1


def test_retry_error_hook(fresh: list[float]) -> None:
    """This function checks that _retry_error may refuse a retry the policy allows; the default allows it."""
    error = requests.ConnectionError("down")
    session = _session(error, error, _resp(200))
    with pytest.raises(requests.ConnectionError):
        Picky(session=session)._send("GET", "x")
    assert len(session.calls) == 2
    assert len(fresh) == 1
    keyed = _session(requests.ConnectionError(f"down ?api_key={KEY}"), _resp(200))
    with pytest.raises(requests.ConnectionError, match=r"api_key=\*\*\*"):
        Picky(session=keyed, api_key=KEY)._send("GET", "x")
    again = _session(error, error, _resp(200))
    assert Example(session=again)._send("GET", "x").status_code == 200
    assert Example()._retry_error(error, 1)


def test_async_retry_error_hook(fresh: list[float]) -> None:
    """This function checks that the async client asks _retry_error too."""
    session, seen = _transport(
        httpx.ConnectError("x"), httpx.ConnectError("x"), httpx.Response(200)
    )
    with pytest.raises(httpx.ConnectError):
        asyncio.run(AsyncPicky(session=session)._send("GET", "x"))
    assert len(seen) == 2
    assert len(fresh) == 1


class Worded(Example):
    """This class logs retries in its own words, and records the events."""

    retry_policy = http.RetryPolicy(jitter=False)

    def __init__(self, **options: Unpack[wk.ClientOptions]) -> None:
        """
        This method starts with no event.

        Args:
            **options (Unpack[wk.ClientOptions]): The client's options.
        """
        super().__init__(**options)
        self.events: list[http.RetryEvent] = []

    @override
    def _on_retry(self, event: http.RetryEvent) -> None:
        """
        This method records the event and logs it.

        Args:
            event (http.RetryEvent): The retry.
        """
        self.events.append(event)
        self.logger.warning(
            "%s failed (%s); trying again in %ss", event.label, event.reason, event.wait
        )


def test_on_retry_hook(fresh: list[float], caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the default logs today's line; an override gets the secret-free events."""
    default = Example(
        session=_session(_resp(503, headers={"Retry-After": "2"}), _resp())
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        default._send("GET", "x", params={"api_key": KEY}, label="x")
    assert caplog.messages == ["Retrying GET x in 2.0s (attempt 2/5): HTTP 503"]
    caplog.clear()
    error = requests.ConnectionError(f"refused /x?api_key={KEY}")
    session = _session(_resp(503, headers={"Retry-After": "2"}), error, _resp())
    client = Worded(session=session, api_key=KEY)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        client._send("POST", "x", params={"api_key": KEY}, label="item 1")
    assert [(e.method, e.label, e.reason, e.status) for e in client.events] == [
        ("POST", "item 1", "HTTP 503", 503),
        ("POST", "item 1", "ConnectionError", None),
    ]
    assert client.events[1].error is error
    assert client.events[1].attempt == 3
    assert caplog.messages == [
        "item 1 failed (HTTP 503); trying again in 2.0s",
        "item 1 failed (ConnectionError); trying again in 2.0s",
    ]
    assert KEY not in caplog.text


def test_async_on_retry_hook(
    fresh: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that the async client logs the same default line through _on_retry."""
    session, _ = _transport(httpx.ReadTimeout("slow"), httpx.Response(200))
    client = AsyncExample(session=session)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(client._send("GET", "x"))
    assert len(caplog.messages) == 1
    assert caplog.messages[0].startswith("Retrying GET x in ")
    assert caplog.messages[0].endswith("(attempt 2/5): ReadTimeout")


class Metered(Example):
    """This class counts every answer, as a usage meter would."""

    def __init__(self, **options: Unpack[wk.ClientOptions]) -> None:
        """
        This method starts with no answer.

        Args:
            **options (Unpack[wk.ClientOptions]): The client's options.
        """
        super().__init__(**options)
        self.answers: list[tuple[int, int]] = []

    @override
    def _on_answer(self, resp: requests.Response, attempt: int) -> None:
        """
        This method records the answer.

        Args:
            resp (requests.Response): The answer.
            attempt (int): The attempt that got it.
        """
        self.answers.append((resp.status_code, attempt))


class AsyncMetered(AsyncExample):
    """This class is the async twin of :class:`Metered`."""

    answers: ClassVar[list[tuple[int, int]]] = []

    @override
    def _on_answer(self, resp: httpx.Response, attempt: int) -> None:
        """
        This method records the answer.

        Args:
            resp (httpx.Response): The answer.
            attempt (int): The attempt that got it.
        """
        self.answers.append((resp.status_code, attempt))


def test_on_answer_hook(tmp_path: Path) -> None:
    """This function checks that _on_answer sees retried and final answers, not cache hits."""
    session = _session(_resp(503), _resp(502), _resp(200, "{}"))
    client = Metered(session=session, cache_dir=tmp_path)
    client._send("GET", "x", cache=True)
    client._send("GET", "x", cache=True)  # a cache hit
    assert client.answers == [(503, 1), (502, 2), (200, 3)]
    Example()._on_answer(_resp(), 1)  # the default does nothing


def test_async_on_answer_hook() -> None:
    """This function checks that the async client passes every answer to _on_answer."""
    AsyncMetered.answers.clear()
    session, _ = _transport(httpx.Response(429), httpx.Response(200))
    asyncio.run(AsyncMetered(session=session)._send("GET", "x"))
    assert AsyncMetered.answers == [(429, 1), (200, 2)]


class Sized(Example):
    """This class logs each answer's size on the answer line; none for a 204."""

    @override
    def _describe_answer(
        self, resp: requests.Response, label: str, seconds: float
    ) -> str | None:
        """
        This method words the answer line with the size of the body.

        Args:
            resp (requests.Response): The answer.
            label (str): Name of the request.
            seconds (float): Seconds the attempt took.

        Returns:
            str | None: The line, or ``None`` for a 204.
        """
        if resp.status_code == 204:
            return None
        return f"HTTP {resp.status_code} for {label}: {len(resp.content)} bytes"


class AsyncSized(AsyncExample):
    """This class is the async twin of :class:`Sized`."""

    @override
    def _describe_answer(
        self, resp: httpx.Response, label: str, seconds: float
    ) -> str | None:
        """
        This method words the answer line with the size of the body.

        Args:
            resp (httpx.Response): The answer.
            label (str): Name of the request.
            seconds (float): Seconds the attempt took.

        Returns:
            str | None: The line, or ``None`` for a 204.
        """
        if resp.status_code == 204:
            return None
        return f"HTTP {resp.status_code} for {label}: {len(resp.content)} bytes"


def _answer_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """
    This function returns the DEBUG answer lines logged so far.

    Args:
        caplog (pytest.LogCaptureFixture): The captured records.

    Returns:
        list[str]: The lines starting with ``HTTP``.
    """
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and r.getMessage().startswith("HTTP ")
    ]


def test_describe_answer_hook(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the default answer line is 0.8's; an override words it or drops it."""
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        Example(session=_session(_resp(200)))._send("GET", "x", label="series X")
        Sized(session=_session(_resp(503, "busy"), _resp(200, "é")))._send("GET", "y")
        Sized(session=_session(_resp(204)))._send("GET", "z")
    lines = _answer_lines(caplog)
    assert len(lines) == 3
    assert re.fullmatch(r"HTTP 200 for series X in \d+\.\d\ds", lines[0])
    assert lines[1:] == ["HTTP 503 for y: 4 bytes", "HTTP 200 for y: 2 bytes"]
    assert Example()._describe_answer(_resp(404), "x", 1.234) == (
        "HTTP 404 for x in 1.23s"
    )


def test_async_describe_answer_hook(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the async client words its answer lines through the hook too."""
    session, _ = _transport(httpx.Response(200, content=b"abc"), httpx.Response(204))
    client = AsyncSized(session=session)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        asyncio.run(client._send("GET", "a"))
        asyncio.run(client._send("GET", "b"))
    assert _answer_lines(caplog) == ["HTTP 200 for a: 3 bytes"]


class Refusing(Example):
    """This class sends nothing when asked for a negative number of retries."""

    @override
    def _no_attempts(self, label: str) -> Exception | None:
        """
        This method refuses the request.

        Args:
            label (str): Name of the request.

        Returns:
            Exception | None: The wrapper's error.
        """
        return ExampleError(f"{label}: no answer after retries")


class AsyncRefusing(AsyncExample):
    """This class is the async twin of :class:`Refusing`."""

    @override
    def _no_attempts(self, label: str) -> Exception | None:
        """
        This method refuses the request.

        Args:
            label (str): Name of the request.

        Returns:
            Exception | None: The wrapper's error.
        """
        return ExampleError(f"{label}: no answer after retries")


def test_no_attempts_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that a negative count sends once by default; _no_attempts can refuse instead."""
    once = _session(_resp(503, b"busy"), _resp(200))
    with pytest.raises(ExampleError, match="HTTP 503"):
        Example(session=once, max_retries=-1)._send("GET", "x")
    assert len(once.calls) == 1
    session = _session(_resp(200))
    throttle = _CountingThrottle()
    client = Refusing(
        session=session, max_retries=-1, throttle=throttle, cache_dir=tmp_path
    )
    reads: list[object] = []
    assert client._cache is not None
    monkeypatch.setattr(client._cache, "get", lambda *a, **k: reads.append(a))
    with pytest.raises(ExampleError, match="series X: no answer after retries"):
        client._send("GET", "x", label="series X", cache=True)
    assert (session.calls, throttle.turns, reads) == ([], 0, [])
    assert Refusing(session=session, max_retries=0)._send("GET", "x").status_code == 200
    asession, seen = _transport(httpx.Response(200))
    with pytest.raises(ExampleError, match="x: no answer"):
        asyncio.run(AsyncRefusing(session=asession, max_retries=-1)._send("GET", "x"))
    assert seen == []
    asyncio.run(AsyncExample(session=asession, max_retries=-1)._send("GET", "x"))
    assert len(seen) == 1


class _TimeoutMixin:
    """This class is a wrapper's mixin that declares the timeout as 0.7 typed it."""

    default_timeout: ClassVar[float] = 60.0


class Mixed(_TimeoutMixin, Example):
    """This class combines the mixin with the client: mypy checks the types agree."""


def _seconds(timeout: float) -> float:
    """
    This function takes a timeout typed as a plain number, as wrapper helpers do.

    Args:
        timeout (float): Seconds.

    Returns:
        float: The same seconds.
    """
    return timeout


def test_timeout_keeps_its_0_7_type() -> None:
    """This function checks that the timeout stays a float: mixins and float parameters still type-check."""
    client = Mixed()
    assert _seconds(client.timeout) == 60.0
    assert client.connect_timeout is None
    session = _session(_resp())
    Example(session=session, timeout=12.0)._send("GET", "x")
    assert session.calls[0][2]["timeout"] == 12.0  # no pair without connect_timeout


def test_connect_timeout_on_the_sync_client() -> None:
    """This function checks that connect_timeout sends (connect, read) to requests; repr shows it."""
    session = _session(_resp())
    client = Example(session=session, timeout=120.0, connect_timeout=10.0)
    client._send("GET", "x")
    assert session.calls[0][2]["timeout"] == (10.0, 120.0)
    assert repr(client) == "Example(api_key=unset, timeout=120.0, connect_timeout=10.0)"
    assert repr(Example()) == "Example(api_key=unset, timeout=30.0)"

    class Quick(Example):
        """This class has a connect timeout of its own."""

        default_connect_timeout = 5.0

    assert Quick()._request_timeout() == (5.0, 30.0)
    assert Quick(connect_timeout=None).connect_timeout == 5.0
    assert Quick(connect_timeout=2.0)._request_timeout() == (2.0, 30.0)


def test_connect_timeout_on_the_async_client() -> None:
    """This function checks that the async client sends httpx.Timeout(timeout, connect=connect_timeout)."""
    session, seen = _transport(httpx.Response(200), httpx.Response(200))
    client = AsyncExample(session=session, timeout=120.0, connect_timeout=10.0)
    assert client._httpx_timeout() == httpx.Timeout(120.0, connect=10.0)
    asyncio.run(client._send("GET", "x"))
    assert seen[0].extensions["timeout"] == {
        "connect": 10.0,
        "read": 120.0,
        "write": 120.0,
        "pool": 120.0,
    }
    assert repr(client) == (
        "AsyncExample(api_key=unset, timeout=120.0, connect_timeout=10.0)"
    )
    plain = AsyncExample(session=session, timeout=7.0)
    assert plain._httpx_timeout() == 7.0
    asyncio.run(plain._send("GET", "x"))
    assert seen[1].extensions["timeout"]["read"] == 7.0
    assert seen[1].extensions["timeout"]["connect"] == 7.0


class Chosen(Example):
    """This class picks its limit from a constructor argument."""

    def __init__(
        self, *, fast: bool = False, **options: Unpack[wk.ClientOptions]
    ) -> None:
        """
        This method sets the limit, then the client.

        Args:
            fast (bool): Use the higher limit.
            **options (Unpack[wk.ClientOptions]): The client's options.
        """
        self.rate_limit = http.RateLimit(requests_per_second=5.0 if fast else 1.0)
        super().__init__(**options)


class AsyncChosen(AsyncExample):
    """This class is the async twin of :class:`Chosen`."""

    def __init__(
        self, *, fast: bool = False, **options: Unpack[wk.AsyncClientOptions]
    ) -> None:
        """
        This method sets the limit, then the client.

        Args:
            fast (bool): Use the higher limit.
            **options (Unpack[wk.AsyncClientOptions]): The client's options.
        """
        self.rate_limit = http.RateLimit(requests_per_second=5.0 if fast else 1.0)
        super().__init__(**options)


def test_rate_limit_set_on_the_instance() -> None:
    """This function checks that an instance's rate_limit drives its throttle; the class keeps its own."""
    assert Chosen(fast=True)._throttle.interval == 0.2
    assert Chosen()._throttle.interval == 1.0
    with pytest.raises(http.RateLimitError):
        Chosen(requests_per_second=2.0)
    assert Chosen.rate_limit is None
    assert AsyncChosen(fast=True)._throttle.interval == 0.2
    assert AsyncChosen()._throttle.interval == 1.0


def test_register_secret_masks_logs_and_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that a second secret is masked in log lines, errors and _mask, like the key."""
    client_id = "client-id-0123456789"
    body = json.dumps({"message": f"client {client_id} is not allowed"})
    session = _session(_resp(403, body))
    client = HeaderKey(session=session, api_key=KEY)
    client._register_secret(client_id)
    client._register_secret(None)
    client._register_secret("")
    assert "" not in client._redact.secrets
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        client.logger.warning("sent %s and %s", KEY, client_id)
        with pytest.raises(ExampleError) as caught:
            client._send("GET", "x")
    assert str(caught.value) == "HTTP 403 for x: client *** is not allowed"
    assert "sent *** and ***" in caplog.text
    assert client_id not in caplog.text
    assert client._mask(f"id={client_id}&key={KEY}") == "id=***&key=***"
    assert Example()._mask("?api_key=abc&q=1") == "?api_key=***&q=1"


def test_session_setter_owns_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that an owned session is closed when replaced; an assigned one never is."""
    client = Example()
    owned = client.session
    closed: list[bool] = []
    monkeypatch.setattr(owned, "close", lambda: closed.append(True))
    client.session = client.session  # the same session: nothing happens
    assert closed == []
    first = _session(_resp(), agent="mine/1")
    client.session = first
    assert closed == [True]
    assert cast("Any", client.session) is first
    client._send("GET", "x")
    assert "headers" not in first.calls[0][2]  # its own User-Agent is kept
    second = _session(_resp())
    client.session = second
    client.close()
    assert not first.closed
    assert not second.closed
    client._send("GET", "x")
    assert second.calls[0][2]["headers"] == {"User-Agent": client.user_agent}


def test_async_session_setter() -> None:
    """This function checks that the async setter refuses to drop an open owned client; others are kept open."""
    client = AsyncExample()
    owned = client.session
    client.session = owned  # the same client: nothing happens
    given, seen = _transport(httpx.Response(200))
    with pytest.raises(RuntimeError, match="await aclose"):
        client.session = given
    asyncio.run(client.aclose())
    client.session = given
    assert client.session is given
    asyncio.run(client._send("GET", "x"))
    assert seen[0].headers["User-Agent"] == client.user_agent
    other, _ = _transport()
    client.session = other
    asyncio.run(client.aclose())
    assert not given.is_closed
    assert not other.is_closed


def _redirecting() -> tuple[list[str], httpx.MockTransport]:
    """
    This function builds a transport that redirects /x to /y.

    Returns:
        tuple[list[str], httpx.MockTransport]: The paths requested and the
        transport.
    """
    paths: list[str] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/x"):
            return httpx.Response(302, headers={"Location": "/v1/y"})
        return httpx.Response(200)

    return paths, httpx.MockTransport(_handle)


def test_allow_redirects() -> None:
    """This function checks that allow_redirects reaches requests, and httpx as follow_redirects."""
    session = _session(_resp(), _resp())
    client = Example(session=session)
    client._send("GET", "x", allow_redirects=False)
    client._send("GET", "x")
    assert session.calls[0][2]["allow_redirects"] is False
    assert "allow_redirects" not in session.calls[1][2]
    paths, transport = _redirecting()
    following = httpx.AsyncClient(transport=transport, follow_redirects=True)
    aclient = AsyncExample(session=following)
    assert (
        asyncio.run(aclient._send("GET", "x", allow_redirects=False)).status_code == 302
    )
    assert asyncio.run(aclient._send("GET", "x")).status_code == 200
    stay = httpx.AsyncClient(transport=transport)
    staying = AsyncExample(session=stay)
    assert asyncio.run(staying._send("GET", "x")).status_code == 302
    assert (
        asyncio.run(staying._send("GET", "x", allow_redirects=True)).status_code == 200
    )
    assert paths == ["/v1/x", "/v1/x", "/v1/y", "/v1/x", "/v1/x", "/v1/y"]


class PlainAgent(Example):
    """This class sends a plain product/version User-Agent."""

    @override
    def _user_agent(self) -> str:
        """
        This method builds the plain User-Agent.

        Returns:
            str: ``name/version (+url)``.
        """
        return "example-client/1.2 (+https://example.org/project)"


class AsyncPlainAgent(AsyncExample):
    """This class is the async twin of :class:`PlainAgent`."""

    @override
    def _user_agent(self) -> str:
        """
        This method builds the plain User-Agent.

        Returns:
            str: ``name/version (+url)``.
        """
        return "example-client/1.2 (+https://example.org/project)"


def test_user_agent_hook() -> None:
    """This function checks that _user_agent sets self.user_agent, which every request sends."""
    plain = "example-client/1.2 (+https://example.org/project)"
    assert Example().user_agent == Example()._user_agent()
    assert Example().user_agent.startswith("Mozilla/5.0 (compatible; wrapkit/")
    session = _session(_resp())
    client = PlainAgent(session=session)
    assert client.user_agent == plain
    client._send("GET", "x")
    assert session.calls[0][2]["headers"] == {"User-Agent": plain}
    assert client._headers(None, b"python-requests/2") == {"User-Agent": plain}
    transport, seen = _transport(httpx.Response(200))
    asyncio.run(AsyncPlainAgent(session=transport)._send("GET", "x"))
    assert seen[0].headers["User-Agent"] == plain


class Linear(Example):
    """This class retries with a linear backoff, from a policy subclass."""

    @override
    def _retry_policy(self) -> http.RetryPolicy:
        """
        This method uses the linear policy.

        Returns:
            http.RetryPolicy: Waits of 1.5, 3, 4.5, ... seconds.
        """

        class _Linear(http.RetryPolicy):
            """This class waits backoff * attempt."""

            def wait(
                self,
                attempt: int,
                status: int | None = None,
                retry_after: str | None = None,
            ) -> float:
                """
                This method returns a linear backoff.

                Args:
                    attempt (int): The attempt that failed.
                    status (int | None): Its status.
                    retry_after (str | None): Its Retry-After header.

                Returns:
                    float: Seconds to wait.
                """
                del status, retry_after  # no server wait in this example
                return self.backoff * attempt

        return _Linear(backoff=1.5)


def test_linear_backoff_through_the_retry_policy_hook(fresh: list[float]) -> None:
    """This function checks that a RetryPolicy subclass from _retry_policy sets every wait, options kept."""
    session = _session(_resp(500), _resp(503), _resp(502), _resp(200))
    client = Linear(session=session, max_retries=3)
    assert client._send("GET", "x").status_code == 200
    assert fresh == [1.5, 3.0, 4.5]
    assert type(client._policy).__name__ == "_Linear"


class Patient(Example):
    """This class words the give-up warning itself."""

    @override
    def _on_give_up(self, event: http.GiveUpEvent) -> None:
        """
        This method logs the limit too.

        Args:
            event (http.GiveUpEvent): What the server asked for.
        """
        self.logger.warning(
            "%s: asked to wait %ss, longer than %gs; not retrying",
            event.label,
            event.seconds,
            event.max_retry_after,
        )


def test_on_give_up_hook(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the default logs today's line; an override words its own."""
    long_wait = {"Retry-After": "300"}
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        with pytest.raises(ExampleError):
            Example(session=_session(_resp(429, headers=long_wait)))._send("GET", "x")
        with pytest.raises(ExampleError):
            Patient(session=_session(_resp(429, headers=long_wait)))._send("GET", "y")
        session, _ = _transport(httpx.Response(503, headers=long_wait))
        with pytest.raises(ExampleError):
            asyncio.run(AsyncExample(session=session)._send("GET", "z"))
    assert caplog.messages == [
        (
            "x: server asks to retry after 300s, longer than the retry policy "
            "allows; not retrying"
        ),
        "y: asked to wait 300.0s, longer than 120s; not retrying",
        (
            "z: server asks to retry after 300s, longer than the retry policy "
            "allows; not retrying"
        ),
    ]


def test_on_give_up_hook_on_the_last_attempt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    This function checks that, with give_up_on_last, the hook gets last=True on the last attempt.

    Without it (a 0.8 override) the hook is not called, and nothing is logged.
    """
    long_wait = {"Retry-After": "300"}
    seen: list[http.GiveUpEvent] = []

    class Noting(Example):
        """This class notes a give-up, as a client that words it in _check would."""

        give_up_on_last = True

        @override
        def _on_give_up(self, event: http.GiveUpEvent) -> None:
            """
            This method keeps the event.

            Args:
                event (http.GiveUpEvent): The give-up.
            """
            seen.append(event)

    class Older(Example):
        """This class is a 0.8 override that warns: not called on the last attempt by default."""

        @override
        def _on_give_up(self, event: http.GiveUpEvent) -> None:
            """
            This method warns, as a 0.8 override did, without looking at ``event.last``.

            Args:
                event (http.GiveUpEvent): The give-up.
            """
            self.logger.warning("gave up on %s", event.label)

    client = Example(session=_session(_resp(429, headers=long_wait)), max_retries=0)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        with pytest.raises(ExampleError):
            client._send("GET", "x")
        session, _ = _transport(httpx.Response(503, headers=long_wait))
        with pytest.raises(ExampleError):
            asyncio.run(AsyncExample(session=session, max_retries=0)._send("GET", "z"))
        noting = Noting(session=_session(_resp(429, headers=long_wait)), max_retries=0)
        with pytest.raises(ExampleError):
            noting._send("GET", "y")
        old_style = Older(
            session=_session(_resp(429, headers=long_wait)), max_retries=0
        )
        with pytest.raises(ExampleError):
            old_style._send("GET", "w")
    assert caplog.messages == []
    assert seen == [http.GiveUpEvent("y", "300", 300.0, 120.0, last=True)]


class _Headerless:
    """This class is a test double of an answer with a status and nothing else, as wrappers write them."""

    status_code = 503
    encoding = "utf-8"


def test_last_answer_headers_are_not_read_without_a_hook() -> None:
    """This function checks that, as in 0.8, a last retryable answer's headers need give_up_on_last to be read."""

    class Lenient(Example):
        """This class hands every answer back."""

        @override
        def _check(self, resp: requests.Response, label: str) -> None:
            """
            This method accepts the answer.

            Args:
                resp (requests.Response): The answer.
                label (str): Its name.
            """

    double = _Headerless()
    once = Lenient(session=_session(double), max_retries=0)
    assert cast("object", once._send("GET", "x")) is double
    by_session = Lenient(session=_session(double), retries="session")
    assert cast("object", by_session._send("GET", "x")) is double
    plain = http.get_with_retries(
        _session(double), "u", policy=http.RetryPolicy(max_retries=0)
    )
    assert cast("object", plain) is double


def test_default_on_give_up_warns_unless_last(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that an override that calls the default gets its warning, and silence when last."""
    client = Example()
    event = http.GiveUpEvent("x", "300", 300.0, 120.0)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        client._on_give_up(dataclasses.replace(event, last=True))
        client._on_give_up(event)
    assert caplog.messages == [
        (
            "x: server asks to retry after 300s, longer than the retry policy "
            "allows; not retrying"
        )
    ]


class EachAttempt(Example):
    """This class logs the request line before every attempt."""

    announce_each_attempt = True


class AsyncEachAttempt(AsyncExample):
    """This class is the async twin of :class:`EachAttempt`."""

    announce_each_attempt = True


def _request_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """
    This function returns the DEBUG request lines logged so far.

    Args:
        caplog (pytest.LogCaptureFixture): The captured records.

    Returns:
        list[str]: The request lines (those starting with a method).
    """
    return [m for m in caplog.messages if m.startswith(("GET ", "POST "))]


class _AnnouncingMixin:
    """This class is a wrapper mixin that annotates the setting as 0.8 typed it."""

    announce_each_attempt: ClassVar[bool] = True


class MixedEachAttempt(_AnnouncingMixin, Example):
    """This class type-checks only while the setting keeps its 0.8 type (mypy runs on tests)."""


class EachAttemptAndKinds(Example):
    """This class sets both: logging before every attempt wins."""

    announce_each_attempt = True
    announce_retry_kinds: ClassVar[frozenset[http.RetryKind]] = frozenset({"answer"})


def test_announce_each_attempt_wins_over_retry_kinds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that, with both set, and through a mixin, every attempt is announced."""
    for cls in (EachAttemptAndKinds, MixedEachAttempt):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            cls(session=_session(_resp(503), _resp(200)))._send("GET", "x")
        assert len(_request_lines(caplog)) == 2


def test_announce_each_attempt(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that the request line comes once per attempt, after the throttle; once on a hit."""
    order: list[str] = []
    throttle = _CountingThrottle()
    throttle.wait = lambda: order.append("throttle")  # type: ignore[method-assign]
    session = _session(_resp(503), _resp(200, "{}"))
    client = EachAttempt(session=session, throttle=throttle, cache_dir=tmp_path)
    monkeypatch.setattr(
        client, "_announce", lambda *a: order.append(f"announce {a[1]}")
    )
    client._send("GET", "x", label="series X", cache=True)
    assert order == ["throttle", "announce series X"] * 2
    order.clear()
    client._send("GET", "x", label="series X", cache=True)  # a cache hit
    assert order == ["announce series X"]
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        Example(session=_session(_resp(503), _resp(200)))._send(
            "GET", "a", params={"q": 1}
        )
        EachAttempt(session=_session(_resp(503), _resp(200)))._send(
            "POST", "b", params={"api_key": KEY}
        )
    assert _request_lines(caplog) == [
        "GET a q=1",
        "POST b ",
        "POST b ",
    ]
    assert KEY not in caplog.text


def test_async_announce_each_attempt(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that the async client announces every attempt too."""
    session, _ = _transport(httpx.Response(500), httpx.Response(200))
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        asyncio.run(
            AsyncEachAttempt(session=session)._send("GET", "x", log_label="lbl")
        )
    assert _request_lines(caplog) == ["GET lbl ", "GET lbl "]


class Blocked(Example):
    """
    This class waits out a 60-second block after a 429, as if the request were new.

    5xx answers and transport errors are retried within ``max_retries``; a
    429 restarts that count, within an answer budget of the same size, and
    is followed by a fresh request line.
    """

    retry_policy = http.RetryPolicy(
        statuses=frozenset({500, 502, 503, 504}), jitter=False
    )
    announce_retry_kinds: ClassVar[frozenset[http.RetryKind]] = frozenset({"answer"})

    @override
    def _retry_policy(self) -> http.RetryPolicy:
        """
        This method gives the 429 retries a budget of their own.

        Returns:
            http.RetryPolicy: The policy, ``answer_retries`` as ``max_retries``.
        """
        policy = super()._retry_policy()
        return dataclasses.replace(policy, answer_retries=policy.max_retries)

    @override
    def _retry_answer(
        self, resp: requests.Response, attempt: int
    ) -> http.AnswerRetry | None:
        """
        This method retries a 429 after the block, as a fresh request.

        Args:
            resp (requests.Response): The answer.
            attempt (int): The attempt that got it.

        Returns:
            http.AnswerRetry | None: The retry for a 429, else ``None``.
        """
        if resp.status_code != 429:
            return None
        return http.AnswerRetry(60.0, restart=True)

    @override
    def _on_retry(self, event: http.RetryEvent) -> None:
        """
        This method words the 429 retries in the wrapper's own line.

        Args:
            event (http.RetryEvent): The retry.
        """
        if event.kind != "answer":
            super()._on_retry(event)
            return
        self.logger.warning(
            "%s blocked; retrying in %.0fs (attempt %d/%d)",
            event.label,
            event.wait,
            event.attempt,
            event.attempts,
        )


class AsyncBlocked(AsyncExample):
    """This class is the async twin of :class:`Blocked`, without its own retry line."""

    retry_policy = http.RetryPolicy(
        statuses=frozenset({500, 502, 503, 504}), jitter=False, answer_retries=2
    )
    announce_retry_kinds: ClassVar[frozenset[http.RetryKind]] = frozenset({"answer"})

    @override
    def _retry_answer(
        self, resp: httpx.Response, attempt: int
    ) -> http.AnswerRetry | None:
        """
        This method retries a 429 after the block, as a fresh request.

        Args:
            resp (httpx.Response): The answer.
            attempt (int): The attempt that got it.

        Returns:
            http.AnswerRetry | None: The retry for a 429, else ``None``.
        """
        if resp.status_code != 429:
            return None
        return http.AnswerRetry(60.0, restart=True)


def test_answer_retries_restart_and_announce(
    fresh: list[float], caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """This function checks that a 429 starts the 5xx count afresh, with a new request line; 5xx do not."""
    session = _session(_resp(503), _resp(429), _resp(503), _resp(503), _resp(200))
    client = Blocked(session=session, max_retries=2, cache_dir=tmp_path)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert client._send("GET", "x", params={"q": 1}).status_code == 200
    assert fresh == [1.0, 60.0, 1.0, 2.0]
    assert _request_lines(caplog) == ["GET x q=1", "GET x q=1"]
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        "Retrying GET x in 1.0s (attempt 2/3): HTTP 503",
        "x blocked; retrying in 60s (attempt 2/3)",
        "Retrying GET x in 1.0s (attempt 2/3): HTTP 503",
        "Retrying GET x in 2.0s (attempt 3/3): HTTP 503",
    ]
    caplog.clear()
    used_up = _session(_resp(429), _resp(429), _resp(200, "{}"), _resp(200))
    client = Blocked(session=used_up, max_retries=1, cache_dir=tmp_path)
    with pytest.raises(ExampleError, match="HTTP 429 for x"):
        client._send("GET", "x")
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        client._send("GET", "y", cache=True)
        client._send("GET", "y", cache=True)  # a hit: announced once
    assert _request_lines(caplog) == ["GET y ", "GET y "]
    assert len(used_up.calls) == 3


def test_announce_retry_kinds_empty(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that an empty announce_retry_kinds announces once per _send, as the default does."""

    class Once(Example):
        """This class names no retry kind."""

        announce_retry_kinds: ClassVar[frozenset[http.RetryKind]] = frozenset()

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        Once(session=_session(_resp(503), _resp(200)))._send("GET", "x")
    assert _request_lines(caplog) == ["GET x "]


def test_async_answer_retries_restart_and_announce(
    fresh: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that the async client restarts and announces after an answer retry too."""
    session, seen = _transport(
        httpx.Response(500),
        httpx.Response(429),
        httpx.Response(500),
        httpx.Response(429),
        httpx.Response(429),
    )
    client = AsyncBlocked(session=session, max_retries=1)
    with (
        caplog.at_level(logging.DEBUG, logger=LOGGER),
        pytest.raises(ExampleError, match="HTTP 429 for x"),
    ):
        asyncio.run(client._send("GET", "x"))
    assert len(seen) == 5
    assert fresh == [1.0, 60.0, 1.0, 60.0]
    assert _request_lines(caplog) == ["GET x "] * 3
    assert "(attempt 2/3): HTTP 429" in caplog.text


def test_retry_policy_for_one_request(fresh: list[float]) -> None:
    """This function checks that a retry_policy passed to _send replaces _policy for that request only."""
    one_shot = http.RetryPolicy(max_retries=1, backoff=5.0, jitter=False)
    session = _session(_resp(503), _resp(503), _resp(503), _resp(200))
    client = Example(session=session)
    with pytest.raises(ExampleError, match="HTTP 503"):
        client._send("GET", "x", retry_policy=one_shot)
    assert len(session.calls) == 2
    assert fresh == [5.0]
    assert client._send("GET", "x").status_code == 200  # back to _policy
    assert client._policy == Example.retry_policy
    capped = _session(_resp(503), _resp(503), _resp(200))
    with pytest.raises(ExampleError):
        Example(session=capped, max_retries=0)._send("GET", "x", retry_policy=one_shot)
    with pytest.raises(ExampleError):
        Example(session=capped, retries="session")._send(
            "GET", "x", retry_policy=one_shot
        )
    assert len(capped.calls) == 2  # one request each: the options still win
    refused = _session(_resp(200))
    with pytest.raises(ExampleError, match="no answer after retries"):
        Refusing(session=refused)._send(
            "GET", "x", retry_policy=http.RetryPolicy(max_retries=-1)
        )
    assert refused.calls == []


def test_async_retry_policy_for_one_request(fresh: list[float]) -> None:
    """This function checks that the async _send takes a retry_policy too, with the options applied."""
    session, seen = _transport(
        httpx.Response(500), httpx.Response(500), httpx.Response(500)
    )
    client = AsyncExample(session=session)
    policy = http.RetryPolicy(max_retries=1, backoff=4.0, jitter=False)
    with pytest.raises(ExampleError, match="HTTP 500"):
        asyncio.run(client._send("GET", "x", retry_policy=policy))
    assert (len(seen), fresh) == (2, [4.0])
    capped = AsyncExample(session=session, max_retries=0)
    with pytest.raises(ExampleError):
        asyncio.run(capped._send("GET", "x", retry_policy=policy))
    assert len(seen) == 3


class Live(Backoff):
    """This class reads its backoff base for every request."""

    live_retry_policy = True


class AsyncLive(AsyncExample):
    """This class reads its retry count for every request."""

    live_retry_policy = True
    tries: ClassVar[int] = 2

    @override
    def _retry_policy(self) -> http.RetryPolicy:
        """
        This method builds the policy from the class's count.

        Returns:
            http.RetryPolicy: Exact waits, ``tries`` retries.
        """
        return http.RetryPolicy(max_retries=self.tries, jitter=False)


def test_live_retry_policy(fresh: list[float]) -> None:
    """This function checks that a changed attribute applies to the next request; retry_policy still wins."""
    script = [_resp(500), _resp(500), _resp(200)]
    Live(backoff_base=3.0, session=_session(*script))._send("GET", "x")
    assert fresh == [1.0, 3.0]
    live = Live(backoff_base=3.0, session=_session(*script))
    live.backoff_base = 5.0
    fresh.clear()
    live._send("GET", "x")
    assert fresh == [1.0, 5.0]
    assert live._policy.growth == 3.0  # the rules built at construction
    capped = Live(session=_session(_resp(500), _resp(500)), max_retries=1)
    with pytest.raises(ExampleError):
        capped._send("GET", "x")  # the max_retries option still applies
    one_shot = http.RetryPolicy(max_retries=0)
    with pytest.raises(ExampleError):
        Live(session=_session(_resp(500)))._send("GET", "x", retry_policy=one_shot)
    stale = Backoff(backoff_base=3.0, session=_session(*script))
    stale.backoff_base = 5.0
    fresh.clear()
    stale._send("GET", "x")
    assert fresh == [1.0, 3.0]  # off by default: the policy of construction


def test_async_live_retry_policy(fresh: list[float]) -> None:
    """This function checks that the async client rebuilds the policy per request too."""
    session, seen = _transport(*[httpx.Response(500)] * 5)
    client = AsyncLive(session=session)
    with pytest.raises(ExampleError):
        asyncio.run(client._send("GET", "x"))
    assert len(seen) == 3
    AsyncLive.tries = 1
    try:
        with pytest.raises(ExampleError):
            asyncio.run(client._send("GET", "x"))
    finally:
        AsyncLive.tries = 2
    assert len(seen) == 5
    assert client._policy.max_retries == 2


class Wrapping(Example):
    """This class wraps transport failures in its own error, as some wrappers promise."""

    @override
    def _transport_error(self, exc: BaseException, label: str) -> BaseException:
        """
        This method builds the wrapper's error.

        Args:
            exc (BaseException): The library's error.
            label (str): Name of the request.

        Returns:
            BaseException: The wrapper's error, its message masked.
        """
        return ExampleError(self._mask(f"Request to {label} failed: {exc}"))


class AsyncWrapping(AsyncExample):
    """This class is the async twin of :class:`Wrapping`."""

    @override
    def _transport_error(self, exc: BaseException, label: str) -> BaseException:
        """
        This method builds the wrapper's error.

        Args:
            exc (BaseException): The library's error.
            label (str): Name of the request.

        Returns:
            BaseException: The wrapper's error, its message masked.
        """
        return ExampleError(self._mask(f"Request to {label} failed: {exc}"))


def test_transport_error_hook() -> None:
    """This function checks that the default raises the masked copy; an override raises its own error."""
    error = requests.ConnectionError(f"refused /x?api_key={KEY}")
    client = Wrapping(session=_session(error), api_key=KEY, max_retries=0)
    with pytest.raises(ExampleError) as caught:
        client._send("GET", "x", label="series X")
    assert str(caught.value) == "Request to series X failed: refused /x?api_key=***"
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    default = Example(api_key=KEY)
    copy = default._transport_error(requests.Timeout(f"t {KEY}"), "x")
    assert type(copy) is requests.Timeout
    assert str(copy) == "t ***"
    other = default._transport_error(OSError(f"o {KEY}"), "x")
    assert type(other) is requests.RequestException
    assert str(other) == "o ***"


def test_async_transport_error_hook() -> None:
    """This function checks that the async client lets _transport_error choose the error too."""
    session, _ = _transport(httpx.ConnectError(f"refused ?api_key={KEY}"))
    client = AsyncWrapping(session=session, api_key=KEY, max_retries=0)
    with pytest.raises(
        ExampleError, match=r"^Request to x failed: refused \?api_key=\*\*\*$"
    ):
        asyncio.run(client._send("GET", "x"))
    default = AsyncExample(api_key=KEY)
    copy = default._transport_error(httpx.ReadTimeout(f"t {KEY}"), "x")
    assert type(copy) is httpx.ReadTimeout
    assert str(copy) == "t ***"
    other = default._transport_error(OSError(f"o {KEY}"), "x")
    assert type(other) is httpx.HTTPError
    assert str(other) == "o ***"


class Chained(Example):
    """This class keeps a masked copy of a transport error's causes."""

    chain_transport_cause = True


class AsyncChained(AsyncExample):
    """This class is the async twin of :class:`Chained`."""

    chain_transport_cause = True


class ChainedWrapping(Wrapping):
    """This class raises its own error, from the masked causes."""

    chain_transport_cause = True


def _connection_failure() -> tuple[requests.ConnectionError, list[BaseException]]:
    """
    This function builds the chain ``requests`` raises for a refused connection.

    ``requests`` raises its ``ConnectionError`` while handling urllib3's
    ``MaxRetryError`` (its context), which is raised from the
    ``NewConnectionError``, itself raised from the socket's error. Each
    level quotes the key.

    Returns:
        tuple[requests.ConnectionError, list[BaseException]]: The error and
        every level of its chain, outermost first.
    """
    url = f"/v1/x?api_key={KEY}"
    refused = ConnectionRefusedError(111, f"refused {KEY}")
    new = NewConnectionError(cast("Any", None), f"no connection for {url}")
    new.__cause__ = refused
    exhausted = MaxRetryError(cast("Any", None), url, new)
    exhausted.__cause__ = new
    error = requests.ConnectionError(exhausted)
    error.__context__ = exhausted
    return error, [error, exhausted, new, refused]


def _causes(error: BaseException) -> list[wk.TransportCause]:
    """
    This function follows an error's ``__cause__`` chain.

    Args:
        error (BaseException): The error raised.

    Returns:
        list[wk.TransportCause]: Its causes, nearest first.
    """
    found: list[wk.TransportCause] = []
    link = error.__cause__
    while link is not None:
        assert isinstance(link, wk.TransportCause)
        found.append(link)
        link = link.__cause__
    return found


def test_transport_cause_chain_is_masked() -> None:
    """This function checks that every level of a nested chain is copied with the key masked, and only copied."""
    error, levels = _connection_failure()
    client = Chained(session=_session(error), api_key=KEY, max_retries=0)
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x", params=[("api_key", KEY)])
    raised = caught.value
    chain = _causes(raised)
    assert [c.type_name for c in chain] == [
        "urllib3.exceptions.MaxRetryError",
        "urllib3.exceptions.NewConnectionError",
        "ConnectionRefusedError",
    ]
    assert str(chain[2]) == "ConnectionRefusedError: [Errno 111] refused ***"
    assert "api_key=***" in chain[0].message
    for link in chain:
        assert KEY not in str(link)
        assert str(link) == f"{link.type_name}: {link.message}"
        assert link.__traceback__ is None
        assert link.__context__ is None
        assert all(isinstance(v, str) for v in vars(link).values())
        assert link.args == (str(link),)
        referents = gc.get_referents(link)
        assert not any(ref is level for ref in referents for level in levels)
    copy = pickle.loads(pickle.dumps(chain[1]))  # ruff: ignore[suspicious-pickle-usage] - our own object
    assert (copy.type_name, copy.message) == (chain[1].type_name, chain[1].message)
    assert KEY not in str(raised)
    text = "".join(traceback.format_exception(raised))
    assert KEY not in text
    assert "NewConnectionError: None: no connection for /v1/x?api_key=***" in text


def test_transport_cause_depth_loops_and_default() -> None:
    """This function checks that there are at most five causes, loops end, and an error without one is copied itself."""
    deep: BaseException = OSError("level 0")
    for level in range(1, 9):
        outer = OSError(f"level {level}")
        outer.__cause__ = deep
        deep = outer
    top = requests.ConnectionError("top")
    top.__cause__ = deep
    with pytest.raises(requests.ConnectionError) as caught:
        Chained(session=_session(top), max_retries=0)._send("GET", "x")
    assert [c.message for c in _causes(caught.value)] == [
        f"level {n}" for n in range(8, 3, -1)
    ]
    first, second = OSError("a"), OSError("b")
    first.__cause__, second.__cause__ = second, first
    looped = requests.ConnectionError("looped")
    looped.__cause__ = first
    back = requests.ConnectionError("back")
    back.__context__ = second
    second.__context__ = back
    with pytest.raises(requests.ConnectionError) as caught:
        Chained(session=_session(looped), max_retries=0)._send("GET", "x")
    assert [c.message for c in _causes(caught.value)] == ["a", "b"]
    plain = requests.Timeout(f"slow ?api_key={KEY}")
    hidden = requests.ConnectionError("hidden context")
    hidden.__context__ = OSError(KEY)
    hidden.__suppress_context__ = True
    client = Chained(session=_session(plain, hidden), api_key=KEY, max_retries=0)
    with pytest.raises(requests.Timeout) as slow:
        client._send("GET", "x")
    assert [str(c) for c in _causes(slow.value)] == [
        "requests.exceptions.Timeout: slow ?api_key=***"
    ]
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x")
    assert [str(c) for c in _causes(caught.value)] == [
        "requests.exceptions.ConnectionError: hidden context"
    ]
    error, _ = _connection_failure()
    with pytest.raises(requests.ConnectionError) as caught:
        Example(session=_session(error), max_retries=0)._send("GET", "x")
    assert caught.value.__cause__ is None  # off by default: 0.8's "from None"
    assert caught.value.__suppress_context__
    assert not wk.BaseClient.chain_transport_cause


def test_transport_cause_under_the_wrappers_error() -> None:
    """This function checks that an error from _transport_error is raised from the masked causes too."""
    error, _ = _connection_failure()
    client = ChainedWrapping(session=_session(error), api_key=KEY, max_retries=0)
    with pytest.raises(ExampleError) as caught:
        client._send("GET", "x")
    assert len(_causes(caught.value)) == 3
    assert KEY not in "".join(traceback.format_exception(caught.value))


def test_transport_error_keeps_no_context() -> None:
    """This function checks that the original is neither the cause nor the context of the error raised."""
    error, _ = _connection_failure()
    with pytest.raises(requests.ConnectionError) as plain:
        Example(session=_session(error), api_key=KEY, max_retries=0)._send("GET", "x")
    assert plain.value.__cause__ is None
    assert plain.value.__context__ is None
    error, _ = _connection_failure()
    with pytest.raises(requests.ConnectionError) as chained:
        Chained(session=_session(error), api_key=KEY, max_retries=0)._send("GET", "x")
    assert isinstance(chained.value.__cause__, wk.TransportCause)
    assert chained.value.__context__ is None
    session, _ = _transport(httpx.ConnectError(f"refused ?api_key={KEY}"))
    with pytest.raises(httpx.ConnectError) as async_plain:
        asyncio.run(AsyncExample(session=session, max_retries=0)._send("GET", "x"))
    assert async_plain.value.__cause__ is None
    assert async_plain.value.__context__ is None
    session, _ = _transport(httpx.ConnectError("refused"))
    with pytest.raises(httpx.ConnectError) as async_chained:
        asyncio.run(AsyncChained(session=session, max_retries=0)._send("GET", "x"))
    assert async_chained.value.__context__ is None


def test_async_transport_cause_chain() -> None:
    """This function checks that the async client chains masked copies of httpx's causes."""
    inner = OSError(f"connect to ?api_key={KEY} failed")
    error = httpx.ConnectError(f"refused ?api_key={KEY}")
    error.__cause__ = inner
    session, _ = _transport(error, httpx.ReadTimeout("slow"))
    client = AsyncChained(session=session, api_key=KEY, max_retries=0)
    with pytest.raises(httpx.ConnectError) as caught:
        asyncio.run(client._send("GET", "x"))
    assert [(c.type_name, c.message) for c in _causes(caught.value)] == [
        ("OSError", "connect to ?api_key=*** failed")
    ]
    assert KEY not in "".join(traceback.format_exception(caught.value))
    with pytest.raises(httpx.ReadTimeout) as timeout:
        asyncio.run(client._send("GET", "x"))
    assert [str(c) for c in _causes(timeout.value)] == ["httpx.ReadTimeout: slow"]


class _Refused(HTTPAdapter):
    """This class refuses every connection, with an error of its own underneath."""

    @override
    def send(self, *args: Any, **kwargs: Any) -> requests.Response:
        """
        This method fails as a refused connection does.

        Args:
            *args (Any): Ignored.
            **kwargs (Any): Ignored.

        Raises:
            requests.ConnectionError: Always.
        """
        del args, kwargs
        try:
            io.BytesIO().fileno()
        except OSError as exc:
            msg = "no connection"
            raise requests.ConnectionError(msg) from exc
        return requests.Response()


def _refuse(request: httpx.Request) -> httpx.Response:
    """
    This function is :class:`_Refused` for ``httpx``.

    Args:
        request (httpx.Request): Ignored.

    Raises:
        httpx.ConnectError: Always.
    """
    del request
    try:
        io.BytesIO().fileno()
    except OSError as exc:
        msg = "no connection"
        raise httpx.ConnectError(msg) from exc
    return httpx.Response(200)


def _while_handling(send: Callable[[], object]) -> None:
    """
    This function sends a request from a handler of another client's error, which quotes that one's key.

    Args:
        send (Callable[[], object]): Sends it.
    """
    try:
        dict[str, str]().pop(KEY)
    except KeyError:
        send()


def test_error_being_handled_is_no_cause() -> None:
    """This function checks that a request sent while another error is handled does not name that one as its cause."""
    session = requests.Session()
    session.mount("https://", _Refused())
    client = Chained(session=session, max_retries=0)
    twin = AsyncChained(
        session=httpx.AsyncClient(transport=httpx.MockTransport(_refuse)),
        max_retries=0,
    )

    async def _fall_back() -> None:
        """This function sends an async request while an error is handled."""
        try:
            dict[str, str]().pop(KEY)
        except KeyError:
            await twin._send("GET", "x")

    with pytest.raises(requests.ConnectionError) as caught:
        _while_handling(lambda: client._send("GET", "x"))
    with pytest.raises(httpx.ConnectError) as async_caught:
        asyncio.run(_fall_back())
    for error in (caught.value, async_caught.value):
        assert [c.type_name for c in _causes(error)] == ["io.UnsupportedOperation"]
    # An error with no cause of its own is still copied itself.
    slow = Chained(session=_session(requests.Timeout("slow")), max_retries=0)
    with pytest.raises(requests.Timeout) as timeout:
        _while_handling(lambda: slow._send("GET", "x"))
    assert [c.message for c in _causes(timeout.value)] == ["slow"]


def test_error_being_handled_is_no_cause_of_a_cut_download() -> None:
    """This function checks the same for a file that is read on while another error is handled."""
    client = Chained(session=_session(_cut(200)), api_key=KEY)
    parts = client._send("GET", "x", stream=True).iter_content(4)
    assert next(parts) == b"part"
    with pytest.raises(requests.exceptions.ChunkedEncodingError) as caught:
        _while_handling(lambda: next(parts))
    assert [c.type_name for c in _causes(caught.value)] == [
        "urllib3.exceptions.ProtocolError"
    ]


class Routed(HeaderKey):
    """This class sends the key only to data routes, and under another name to admin."""

    @override
    def _key_header_for(self, path_or_url: str) -> str | None:
        """
        This method picks the key header by route.

        Args:
            path_or_url (str): The request's path.

        Returns:
            str | None: The header, or ``None`` for no key.
        """
        if path_or_url.startswith("data/"):
            return self.key_header
        if path_or_url.startswith("admin/"):
            return "X-Admin-Key"
        return None


class AsyncRouted(AsyncHeaderKey):
    """This class is the async twin of :class:`Routed`."""

    @override
    def _key_header_for(self, path_or_url: str) -> str | None:
        """
        This method sends the key to data routes only.

        Args:
            path_or_url (str): The request's path.

        Returns:
            str | None: The header, or ``None`` for no key.
        """
        return self.key_header if path_or_url.startswith("data/") else None


def test_key_header_per_route(caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that _key_header_for picks the header, or none; the key stays masked."""
    session = _session(_resp(), _resp(), _resp(), _resp(403, f"bad key {KEY}"))
    client = Routed(session=session, api_key=KEY)
    client._send("GET", "data/series")
    client._send("GET", "admin/users")
    client._send("GET", "catalogue")
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        with pytest.raises(ExampleError, match=r"bad key \*\*\*"):
            client._send("GET", "admin/users")
        client.logger.warning("sent %s", KEY)
    headers = [call[2]["headers"] for call in session.calls]
    assert headers[0] == {"User-Agent": client.user_agent, "X-ClientId": KEY}
    assert headers[1] == {"User-Agent": client.user_agent, "X-Admin-Key": KEY}
    assert headers[2] == {"User-Agent": client.user_agent}
    assert KEY not in caplog.text
    assert HeaderKey(api_key=KEY)._key_header_for("anything") == "X-ClientId"
    transport, seen = _transport(httpx.Response(200), httpx.Response(200))
    aclient = AsyncRouted(session=transport, api_key=KEY)

    async def _run() -> None:
        await aclient._send("GET", "data/x")
        await aclient._send("GET", "meta/x")

    asyncio.run(_run())
    assert seen[0].headers["X-ClientId"] == KEY
    assert "X-ClientId" not in seen[1].headers


class Capped(Example):
    """This class caps the requests in flight with a process-wide lock."""

    lock = threading.Lock()

    @override
    def _attempt_guard(self) -> contextlib.AbstractContextManager[object]:
        """
        This method holds the lock around each send.

        Returns:
            contextlib.AbstractContextManager[object]: The lock.
        """
        return self.lock


class AsyncCapped(AsyncExample):
    """This class is the async twin of :class:`Capped`, with an asyncio lock."""

    lock: asyncio.Lock | None = None

    @override
    def _attempt_guard(self) -> contextlib.AbstractAsyncContextManager[object]:
        """
        This method holds the lock around each send.

        Returns:
            contextlib.AbstractAsyncContextManager[object]: The lock.
        """
        if self.lock is None:
            self.lock = asyncio.Lock()
        return self.lock


def test_attempt_guard_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the guard is held during each send and released during the back-off."""
    order: list[str] = []
    monkeypatch.setattr(
        time, "sleep", lambda _: order.append(f"sleep {Capped.lock.locked()}")
    )
    session = _session(_resp(503), _resp(200))
    session_request = session.request

    def _request(method: str, url: str, **kwargs: Any) -> Any:
        order.append(f"send {Capped.lock.locked()}")
        return session_request(method, url, **kwargs)

    session.request = _request
    Capped(session=session)._send("GET", "x")
    assert order == ["send True", "sleep False", "send True"]
    assert not Capped.lock.locked()
    assert isinstance(Example()._attempt_guard(), contextlib.nullcontext)
    assert isinstance(AsyncExample()._attempt_guard(), contextlib.nullcontext)


def test_async_attempt_guard_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the async client holds its async guard around each send only."""
    order: list[str] = []
    client: AsyncCapped

    def _locked() -> bool:
        return client.lock is not None and client.lock.locked()

    async def _asleep(seconds: float) -> None:
        order.append(f"sleep {_locked()}")

    monkeypatch.setattr(asyncio, "sleep", _asleep)

    def _handle(request: httpx.Request) -> httpx.Response:
        order.append(f"send {_locked()}")
        return httpx.Response(503 if len(order) == 1 else 200)

    session = httpx.AsyncClient(transport=httpx.MockTransport(_handle))
    client = AsyncCapped(session=session)
    asyncio.run(client._send("GET", "x"))
    assert order == ["send True", "sleep False", "send True"]


def test_timeout_for_one_request() -> None:
    """This function checks that a timeout passed to _send replaces the client's for that request."""
    session = _session(_resp(), _resp())
    client = Example(session=session, timeout=5.0)
    client._send("GET", "archive", timeout=(10.0, 600.0))
    client._send("GET", "x")
    assert [call[2]["timeout"] for call in session.calls] == [(10.0, 600.0), 5.0]
    transport, seen = _transport(
        httpx.Response(200), httpx.Response(200), httpx.Response(200)
    )
    aclient = AsyncExample(session=transport, timeout=5.0)

    async def _run() -> None:
        await aclient._send("GET", "archive", timeout=(10.0, 600.0))
        await aclient._send("GET", "x", timeout=60.0)
        await aclient._send("GET", "x")

    asyncio.run(_run())
    assert seen[0].extensions["timeout"] == {
        "connect": 10.0,
        "read": 600.0,
        "write": 600.0,
        "pool": 600.0,
    }
    assert seen[1].extensions["timeout"]["read"] == 60.0
    assert seen[2].extensions["timeout"]["read"] == 5.0
    connected = _session(_resp(), _resp())
    both = Example(session=connected, timeout=5.0, connect_timeout=2.0)
    both._send("GET", "archive", timeout=600.0)  # connect_timeout still applies
    both._send("GET", "archive", timeout=(1.0, 900.0))  # a pair wins whole
    assert [call[2]["timeout"] for call in connected.calls] == [
        (2.0, 600.0),
        (1.0, 900.0),
    ]


# --------------------------------------------------------------------------- #
# 0.9: rate limits per endpoint
# --------------------------------------------------------------------------- #

FILES = "https://files.example.org"
PER_2_MIN = http.RateLimit(per_minute=2, source="https://api.example.org/limits")


class Mapped(Example):
    """This class declares limits for a path, a host, a longer URL and a named call."""

    rate_limit = http.RateLimit(requests_per_second=2.0)
    rate_limits: ClassVar[Mapping[str, http.RateLimit | http.EndpointLimit]] = {
        "price": PER_2_MIN,
        FILES: http.RateLimit(requests_per_second=1.0),
        f"{FILES}/bulk/Special/": http.RateLimit(per_minute=1),
        "datasets/ABC": http.EndpointLimit(http.RateLimit(per_minute=6), within=True),
        "cube": http.EndpointLimit(
            http.RateLimit(requests_per_second=0.5), key="cubes", match=False
        ),
    }


class AsyncMapped(AsyncExample):
    """This class is the async twin of :class:`Mapped`."""

    rate_limit = Mapped.rate_limit
    rate_limits = Mapped.rate_limits


def _entry(client: wk.BaseClient | wk.AsyncBaseClient, path: str) -> str | None:
    """
    This function names the ``rate_limits`` entry a request waits on.

    Args:
        client (wk.BaseClient | wk.AsyncBaseClient): The client.
        path (str): The request's path or URL.

    Returns:
        str | None: The entry's name, or ``None`` for the default throttle.
    """
    chosen = client._throttle_for(path)
    if chosen is client._throttle:
        return None
    names = [n for n, t in client._endpoint_throttles.items() if t is chosen]
    assert len(names) == 1
    return names[0]


@pytest.mark.parametrize("cls", [Mapped, AsyncMapped])
def test_rate_limits_longest_prefix_at_a_boundary(
    cls: type[wk.BaseClient | wk.AsyncBaseClient],
) -> None:
    """This function checks that the longest entry ending at a boundary wins, in any case, query ignored."""
    client = cls()
    special = f"{FILES}/bulk/Special/"
    expected = {
        "price": "price",
        "/price/": "price",
        "price/v2": "price",
        "PRICE?series=1": "price",
        "price#top": "price",
        "https://API.example.org/v1/Price": "price",
        "prices": None,
        "pricey/price": None,
        "https://api.example.org/v2/price": None,
        f"{FILES}/a.csv": FILES,
        "https://FILES.example.org": FILES,
        "HTTPS://Files.Example.org/a.csv": FILES,
        "HTTPS://API.example.org/v1/price": "price",
        f"{FILES}/bulk/special": special,
        f"{FILES}/BULK/special/2024.zip?x=1": special,
        f"{FILES}/bulk/specials": FILES,
        "https://files.example.org.evil/x": None,
        "datasets/abc/stream": "datasets/ABC",
        "datasets/abcd": None,
        "cube": None,  # chosen by name only
        "series": None,
    }
    assert {path: _entry(client, path) for path in expected} == expected


@pytest.mark.parametrize("cls", [Mapped, AsyncMapped])
def test_rate_limits_keys(cls: type[wk.BaseClient | wk.AsyncBaseClient]) -> None:
    """This function checks that keys come from the stem and path, the host, host and path, or the entry."""
    client = cls()
    keys = {name: spec.key for name, spec in client._endpoints.items()}
    assert keys == {
        "price": "api.example.org/price",
        FILES: "files.example.org",
        f"{FILES}/bulk/Special/": "files.example.org/bulk/special",
        "datasets/ABC": "api.example.org/datasets/abc",
        "cube": "cubes",
    }
    for name, key in keys.items():
        assert client._endpoint_throttle(name)._state is http._SHARED[str(key)]
    # Two clients of one class draw on one budget per entry.
    assert cls()._throttle_for("price")._state is client._throttle_for("price")._state


class TieredMap(Tiered):
    """This class has a key-dependent throttle key and a key-dependent table."""

    def _rate_limits(self) -> Mapping[str, http.RateLimit | http.EndpointLimit]:
        """
        This method allows more to callers with a key.

        Returns:
            Mapping[str, http.RateLimit | http.EndpointLimit]: The table.
        """
        return {"price": http.RateLimit(per_minute=30 if self._api_key else 2)}


def test_rate_limits_follow_the_key() -> None:
    """This function checks that a table may depend on the key; the key-dependent stem carries over."""
    keyed = TieredMap(api_key=KEY)._throttle_for("price")
    anonymous = TieredMap()._throttle_for("price")
    assert (keyed.interval, anonymous.interval) == (2.0, 30.0)
    assert keyed._state is http._SHARED["tiered-key/price"]
    assert anonymous._state is http._SHARED["tiered-anon/price"]


class Routed09(Example):
    """This class reads its table from an attribute set before ``super().__init__``."""

    def __init__(self, route: str, **options: Unpack[wk.ClientOptions]) -> None:
        """
        This method keeps the route, then sets the client up.

        Args:
            route (str): The path with a limit of its own.
            **options (Unpack[wk.ClientOptions]): As for the base class.
        """
        self.route = route
        super().__init__(**options)

    def _rate_limits(self) -> Mapping[str, http.RateLimit | http.EndpointLimit]:
        """
        This method limits the route given to the constructor.

        Returns:
            Mapping[str, http.RateLimit | http.EndpointLimit]: The table.
        """
        return {self.route: PER_2_MIN}


def test_rate_limits_hook_sees_the_instance() -> None:
    """This function checks that _rate_limits runs after attributes set before super().__init__."""
    client = Routed09("reports")
    assert _entry(client, "reports/1") == "reports"
    assert _entry(client, "price") is None


def test_rate_limits_without_a_throttle_key() -> None:
    """This function checks that, without a base URL or throttle key, a path entry keeps a private budget."""

    class Bare(Example):
        """This class has no base URL."""

        default_base_url = ""
        rate_limits = MappingProxyType({"data": PER_2_MIN})

    client = Bare()
    assert client._endpoints["data"].key is None
    assert _entry(client, "data/1") == "data"
    assert _entry(client, "/data") == "data"
    assert client._throttle_for("data")._state not in http._SHARED.values()


def test_rate_limits_conflicting_keys() -> None:
    """This function checks that two entries of one key must state one limit; the source may differ."""

    class Clash(Example):
        """This class gives two entries one key and two limits."""

        rate_limits = MappingProxyType(
            {
                "a": http.EndpointLimit(PER_2_MIN, key="shared"),
                "b": http.EndpointLimit(http.RateLimit(per_minute=3), key="shared"),
            }
        )

    with pytest.raises(ValueError, match="'a' and 'b' share the throttle key 'shared'"):
        Clash()

    class Agree(Example):
        """This class gives two entries one key and one limit, from two sources."""

        rate_limits = MappingProxyType(
            {
                "a": http.EndpointLimit(PER_2_MIN, key="shared"),
                "b": http.EndpointLimit(
                    dataclasses.replace(PER_2_MIN, source="elsewhere"), key="shared"
                ),
            }
        )

    client = Agree()
    assert client._throttle_for("a")._state is client._throttle_for("b")._state


def test_rate_limits_clamp_the_callers_rate() -> None:
    """This function checks that a slower caller's rate applies to an entry; a faster one gives way."""
    assert Mapped()._throttle_for("price").interval == 30.0
    assert Mapped(requests_per_second=1.0)._throttle_for("price").interval == 30.0
    slow = Mapped(requests_per_second=0.01)
    assert slow._throttle.interval == 100.0
    assert slow._throttle_for("price").interval == 100.0
    assert Mapped(requests_per_second=2.0)._throttle_for(FILES).interval == 1.0
    with pytest.raises(http.RateLimitError):
        Mapped(requests_per_second=4.0)  # still checked against the default
    with pytest.raises(http.RateLimitError):
        AsyncMapped(requests_per_second=4.0)

    class Slow(Mapped):
        """This class has a default rate slower than every limit."""

        default_rate = 0.001

    assert Slow()._throttle_for("price").interval == 1000.0


@pytest.mark.parametrize("cls", [Mapped, AsyncMapped])
def test_rate_limits_build_lazily_once(
    cls: type[wk.BaseClient | wk.AsyncBaseClient],
) -> None:
    """This function checks that nothing is built at construction; each entry is built once, on first use."""
    client = cls()
    assert client._endpoint_throttles == {}
    assert set(http._SHARED) == {"api.example.org"}
    first = client._throttle_for("price")
    assert client._throttle_for("price/2") is first
    assert client._endpoint_throttle("price") is first
    assert isinstance(first, http.AsyncThrottle) is (cls is AsyncMapped)
    assert list(client._endpoint_throttles) == ["price"]


@pytest.mark.parametrize("cls", [Mapped, AsyncMapped])
def test_threads_that_ask_for_an_entry_at_once_share_its_throttle(
    cls: type[wk.BaseClient | wk.AsyncBaseClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that an entry two threads ask for while it is being built is built once."""
    client = cls()
    name = "AsyncThrottle" if cls is AsyncMapped else "Throttle"
    build = getattr(wk, name)
    built: list[int] = []
    second = threading.Event()

    class Slow(build):  # type: ignore[misc, valid-type]
        """This class takes its time, so that another thread can start to build one too."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """
            This method waits a moment for a second construction.

            Args:
                *args (Any): Passed on.
                **kwargs (Any): Passed on.
            """
            built.append(1)
            if len(built) > 1:
                second.set()
            second.wait(0.3)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(wk, name, Slow)
    found: list[object] = []
    threads = [
        threading.Thread(target=lambda: found.append(client._endpoint_throttle("cube")))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert built == [1]
    assert found[0] is found[1]
    assert client._endpoint_throttle("cube") is found[0]


@pytest.mark.parametrize("cls", [Mapped, AsyncMapped])
def test_rate_limits_within(cls: type[wk.BaseClient | wk.AsyncBaseClient]) -> None:
    """This function checks that a within entry chains on the default throttle, even a prebuilt one."""
    client = cls()
    assert client._throttle_for("datasets/ABC").within is client._throttle
    assert client._throttle_for("price").within is None
    own = http.AsyncThrottle(None)
    prebuilt = cls(throttle=own)
    assert prebuilt._throttle is own
    assert prebuilt._throttle_for("datasets/ABC").within is own
    assert prebuilt._throttle_for("price").interval == 30.0


def test_send_with_a_named_entry(fresh: list[float]) -> None:
    """This function checks that _send(throttle="name") waits on that entry; an unknown name raises."""
    session = _session(_resp(), _resp(), _resp())
    client = Mapped(session=session)
    client._send("GET", "query", throttle="cube")
    client._send("GET", "query", throttle="cube")
    assert len(fresh) == 1
    assert fresh[0] == pytest.approx(2.0, abs=0.1)
    assert list(client._endpoint_throttles) == ["cube"]
    with pytest.raises(KeyError, match=r"named 'cubes'; the entries are: 'price'"):
        client._send("GET", "query", throttle="cubes")
    assert len(session.calls) == 2
    own = _CountingThrottle()
    client._send("GET", "price", throttle=own)  # an instance still wins
    assert own.turns == 1
    assert list(client._endpoint_throttles) == ["cube"]


def test_async_send_with_a_named_entry(fresh: list[float]) -> None:
    """This function checks that the async _send takes an entry's name too."""
    transport, seen = _transport(httpx.Response(200), httpx.Response(200))
    client = AsyncMapped(session=transport)

    async def _run() -> None:
        await client._send("GET", "query", throttle="cube")
        await client._send("GET", "datasets/ABC/1")
        with pytest.raises(KeyError, match="No rate_limits entry named 'nope'"):
            await client._send("GET", "query", throttle="nope")

    asyncio.run(_run())
    assert len(seen) == 2
    assert sorted(client._endpoint_throttles) == ["cube", "datasets/ABC"]
    assert client._throttle._state.last is not None  # the within entry's outer
    assert fresh == []


def test_no_entries_keep_0_8_behaviour() -> None:
    """This function checks that, without entries, nothing new is built, keyed or called."""

    class Counted(Example):
        """This class counts the calls of _throttle_key."""

        calls = 0

        def _throttle_key(self) -> str | None:
            """
            This method counts the call.

            Returns:
                str | None: The default key.
            """
            type(self).calls += 1
            return super()._throttle_key()

    session = _session(_resp())
    client = Counted(session=session)
    assert Counted.calls == 1
    assert isinstance(Example.rate_limits, MappingProxyType)
    assert not Example.rate_limits
    assert client._throttle_for("https://files.example.org/x") is client._throttle
    client._send("GET", "price")
    assert client._endpoint_throttles == {}
    assert set(http._SHARED) == {"api.example.org"}
    with pytest.raises(KeyError, match="the entries are: none"):
        client._endpoint_throttle("price")


class Normalised(Mapped):
    """This class normalises paths before using the declared entries."""

    def _throttle_for(self, path_or_url: str) -> http.Throttle:
        """
        This method treats a ``v2/`` path as its v1 twin.

        Args:
            path_or_url (str): The request's path.

        Returns:
            http.Throttle: The entry's throttle, else the default one.
        """
        bucket = path_or_url.strip("/").removeprefix("v2/")
        if bucket in self._endpoints:
            return self._endpoint_throttle(bucket)
        return self._throttle


def test_endpoint_throttle_from_an_overridden_throttle_for() -> None:
    """This function checks that a subclass that overrides _throttle_for still gets the declared entries."""
    client = Normalised()
    assert client._throttle_for("v2/price") is client._throttle_for("price")
    assert client._throttle_for("v2/price").interval == 30.0
    assert client._throttle_for("v2/other") is client._throttle


# --------------------------------------------------------------------------- #
# Provenance records and snapshots
# --------------------------------------------------------------------------- #


def _sha(data: bytes) -> str:
    """
    This function returns the SHA-256 hex digest of ``data``.

    Args:
        data (bytes): The bytes.

    Returns:
        str: The digest.
    """
    return hashlib.sha256(data).hexdigest()


class KeyedExample(Example):
    """This class is a client that needs a key at construction."""

    key_required = True

    def series(self, code: str) -> requests.Response:
        """
        This method requests one series, sending the key as a parameter.

        Args:
            code (str): The series code.

        Returns:
            requests.Response: The answer.
        """
        params = [("code", code), ("api_key", self._require_key())]
        return self._send("GET", "series", params=params, label=code)


def test_network_answer_is_recorded_without_the_key() -> None:
    """This function checks the record of a network answer: hashes, headers, no key."""
    answer = _resp(
        200,
        "abc",
        headers={"ETag": '"v1"', "Last-Modified": "Tue, 01 Dec 2026 10:00:00 GMT"},
    )
    client = Example(session=_session(answer), api_key=KEY)
    client._send("GET", "series", params=[("code", "A"), ("api_key", KEY)])
    assert client.recorder is not None
    (item,) = client.recorder.retrievals()
    assert item.source == "network"
    assert item.method == "GET"
    assert item.url == "https://api.example.org/v1/series"
    assert item.params == (("code", "A"),)
    assert item.content_sha256 == _sha(b"abc")
    assert item.size == 3
    assert item.etag == '"v1"'
    assert item.last_modified == "Tue, 01 Dec 2026 10:00:00 GMT"
    assert item.client is not None
    assert item.client.startswith("wrapkit ")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", item.retrieved_at)
    assert KEY not in json.dumps(item.to_dict())
    assert session_recorder().retrievals() == (item,)


def test_error_answers_are_not_recorded() -> None:
    """This function checks that an answer ``_check`` refuses is not logged."""
    client = Example(session=_session(_resp(404, "missing")))
    with pytest.raises(ExampleError):
        client._send("GET", "x")
    assert client.recorder is not None
    assert len(client.recorder) == 0
    assert len(session_recorder()) == 0


def test_recorder_option_shares_or_turns_off_the_client_log() -> None:
    """This function checks a shared recorder, recorder=None, and the session log."""
    shared = Recorder()
    first = Example(session=_session(_resp(200, "a")), recorder=shared)
    second = Example(session=_session(_resp(200, "b")), recorder=shared)
    first._send("GET", "a")
    second._send("GET", "b")
    assert [r.content_sha256 for r in shared.retrievals()] == [_sha(b"a"), _sha(b"b")]
    silent = Example(session=_session(_resp(200, "c")), recorder=None)
    silent._send("GET", "c")
    assert silent.recorder is None
    assert len(session_recorder()) == 3
    as_session = Example(session=_session(_resp(200, "d")), recorder=session_recorder())
    as_session._send("GET", "d")
    assert len(session_recorder()) == 4


def test_unhashable_body_is_named_by_its_type() -> None:
    """This function checks that a body JSON cannot encode still gets a record."""
    client = Example(session=_session(_resp(200, "ok")))
    client._send("POST", "upload", data=object())
    assert client.recorder is not None
    (item,) = client.recorder.retrievals()
    assert item.body_sha256 == _sha(b"<object body>")


def test_cache_hit_keeps_the_original_retrieval_time(tmp_path: Path) -> None:
    """This function checks that a cached answer is recorded with the time it was fetched."""
    client = Example(session=_session(_resp(200, "fresh")), cache_dir=tmp_path)
    client._send("GET", "x", cache=True)
    client._send("GET", "x", cache=True)
    assert client.recorder is not None
    network, cached = client.recorder.retrievals()
    assert (network.source, cached.source) == ("network", "cache")
    assert cached.retrieved_at == network.retrieved_at
    assert cached.content_sha256 == network.content_sha256


def test_cache_entry_from_before_0_10_uses_the_file_time(tmp_path: Path) -> None:
    """This function checks the retrieval time of a cache entry stored without one."""
    # A TTL long enough that the 2023 file time below is still fresh.
    client = Example(session=_session(), cache_dir=tmp_path, cache_ttl=1e12)
    assert client._cache is not None
    old = {
        "status": 200,
        "headers": {},
        "content": "b2xk",
        "url": "https://api.example.org/v1/y",
    }
    client._cache.put("https://api.example.org/v1/y", [], old)
    os.utime(next(tmp_path.iterdir()), (1_700_000_000, 1_700_000_000))
    client._send("GET", "y", cache=True)
    assert client.recorder is not None
    (item,) = client.recorder.retrievals()
    assert item.retrieved_at == "2023-11-14T22:13:20Z"


def test_cache_time_is_none_without_a_readable_entry(tmp_path: Path) -> None:
    """This function checks the fallbacks of ``_cache_time``."""
    prepared = wk._Prepared("GET", "https://api.example.org/v1/z", "z", [], None)
    assert Example(session=_session())._cache_time(prepared) is None
    client = Example(session=_session(), cache_dir=tmp_path)
    assert client._cache_time(prepared) is None


def test_snapshot_records_then_replays_without_network_or_key(tmp_path: Path) -> None:
    """This function checks a recorded answer replayed by a client with no key and no network."""
    directory = tmp_path / "snap"
    recording = KeyedExample(
        session=_session(_resp(200, "data", headers={"Set-Cookie": "s=1"})),
        api_key=KEY,
        snapshot=Snapshot(directory, "record"),
    )
    assert recording.series("A").text == "data"
    stored = "".join(p.read_text("utf-8") for p in directory.rglob("*.json"))
    assert KEY not in stored
    assert "s=1" not in stored
    offline = _session()  # any request would fail: the script is empty
    replaying = KeyedExample(session=offline, snapshot=Snapshot(directory, "replay"))
    assert replaying.snapshot is not None
    assert replaying._require_key() == wk.REPLAY_KEY
    again = replaying.series("A")
    assert again.text == "data"
    assert offline.calls == []
    assert recording.recorder is not None
    assert replaying.recorder is not None
    (first,) = recording.recorder.retrievals()
    (replayed,) = replaying.recorder.retrievals()
    assert replayed.source == "snapshot"
    assert replayed.retrieved_at == first.retrieved_at
    assert replayed.content_sha256 == first.content_sha256
    with pytest.raises(SnapshotMiss):
        replaying.series("B")
    assert offline.calls == []


def test_replay_meets_the_same_error_answers(tmp_path: Path) -> None:
    """This function checks that an archived error answer raises the same error on replay."""
    directory = tmp_path / "snap"
    recording = Example(
        session=_session(_resp(404, "no such series")),
        snapshot=Snapshot(directory, "record"),
    )
    with pytest.raises(ExampleError, match="HTTP 404") as first:
        recording._send("GET", "x")
    replaying = Example(session=_session(), snapshot=Snapshot(directory, "replay"))
    with pytest.raises(ExampleError) as again:
        replaying._send("GET", "x")
    assert str(again.value) == str(first.value)


def test_replayed_answer_has_a_reason(tmp_path: Path) -> None:
    """This function checks that a replayed answer has its status's name, and that a status without one works."""
    session = _session(_resp(200, "x", reason="OK"), _resp(299, "y", reason="Own"))
    recording = Example(session=session, snapshot=Snapshot(tmp_path, "record"))
    replaying = Example(session=_session(), snapshot=Snapshot(tmp_path, "replay"))
    for client in (recording, replaying):
        assert client._send("GET", "x").reason == "OK"
        assert client._send("GET", "y").status_code == 299


def _recorded(directory: Path, *script: Any, **options: Any) -> Example:
    """
    This function returns a client that records what a script answers.

    Args:
        directory (Path): The snapshot folder.
        *script (Any): The answers.
        **options (Any): More client options.

    Returns:
        Example: The client.
    """
    return Example(
        session=_session(*script), snapshot=Snapshot(directory, "record"), **options
    )


def _replaying(directory: Path) -> Example:
    """
    This function returns a client that replays a snapshot and has no network.

    Args:
        directory (Path): The snapshot folder.

    Returns:
        Example: The client.
    """
    return Example(session=_session(), snapshot=Snapshot(directory, "replay"))


def test_two_answers_to_one_request_are_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a recording warns, once per request, that only the latest answer is kept."""
    script = [_resp(200, text) for text in ("new", "new", "running", "done", "z")]
    client = _recorded(tmp_path, *script, api_key=KEY)
    with caplog.at_level(logging.WARNING, logger="wrapkit.snapshot"):
        for _ in range(2):
            client._send("GET", "job", label=f"job {KEY}")
        assert caplog.messages == []  # the same answer twice
        for _ in range(2):
            client._send("GET", "job", label=f"job {KEY}")
        client._send("GET", "other")
    (record,) = caplog.records
    assert record.name == "wrapkit.snapshot"  # which prints it by default
    assert record.getMessage() == (
        "The answers to job *** differ within this recording (HTTP 200, then HTTP"
        " 200). A snapshot keeps one answer per request, here the latest, and a"
        " replay gives it every time."
    )
    assert _replaying(tmp_path)._send("GET", "job").text == "done"


def test_an_error_never_replaces_a_good_recorded_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a later error leaves the answer, and that a good answer replaces an error."""
    client = _recorded(
        tmp_path,
        _resp(200, "good"),
        _resp(404, "gone"),
        _resp(404, "not yet"),
        _resp(200, "ready"),
    )
    with caplog.at_level(logging.WARNING, logger="wrapkit.snapshot"):
        assert client._send("GET", "x").text == "good"
        with pytest.raises(ExampleError, match="gone"):
            client._send("GET", "x")
        with pytest.raises(ExampleError, match="not yet"):
            client._send("GET", "y")
        assert client._send("GET", "y").text == "ready"
    first, second = caplog.messages
    assert "to x differ within this recording (HTTP 200, then HTTP 404)" in first
    assert "here the first, because the other is an error" in first
    assert "to y differ within this recording (HTTP 404, then HTTP 200)" in second
    assert "here the latest" in second
    replaying = _replaying(tmp_path)
    assert replaying._send("GET", "x").text == "good"
    assert replaying._send("GET", "y").text == "ready"


def test_an_error_never_replaces_a_good_answer_of_another_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a good answer stored after the look and before the write is kept."""
    second = threading.Thread(
        target=lambda: _recorded(tmp_path, _resp(200, "good"))._send("GET", "x")
    )
    real_put = Snapshot.put

    def _put(self: Snapshot, *args: Any, **kwargs: Any) -> Any:
        """This function lets the other thread store its answer, if it can, before this one does."""
        if threading.current_thread() is not second:
            second.start()
            second.join(0.3)
        return real_put(self, *args, **kwargs)

    monkeypatch.setattr(Snapshot, "put", _put)
    with pytest.raises(ExampleError, match="gone"):
        _recorded(tmp_path, _resp(404, "gone"))._send("GET", "x")
    second.join()
    assert _replaying(tmp_path)._send("GET", "x").text == "good"


def test_answers_that_differ_between_two_clients_are_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks the warning when a second client of the run, here an async one, asks again."""
    _recorded(tmp_path, _resp(200, "1"))._send("GET", "x")
    session, _ = _transport(httpx.Response(200, text="2"))
    second = AsyncExample(session=session, snapshot=Snapshot(tmp_path, "record"))
    with caplog.at_level(logging.WARNING, logger="wrapkit.snapshot"):
        assert asyncio.run(second._send("GET", "x")).text == "2"
    assert "The answers to x differ within this recording" in caplog.text
    assert _replaying(tmp_path)._send("GET", "x").text == "2"


def test_body_no_key_can_be_made_of_is_refused_before_sending(tmp_path: Path) -> None:
    """This function checks that a recording client refuses a file as body before it sends it, not after."""
    session = _session(_resp(200, "sent"))
    client = Example(session=session, snapshot=Snapshot(tmp_path, "record"))
    with pytest.raises(ValueError, match="or a snapshot needs a body that is bytes"):
        client._send("POST", "x", data=io.BytesIO(b"body"))
    assert session.calls == []


def test_form_values_json_does_not_know_are_recorded_and_replayed(
    tmp_path: Path,
) -> None:
    """This function checks that a form body with a date is archived, and that another date misses."""
    form = {"day": dt.date(2026, 1, 1), "codes": ["A", "B"]}
    _recorded(tmp_path, _resp(200, "a"))._send("POST", "x", data=form)
    replaying = _replaying(tmp_path)
    assert replaying._send("POST", "x", data=form).text == "a"
    with pytest.raises(SnapshotMiss):
        replaying._send("POST", "x", data={**form, "day": dt.date(2026, 1, 2)})


def test_recording_skips_the_cache_and_replay_announces(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that recording fetches afresh and that replay logs the request."""
    cache_dir = tmp_path / "cache"
    warm = Example(session=_session(_resp(200, "old")), cache_dir=cache_dir)
    warm._send("GET", "x", cache=True)
    recording = Example(
        session=_session(_resp(200, "new")),
        cache_dir=cache_dir,
        snapshot=Snapshot(tmp_path / "snap", "record"),
    )
    assert recording._send("GET", "x", cache=True).text == "new"

    class Announcing(Example):
        """This class logs the request line before every attempt."""

        announce_each_attempt = True

    caplog.set_level(logging.DEBUG, logger=LOGGER)
    replaying = Announcing(
        session=_session(), snapshot=Snapshot(tmp_path / "snap", "replay")
    )
    assert replaying._send("GET", "x", cache=True).text == "new"
    assert "Replayed from snapshot: x" in caplog.text


def test_snapshot_from_environment_and_none_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that the environment chooses the snapshot unless the option says otherwise."""
    (tmp_path / "snap").mkdir()
    monkeypatch.setenv("WRAPKIT_SNAPSHOT", "replay")
    monkeypatch.setenv("WRAPKIT_SNAPSHOT_DIR", str(tmp_path / "snap"))
    from_env = Example(session=_session())
    assert from_env.snapshot is not None
    assert from_env.snapshot.replaying
    assert Example(session=_session(), snapshot=None).snapshot is None


def test_streamed_answer_is_recorded_only_when_archived(tmp_path: Path) -> None:
    """This function checks streamed answers: unread ones are not logged, archived ones are."""
    plain = Example(session=_session(_resp(200, "chunk")))
    assert b"".join(plain._send("GET", "f", stream=True).iter_content(2)) == b"chunk"
    assert plain.recorder is not None
    assert len(plain.recorder) == 0
    archiving = Example(
        session=_session(_resp(200, "chunk")),
        snapshot=Snapshot(tmp_path / "s", "record"),
    )
    body = archiving._send("GET", "f", stream=True)
    assert b"".join(body.iter_content(2)) == b"chunk"
    assert archiving.recorder is not None
    assert archiving.recorder.retrievals()[0].content_sha256 == _sha(b"chunk")
    replaying = Example(session=_session(), snapshot=Snapshot(tmp_path / "s", "replay"))
    assert (
        b"".join(replaying._send("GET", "f", stream=True).iter_content(2)) == b"chunk"
    )


def test_raw_stream_can_be_read_while_recording_and_replaying(tmp_path: Path) -> None:
    """This function checks that code reading resp.raw gets the whole body, decompressed, from every client."""
    recording = _recorded(tmp_path, *(_resp(200, b"abcdef") for _ in range(3)))
    for client in (recording, _replaying(tmp_path)):
        resp = client._send("GET", "f", stream=True)
        assert resp.raw.read(4) == b"abcd"
        assert resp.raw.read(4, decode_content=True) == b"ef"
        assert client._send("GET", "f", stream=True).content == b"abcdef"
        resp = client._send("GET", "f", stream=True)
        resp.raw.decode_content = True  # as documented for shutil.copyfileobj
        copy = io.BytesIO()
        shutil.copyfileobj(resp.raw, copy)
        assert copy.getvalue() == b"abcdef"


def test_raw_stream_has_the_methods_and_headers_of_a_live_one(tmp_path: Path) -> None:
    """This function checks raw.stream and raw.headers, which leave out the headers of the bytes as sent."""
    sent = {"X-Rows": "2", "Content-Encoding": "gzip", "Content-Length": "99"}
    recording = _recorded(tmp_path, _resp(200, b"abcdef", headers=sent))
    for client in (recording, _replaying(tmp_path)):
        resp = client._send("GET", "f", stream=True)
        assert resp.raw.headers["x-rows"] == "2"
        assert "Content-Encoding" not in resp.raw.headers
        assert list(resp.raw.stream(4)) == [b"abcd", b"ef"]
        assert resp.raw.status == 200


def test_async_client_records_and_replays(tmp_path: Path) -> None:
    """This function checks recording, replay and provenance on the async client."""
    directory = tmp_path / "snap"
    session, _ = _transport(httpx.Response(200, content=b"async"))
    recording = AsyncExample(session=session, snapshot=Snapshot(directory, "record"))
    assert asyncio.run(recording._send("GET", "x")).text == "async"
    offline, seen = _transport()
    replaying = AsyncExample(session=offline, snapshot=Snapshot(directory, "replay"))
    assert asyncio.run(replaying._send("GET", "x")).text == "async"
    assert seen == []
    assert replaying.recorder is not None
    (item,) = replaying.recorder.retrievals()
    assert item.source == "snapshot"
    assert item.content_sha256 == _sha(b"async")


class AsyncDeclared(AsyncExample):
    """This class reads text in the character set the server declares."""

    response_encoding = None


@pytest.mark.parametrize(
    ("coding", "compress"), [("gzip", gzip.compress), ("deflate", zlib.compress)]
)
def test_async_compressed_answer_is_read_back(
    coding: str,
    compress: Callable[[bytes], bytes],
    tmp_path: Path,
    wrapkit_http_server: ScriptedServer,
) -> None:
    """This function checks that an answer a server compressed comes back the same from the cache and a snapshot."""
    body = "Região;1\n".encode("latin-1") * 40
    sent = compress(body)
    assert len(sent) != len(body)
    wrapkit_http_server.reply(
        200,
        sent,
        headers={
            "Content-Type": "text/csv; charset=iso-8859-1",
            "content-ENCODING": coding,
            "ETag": '"v1"',
        },
    )

    async def _ask(**options: Any) -> tuple[httpx.Response, Retrieval]:
        """
        This function sends the request through a new client.

        Args:
            **options (Any): The client's options.

        Returns:
            tuple[httpx.Response, Retrieval]: The answer and its record.
        """
        async with AsyncDeclared(base_url=wrapkit_http_server.url, **options) as client:
            resp = await client._send("GET", "x", cache=True)
            assert client.recorder is not None
            (item,) = client.recorder.retrievals()
            return resp, item

    cache_dir, directory = tmp_path / "cache", tmp_path / "snap"
    answers = [
        asyncio.run(_ask(**options))
        for options in (
            {"cache_dir": cache_dir},
            {"cache_dir": cache_dir},
            {"snapshot": Snapshot(directory, "record")},
            {"snapshot": Snapshot(directory, "replay")},
        )
    ]
    assert len(wrapkit_http_server.requests) == 2
    assert [item.source for _, item in answers] == [
        "network",
        "cache",
        "network",
        "snapshot",
    ]
    for resp, item in answers:
        assert resp.content == body
        assert resp.encoding == "iso-8859-1"
        assert resp.text.startswith("Região;1\n")
        assert (item.content_sha256, item.size) == (_sha(body), len(body))
        assert item.etag == '"v1"'
    for fetched, rebuilt in ((answers[0], answers[1]), (answers[2], answers[3])):
        assert rebuilt[0].headers["Content-Length"] == str(len(body))
        assert rebuilt[1] == dataclasses.replace(fetched[1], source=rebuilt[1].source)
    # What is stored has not changed: the body as read, the headers as sent.
    (entry,) = cache_dir.iterdir()
    stored = CaseInsensitiveDict(json.loads(entry.read_text("utf-8"))["headers"])
    assert stored["Content-Encoding"] == coding
    assert stored["Content-Length"] == str(len(sent))


def test_async_compressed_error_answer_replays(tmp_path: Path) -> None:
    """This function checks that an archived error answer a server compressed raises the same error on replay."""
    body = b'{"message": "no such series"}'
    session, _ = _transport(
        httpx.Response(
            404, content=gzip.compress(body), headers={"Content-Encoding": "gzip"}
        )
    )
    recording = AsyncExample(session=session, snapshot=Snapshot(tmp_path, "record"))
    with pytest.raises(ExampleError, match="HTTP 404 for x: no such series") as first:
        asyncio.run(recording._send("GET", "x"))
    offline, _ = _transport()
    replaying = AsyncExample(session=offline, snapshot=Snapshot(tmp_path, "replay"))
    with pytest.raises(ExampleError) as again:
        asyncio.run(replaying._send("GET", "x"))
    assert str(again.value) == str(first.value)


def test_async_empty_compressed_answer_is_read_back(tmp_path: Path) -> None:
    """This function checks that a compressed answer with an empty body comes back empty."""
    session, seen = _transport(
        httpx.Response(
            200, content=gzip.compress(b""), headers={"Content-Encoding": "gzip"}
        )
    )
    client = AsyncExample(session=session, cache_dir=tmp_path)
    assert asyncio.run(client._send("GET", "x", cache=True)).content == b""
    assert asyncio.run(client._send("GET", "x", cache=True)).content == b""
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("coding", "left"),
    [("x-gzip", "x-gzip"), ("x-gzip, gzip", "x-gzip"), ("identity", "identity")],
)
def test_async_answer_httpx_cannot_decode_keeps_its_coding(
    coding: str, left: str, tmp_path: Path
) -> None:
    """This function checks that a stored body that is still encoded says so in Content-Encoding."""
    body = b"a;1" if coding == "identity" else gzip.compress(b"a;1")
    sent = gzip.compress(body) if coding.endswith(", gzip") else body
    session = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, content=sent, headers={"Content-Encoding": coding}
            )
        )
    )
    offline, _ = _transport()
    folder = tmp_path / "snapshot"
    for client, expected in (
        (AsyncExample(session=session, cache_dir=tmp_path / "cache"), coding),
        (AsyncExample(session=offline, cache_dir=tmp_path / "cache"), left),
        (AsyncExample(session=session, snapshot=Snapshot(folder, "record")), coding),
        (AsyncExample(session=offline, snapshot=Snapshot(folder, "replay")), left),
    ):
        resp = asyncio.run(client._send("GET", "x", cache=True))
        assert resp.content == body
        assert resp.headers["Content-Encoding"] == expected


def test_coding_of_a_stored_body_is_the_one_noted_with_it() -> None:
    """This function checks that the note wins over what this httpx decodes, which only stands in for a missing one."""
    packed = gzip.compress(b"a;1")
    stored = {
        "status": 200,
        "headers": {"content-ENCODING": "gzip"},
        "content": base64.b64encode(packed).decode(),
        "url": "https://api.example.org/v1/y",
    }
    # Stored where httpx could not undo a coding it undoes here.
    rebuilt = wk._httpx_response({**stored, "content_encoding": "gzip"}, "GET")
    assert rebuilt.content == packed
    assert rebuilt.headers["Content-Encoding"] == "gzip"
    # Stored where httpx undid a coding it does not know here.
    stored["headers"] = {"Content-Encoding": "x-gzip"}
    rebuilt = wk._httpx_response({**stored, "content_encoding": None}, "GET")
    assert "Content-Encoding" not in rebuilt.headers
    # Stored by an earlier version.
    rebuilt = wk._httpx_response(stored, "GET")
    assert rebuilt.content == packed
    assert rebuilt.headers["Content-Encoding"] == "x-gzip"


def test_httpx_answer_is_rebuilt_without_the_headers_of_the_transfer() -> None:
    """This function checks which stored headers a rebuilt answer leaves out, in any letter case."""
    stored = {
        "status": 200,
        "headers": {
            "CONTENT-ENCODING": "gzip",
            "transfer-encoding": "chunked",
            "Content-length": "3",
            "Content-Type": "text/plain; charset=iso-8859-1",
        },
        "content": "b2xk",
        "url": "https://api.example.org/v1/y",
    }
    rebuilt = wk._httpx_response({**stored, "content": "UmVnaeNv"}, "GET")
    assert rebuilt.text == "Região"
    assert dict(rebuilt.headers) == {
        "content-type": "text/plain; charset=iso-8859-1",
        "content-length": "6",
    }
    # The length a HEAD answer states is that of the body a GET would get.
    head = wk._httpx_response({**stored, "content": ""}, "HEAD")
    assert head.content == b""
    assert dict(head.headers) == {
        "content-type": "text/plain; charset=iso-8859-1",
        "content-length": "3",
    }


class Undecided(Example):
    """This class leaves the encoding of an answer to ``requests``."""

    response_encoding = None


class AsyncUndecided(AsyncExample):
    """This class leaves the encoding of an answer to ``httpx``."""

    response_encoding = None


class _Library(HTTPAdapter):
    """This class answers every request with one body, built into an answer by ``requests``' own code."""

    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        """
        This method keeps the answer.

        Args:
            body (bytes): The body.
            headers (dict[str, str]): The headers.
        """
        super().__init__()
        self.body = body
        self.answer_headers = headers
        self.status = 200

    @override
    def send(
        self, request: requests.PreparedRequest, *args: Any, **kwargs: Any
    ) -> requests.Response:
        """
        This method answers a request.

        Args:
            request (requests.PreparedRequest): The request.
            *args (Any): Ignored.
            **kwargs (Any): Ignored.

        Returns:
            requests.Response: The answer, in the encoding ``requests`` takes
            from the headers.
        """
        del args, kwargs
        raw = HTTPResponse(
            io.BytesIO(self.body),
            self.answer_headers,
            self.status,
            preload_content=False,
        )
        return self.build_response(request, raw)


def _sync_texts(body: bytes, headers: dict[str, str], folder: Path) -> list[str]:
    """
    This function reads one answer from the network, the cache, the network again and a snapshot.

    Args:
        body (bytes): The answer's body.
        headers (dict[str, str]): Its headers.
        folder (Path): Where the cache and the snapshot go.

    Returns:
        list[str]: The four texts.
    """
    session = requests.Session()
    session.mount("https://", _Library(body, headers))
    snapshot = folder / "snapshot"
    clients = [
        Undecided(session=session, cache_dir=folder / "cache", snapshot=None),
        Undecided(session=_session(), cache_dir=folder / "cache", snapshot=None),
        Undecided(session=session, snapshot=Snapshot(snapshot, "record")),
        Undecided(session=_session(), snapshot=Snapshot(snapshot, "replay")),
    ]
    return [client._send("GET", "x", cache=True).text for client in clients]


def _async_texts(
    body: bytes, headers: dict[str, str], folder: Path, **options: Any
) -> list[str]:
    """
    This function is the async twin of :func:`_sync_texts`.

    Args:
        body (bytes): The answer's body.
        headers (dict[str, str]): Its headers.
        folder (Path): Where the cache and the snapshot go.
        **options (Any): Passed to the ``httpx.AsyncClient`` that fetches the
            answer; the clients that read it back have one without them.

    Returns:
        list[str]: The four texts.
    """
    online = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, content=body, headers=headers)
        ),
        **options,
    )
    offline, _ = _transport()
    snapshot = folder / "snapshot"
    clients = [
        AsyncUndecided(session=online, cache_dir=folder / "cache", snapshot=None),
        AsyncUndecided(session=offline, cache_dir=folder / "cache", snapshot=None),
        AsyncUndecided(session=online, snapshot=Snapshot(snapshot, "record")),
        AsyncUndecided(session=offline, snapshot=Snapshot(snapshot, "replay")),
    ]
    return [
        asyncio.run(client._send("GET", "x", cache=True)).text for client in clients
    ]


TOWNS = "Beja;1\nGuarda;2\nSão Brás;3\n"


@pytest.mark.parametrize(
    ("content_type", "encoding", "expected"),
    [
        ("text/csv; charset=windows-1252", "windows-1252", TOWNS),
        ("text/csv; charset=utf-8", "utf-8", TOWNS),
        ("application/json", "utf-8", TOWNS),
        ("text/csv", "latin-1", TOWNS),
        # What requests makes of text without a charset is wrong here, but the
        # same every time.
        ("text/csv", "utf-8", TOWNS.encode().decode("latin-1")),
    ],
)
def test_stored_answer_keeps_the_text_requests_gave(
    content_type: str, encoding: str, expected: str, tmp_path: Path
) -> None:
    """This function checks that an answer reads alike live, cached and replayed when the encoding is left alone."""
    headers = {"Content-Type": content_type}
    texts = _sync_texts(TOWNS.encode(encoding), headers, tmp_path)
    assert texts == [expected] * 4


@pytest.mark.parametrize(
    ("content_type", "default", "body"),
    [
        ("text/csv", "windows-1252", TOWNS.encode("windows-1252")),
        ("text/csv", lambda _: "windows-1252", TOWNS.encode("windows-1252")),
        ("text/csv; charset=utf-8", "windows-1252", TOWNS.encode()),
        ("text/csv; charset=nonsense", "windows-1252", TOWNS.encode("windows-1252")),
        ("text/csv", "utf-8", TOWNS.encode()),
    ],
)
def test_stored_answer_keeps_the_text_httpx_gave(
    content_type: str, default: Any, body: bytes, tmp_path: Path
) -> None:
    """This function checks that the default_encoding of the caller's httpx client holds for a stored answer too."""
    headers = {"Content-Type": content_type}
    texts = _async_texts(body, headers, tmp_path, default_encoding=default)
    assert texts == [TOWNS] * 4


def _older_entries(folder: Path) -> None:
    """
    This function turns the entries of a cache and a snapshot into those wrapkit 0.11.8 wrote.

    Args:
        folder (Path): The folder that holds both.
    """
    for path in folder.rglob("*.json"):
        entry = json.loads(path.read_text(encoding="utf-8"))
        holder = entry.get("request", entry.get("payload", entry))
        assert "default_encoding" in holder
        for name in ("default_encoding", "content_encoding"):
            holder.pop(name, None)
        path.write_text(json.dumps(entry), encoding="utf-8")


@pytest.mark.parametrize(
    ("content_type", "body", "expected"),
    [
        # The declared charset, which was not looked at.
        ("text/csv; charset=windows-1252", TOWNS.encode("windows-1252"), TOWNS),
        ("text/csv; charset=utf-8", TOWNS.encode(), TOWNS),
        # UTF-8 was recognised, whatever the headers say.
        ("text/csv; charset=windows-1252", TOWNS.encode(), TOWNS),
        ("text/csv", TOWNS.encode(), TOWNS),
        # Nothing but the bytes to go by: guessed, as before.
        ("text/csv", ("é" * 40).encode("utf-16"), "é" * 40),
        ("text/plain; charset=iso-2022-jp", "東京".encode("iso-2022-jp"), "東京"),
    ],
)
def test_older_entries_keep_their_text(
    content_type: str, body: bytes, expected: str, tmp_path: Path
) -> None:
    """This function checks the text of an answer stored by wrapkit 0.11.8, which noted nothing about it."""
    headers = {"Content-Type": content_type}
    _sync_texts(body, headers, tmp_path)
    _older_entries(tmp_path)
    cached = Undecided(session=_session(), cache_dir=tmp_path / "cache", snapshot=None)
    assert cached._send("GET", "x", cache=True).text == expected
    replaying = Snapshot(tmp_path / "snapshot", "replay")
    replayed = Undecided(session=_session(), snapshot=replaying)
    assert replayed._send("GET", "x").text == expected


def test_older_async_entries_keep_their_text(tmp_path: Path) -> None:
    """This function checks that the async client reads an answer stored by wrapkit 0.11.8 as UTF-8, as before."""
    _async_texts(TOWNS.encode(), {"Content-Type": "text/csv"}, tmp_path)
    _older_entries(tmp_path)
    offline = httpx.AsyncClient(default_encoding="windows-1252")
    client = AsyncUndecided(session=offline, cache_dir=tmp_path / "cache")
    assert asyncio.run(client._send("GET", "x", cache=True)).text == TOWNS


def test_class_encoding_wins_over_the_stored_one(tmp_path: Path) -> None:
    """This function checks that response_encoding decides the text of a stored answer, whoever stored it."""
    body = TOWNS.encode("windows-1252")
    _async_texts(body, {}, tmp_path, default_encoding="utf-8")

    class Decided(AsyncExample):
        """This class knows its service's encoding."""

        response_encoding = "windows-1252"

    offline, _ = _transport()
    client = Decided(session=offline, cache_dir=tmp_path / "cache", snapshot=None)
    assert asyncio.run(client._send("GET", "x", cache=True)).text == TOWNS


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_async_answer_with_a_non_ascii_header_is_read_back(
    encoding: str, tmp_path: Path
) -> None:
    """This function checks that a stored header with accents does not stop the async client."""
    name = "attachment; filename=População.csv"
    session = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                content=b"a",
                headers=[(b"Content-Disposition", name.encode(encoding))],
            )
        )
    )
    offline, _ = _transport()
    folder = tmp_path / "snapshot"
    for client in (
        AsyncExample(session=session, cache_dir=tmp_path / "cache", snapshot=None),
        AsyncExample(session=offline, cache_dir=tmp_path / "cache", snapshot=None),
        AsyncExample(session=session, snapshot=Snapshot(folder, "record")),
        AsyncExample(session=offline, snapshot=Snapshot(folder, "replay")),
    ):
        resp = asyncio.run(client._send("GET", "x", cache=True))
        assert resp.headers["Content-Disposition"] == name


CSV = {"Accept": "text/csv"}
JSON = {"accept": "application/json"}


def test_cache_keeps_formats_and_languages_apart(tmp_path: Path) -> None:
    """This function checks that a request's own Accept and Accept-Language are part of its cache key."""
    session = _session(*(_resp(200, str(n)) for n in range(6)))
    client = Example(session=session, cache_dir=tmp_path)

    def _ask(headers: dict[str, str] | None, method: str = "GET") -> str:
        """
        This function returns the answer to one request.

        Args:
            headers (dict[str, str] | None): The request's own headers.
            method (str): The HTTP method.

        Returns:
            str: The body.
        """
        return client._send(method, "x", headers=headers, cache=True).text

    asked: list[tuple[dict[str, str] | None, str]] = [
        (CSV, "0"),
        (JSON, "1"),
        ({**CSV, "Accept-Language": "pt"}, "2"),
        ({**CSV, "Accept-Language": "en"}, "3"),
        (None, "4"),
    ]
    for _ in range(2):
        assert [_ask(headers) for headers, _ in asked] == [text for _, text in asked]
    assert _ask({"ACCEPT": "text/csv", "X-Other": "1"}) == "0"
    assert _ask({"accept-language": "pt", "accept": "text/csv"}) == "2"
    assert _ask({"X-Other": "1", "Accept-Encoding": "gzip"}) == "4"
    assert _ask({}) == "4"
    assert _ask(CSV, "POST") == "5"
    assert _ask(CSV, "POST") == "5"
    assert len(session.calls) == 6
    names = {f.name.removesuffix(".json") for f in tmp_path.iterdir()}
    assert len(names) == 6
    assert all(re.fullmatch(r"[0-9a-f]{64}", name) for name in names)


def test_request_without_accept_keeps_its_cache_key(tmp_path: Path) -> None:
    """This function checks that a session-wide Accept and other headers leave the file name as it was."""
    session = _session(_resp(200, "1"))
    session.headers["Accept"] = "text/csv"
    client = Example(session=session, cache_dir=tmp_path, api_key=KEY)
    pairs = [("code", "X"), ("api_key", KEY)]
    client._send("GET", "x", params=pairs, headers={"X-Other": "1"}, cache=True)
    assert [f.name for f in tmp_path.iterdir()] == [f"{GET_KEY_06}.json"]


def test_async_cache_keeps_formats_apart(tmp_path: Path) -> None:
    """This function checks that the async client's cache tells two Accept headers apart too."""
    session, seen = _transport(*(httpx.Response(200, text=str(n)) for n in range(3)))
    client = AsyncExample(session=session, cache_dir=tmp_path)

    async def _run() -> list[str]:
        """
        This function asks for two formats and for none, twice each.

        Returns:
            list[str]: The bodies.
        """
        return [
            (await client._send("POST", "x", json={}, headers=headers, cache=True)).text
            for headers in (CSV, JSON, None, CSV, JSON, None)
        ]

    assert asyncio.run(_run()) == ["0", "1", "2", "0", "1", "2"]
    assert len(seen) == 3


class Prefixed(Example):
    """This class names its entries itself, as a wrapper may."""

    @override
    def _cache_key(
        self, method: str, url: str, pairs: list[tuple[str, Any]], body: object
    ) -> str:
        """
        This method puts a prefix before the default key.

        Args:
            method (str): The HTTP method.
            url (str): The URL.
            pairs (list[tuple[str, Any]]): The query parameters.
            body (object): The body.

        Returns:
            str: The key.
        """
        return "own-" + super()._cache_key(method, url, pairs, body)


@pytest.mark.parametrize("cls", [Example, Prefixed])
@pytest.mark.parametrize("stream", [False, True])
def test_snapshot_keeps_formats_apart(
    cls: type[Example], stream: bool, tmp_path: Path
) -> None:
    """This function checks that a request in two formats is recorded twice and each replays as itself."""
    directory = tmp_path / "snap"
    recording = cls(
        session=_session(*(_resp(200, text) for text in ("csv", "json", "any"))),
        cache_dir=None if stream else tmp_path / "cache",
        snapshot=Snapshot(directory, "record"),
    )
    replaying = cls(session=_session(), snapshot=Snapshot(directory, "replay"))
    for client in (recording, replaying):
        texts = [
            client._send(
                "GET", "x", headers=headers, stream=stream, cache=not stream
            ).text
            for headers in (CSV, JSON, None)
        ]
        assert texts == ["csv", "json", "any"]
    entries = {
        path.stem: json.loads(path.read_text("utf-8"))["request"]["accept_headers"]
        for path in directory.glob("entries/*/*.json")
    }
    plain = recording._cache_key("GET", "https://api.example.org/v1/x", [], None)
    assert entries.pop(plain) == {}
    assert sorted(entries.values(), key=str) == [
        {"accept": "application/json"},
        {"accept": "text/csv"},
    ]
    assert all(re.fullmatch(r"[0-9a-f]{64}", name) for name in entries)
    if not stream:  # an answer has the same name in the cache
        cached = {p.stem for p in (tmp_path / "cache").iterdir()}
        assert cached == {plain, *entries}


def test_async_snapshot_keeps_formats_apart(tmp_path: Path) -> None:
    """This function checks that the async client records and replays two formats of one request."""
    session, _ = _transport(
        httpx.Response(200, text="c"), httpx.Response(200, text="j")
    )
    offline, _ = _transport()
    for client in (
        AsyncExample(session=session, snapshot=Snapshot(tmp_path, "record")),
        AsyncExample(session=offline, snapshot=Snapshot(tmp_path, "replay")),
    ):
        assert asyncio.run(client._send("POST", "x", data="q", headers=CSV)).text == "c"
        assert (
            asyncio.run(client._send("POST", "x", data="q", headers=JSON)).text == "j"
        )
        if client.snapshot is not None and client.snapshot.replaying:
            with pytest.raises(SnapshotMiss):
                asyncio.run(client._send("POST", "x", data="q"))


@pytest.mark.parametrize("cls", [Example, Prefixed])
def test_older_snapshot_replays_a_request_with_accept(
    cls: type[Example], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that an entry wrapkit 0.11.8 wrote still answers a request with an Accept header."""
    snap = Snapshot(tmp_path, "record")
    replaying = cls(session=_session(), snapshot=Snapshot(tmp_path, "replay"))
    for path in ("x", "y"):
        url = f"https://api.example.org/v1/{path}"
        snap.put(
            "wrapkit",
            replaying._cache_key("GET", url, [], None),
            status=200,
            headers={},
            url=url,
            content=f"old {path}".encode(),
            retrieved_at="2026-12-19T10:15:30Z",
            request={
                "method": "GET",
                "url": url,
                "params": [],
                "body_sha256": None,
                "label": path,
            },
        )
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert replaying._send("GET", "x").text == "old x"
        assert caplog.messages == []  # a request without Accept is where it was
        assert replaying._send("GET", "x", headers=CSV).text == "old x"
        assert replaying._send("GET", "x", headers=JSON).text == "old x"
        assert replaying._send("GET", "y", headers=CSV).text == "old y"
    (line,) = caplog.messages  # once per client, not once per request
    assert "recorded before wrapkit told" in line
    assert "record the snapshot again" in line
    # Once recorded again, the request's own entry answers it.
    recording = cls(session=_session(_resp(200, "new")), snapshot=snap)
    recording._send("GET", "x", headers=CSV)
    assert replaying._send("GET", "x", headers=CSV).text == "new"
    assert replaying._send("GET", "x").text == "old x"


def _older_entry(
    directory: Path,
    name: str,
    text: str,
    params: Any = (),
    body: bytes | None = None,
    came_from: str | None = None,
    accept: Mapping[str, str] | None = None,
) -> None:
    """
    This function stores an answer the way wrapkit 0.11.8 or 0.11.9 did.

    Args:
        directory (Path): The snapshot folder.
        name (str): The path after the base URL.
        text (str): The answer.
        params (Any): The parameters, as name and value pairs.
        body (bytes | None): The request's body, as sent.
        came_from (str | None): The address of the answer; the request's own
            when ``None``.
        accept (Mapping[str, str] | None): The ``Accept`` headers, which
            0.11.9 stored, empty for a request without them; ``None`` for an
            entry of 0.11.8.
    """
    url = f"https://api.example.org/v1/{name}"
    if came_from is None:
        came_from = str(requests.Request("GET", url, params=params).prepare().url)
    pairs = sorted((k, str(v)) for k, v in params)
    key = hashlib.sha256(json.dumps([url, pairs], separators=(",", ":")).encode())
    if accept:
        named = [key.hexdigest(), sorted(accept.items())]
        key = hashlib.sha256(json.dumps(named, separators=(",", ":")).encode())
    Snapshot(directory, "record").put(
        "wrapkit",
        key.hexdigest(),
        status=200,
        headers={},
        url=came_from,
        content=text.encode(),
        retrieved_at="2026-12-19T10:15:30Z",
        request={
            "method": "GET",
            "url": url,
            "params": [[k, str(v)] for k, v in params],
            "body_sha256": None if body is None else _sha(body),
            "label": name,
            **({} if accept is None else {"accept_headers": dict(accept)}),
        },
    )


@pytest.mark.parametrize("accept", [None, {}], ids=["0.11.8", "0.11.9"])
def test_older_snapshot_replays_requests_whose_key_has_changed(
    accept: dict[str, str] | None, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that GET bodies, unfollowed redirects and long arrays replay from older snapshots."""
    codes = np.arange(1100)
    _older_entry(tmp_path, "body", "old body", body=b'{"a":1}', accept=accept)
    _older_entry(tmp_path, "redirect", "old redirect", accept=accept)
    _older_entry(tmp_path, "long", "old long", params=[("id", codes)], accept=accept)
    replaying = _replaying(tmp_path)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert replaying._send("GET", "body", json={"a": 1}).text == "old body"
        got = replaying._send("GET", "long", params={"id": codes})
        assert got.text == "old long"
        old = replaying._send("GET", "redirect", allow_redirects=False)
        assert old.text == "old redirect"
    (line,) = caplog.messages
    assert "allow_redirects, the body of a GET or an array of values" in line
    # The entry holds the hash of the body it answers.
    with pytest.raises(SnapshotMiss):
        replaying._send("GET", "body", json={"a": 2})


def test_older_snapshot_with_accept_headers_in_its_names(tmp_path: Path) -> None:
    """This function checks that an entry of 0.11.9 replays for its own Accept headers, and only for them."""
    csv = {"accept": "text/csv"}
    _older_entry(tmp_path, "redirect", "csv", accept=csv)
    _older_entry(tmp_path, "plain", "json", accept={})
    replaying = _replaying(tmp_path)
    options: dict[str, Any] = {"allow_redirects": False}
    assert replaying._send("GET", "redirect", headers=CSV, **options).text == "csv"
    assert replaying._send("GET", "plain", **options).text == "json"
    for name, headers in (("redirect", None), ("redirect", JSON), ("plain", CSV)):
        with pytest.raises(SnapshotMiss):
            replaying._send("GET", name, headers=headers, **options)


def test_new_entry_is_never_taken_for_an_older_one(tmp_path: Path) -> None:
    """This function checks that a request misses when only one that 0.11.9 took for the same was recorded."""
    _recorded(tmp_path, _resp(200, "plain"))._send("GET", "x")
    replaying = _replaying(tmp_path)
    assert replaying._send("GET", "x").text == "plain"
    others: list[dict[str, Any]] = [{"allow_redirects": False}, {"json": {"a": 1}}]
    for options in others:
        with pytest.raises(SnapshotMiss):
            replaying._send("GET", "x", **options)


def test_older_snapshot_never_gives_the_answer_to_another_request(
    tmp_path: Path,
) -> None:
    """This function checks that an older entry's address tells other values, and a redirect that was followed."""
    codes = np.arange(1100)
    other = np.where(codes == 550, 0, codes)
    _older_entry(tmp_path, "long", "for other", params=[("id", other), ("a", "b c")])
    _older_entry(
        tmp_path, "latest", "followed", came_from="https://api.example.org/v1/2026.csv"
    )
    _older_entry(
        tmp_path, "secure", "followed", came_from="http://api.example.org/v1/secure"
    )
    replaying = _replaying(tmp_path)
    params = [("id", other), ("a", "b c")]
    assert replaying._send("GET", "long", params=params).text == "for other"
    with pytest.raises(SnapshotMiss):
        replaying._send("GET", "long", params=[("id", codes), ("a", "b c")])
    for name in ("latest", "secure"):
        with pytest.raises(SnapshotMiss):
            replaying._send("GET", name, allow_redirects=False)
        assert replaying._send("GET", name).text == "followed"


@pytest.mark.parametrize(
    "came_from",
    [
        "https://files.example.org/data.csv?id=part-1",  # after a redirect
        "https://api.example.org/v1/long",  # the address says nothing
        "https://api.example.org/v1/long?id=printed",  # as the async client sent it
        "https://api.example.org/v1/long?id=0,1,2",  # joined after a redirect
        "https://api.example.org/v1/long?id=reversed",  # sorted after a redirect
    ],
)
def test_older_answer_whose_address_does_not_tell_is_given(
    tmp_path: Path, came_from: str
) -> None:
    """This function checks that an older snapshot still replays where the address cannot show another request."""
    codes = np.arange(1100)
    came_from = came_from.replace("printed", quote(str(codes)))
    came_from = came_from.replace("reversed", "&id=".join(map(str, codes[::-1])))
    _older_entry(tmp_path, "long", "old", params=[("id", codes)], came_from=came_from)
    assert _replaying(tmp_path)._send("GET", "long", params={"id": codes}).text == "old"


def test_snapshot_keeps_bodies_redirects_and_long_arrays_apart(tmp_path: Path) -> None:
    """This function checks that requests 0.11.8 took for one are recorded and replayed each as itself."""
    codes = np.arange(1100)
    asked: list[dict[str, Any]] = [
        {},
        {"json": {"a": 1}},
        {"json": {"a": 2}},
        {"allow_redirects": False},
        {"params": {"id": codes}},
        {"params": {"id": np.where(codes == 550, 0, codes)}},
    ]
    recording = _recorded(tmp_path, *(_resp(200, str(n)) for n in range(len(asked))))
    replaying = _replaying(tmp_path)
    for client in (recording, replaying):
        texts = [client._send("GET", "x", **request).text for request in asked]
        assert texts == [str(n) for n in range(len(asked))]


def test_answer_without_accept_never_stands_in_for_a_format(tmp_path: Path) -> None:
    """This function checks that a request with Accept misses when only the plain request was recorded."""
    recording = Example(
        session=_session(_resp(200, "plain")), snapshot=Snapshot(tmp_path, "record")
    )
    recording._send("GET", "x")
    replaying = Example(session=_session(), snapshot=Snapshot(tmp_path, "replay"))
    assert replaying._send("GET", "x").text == "plain"
    with pytest.raises(SnapshotMiss, match="holds no answer for x"):
        replaying._send("GET", "x", headers=CSV)


def test_accept_headers_are_stored_masked(tmp_path: Path) -> None:
    """This function checks that a secret in an Accept header is masked in the snapshot's entry."""
    client = Example(
        session=_session(_resp(200, "a")),
        api_key=KEY,
        snapshot=Snapshot(tmp_path, "record"),
    )
    client._send("GET", "x", headers={"Accept": f"text/csv; k={KEY}", "X-Key": KEY})
    (entry,) = tmp_path.glob("entries/*/*.json")
    stored = entry.read_text("utf-8")
    assert KEY not in stored
    request = json.loads(stored)["request"]
    assert request["accept_headers"] == {"accept": "text/csv; k=***"}


def test_test_double_without_a_body_is_answered_but_not_recorded() -> None:
    """This function checks that an answer with a status and nothing else is not logged."""

    class Lenient(Example):
        """This class hands every answer back."""

        @override
        def _check(self, resp: requests.Response, label: str) -> None:
            """
            This method accepts the answer.

            Args:
                resp (requests.Response): The answer.
                label (str): Its name.
            """

    double = _Headerless()
    client = Lenient(session=_session(double), max_retries=0)
    assert cast("object", client._send("GET", "x")) is double
    assert client.recorder is not None
    assert len(client.recorder) == 0


SECOND = "second-secret-7890"


def _redirect_pair(origin: ScriptedServer, other: ScriptedServer) -> None:
    """
    This function scripts ``origin`` to redirect once within itself, then to ``other`` under another host name.

    Args:
        origin (ScriptedServer): The server the client is pointed at.
        other (ScriptedServer): The server on another origin.
    """
    port = other.url.rsplit(":", 1)[1]
    origin.reply(302, headers={"Location": "/v1/moved"})
    origin.reply(302, headers={"Location": f"http://localhost:{port}/elsewhere"})
    other.reply(200, "ok")


def _credentials(server: ScriptedServer) -> list[tuple[str | None, str | None]]:
    """
    This function returns the key header and the second secret's header of every request a server got.

    Args:
        server (ScriptedServer): The server.

    Returns:
        list[tuple[str | None, str | None]]: ``(X-ClientId, X-Second)`` per request.
    """
    return [
        (r.headers.get("X-ClientId"), r.headers.get("X-Second"))
        for r in server.requests
    ]


def test_key_header_stays_on_the_origin_of_a_redirect(
    wrapkit_http_server: ScriptedServer,
    wrapkit_sleeps: list[float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that a redirect within the origin keeps the key header and one to another host drops it."""
    del wrapkit_sleeps
    other = ScriptedServer()
    try:
        _redirect_pair(wrapkit_http_server, other)
        client = HeaderKey(api_key=KEY, base_url=wrapkit_http_server.url + "/v1")
        client._register_secret(SECOND)
        with caplog.at_level(logging.INFO, logger=LOGGER):
            resp = client._send(
                "GET", "start", headers={"X-Second": f"Bearer {SECOND}"}
            )
        assert resp.text == "ok"
        assert _credentials(wrapkit_http_server) == [(KEY, f"Bearer {SECOND}")] * 2
        assert _credentials(other) == [(None, None)]
        assert "Not sending X-ClientId, X-Second to localhost:" in caplog.text
        assert KEY not in caplog.text
        assert SECOND not in caplog.text
    finally:
        other.close()


def test_async_key_header_stays_on_the_origin_of_a_redirect(
    wrapkit_http_server: ScriptedServer,
    wrapkit_sleeps: list[float],
) -> None:
    """This function checks the async twin: the key header goes no further than the origin."""
    del wrapkit_sleeps
    other = ScriptedServer()

    async def _run() -> str:
        """
        This function sends one request through a redirect chain.

        Returns:
            str: The final body.
        """
        async with AsyncHeaderKey(
            api_key=KEY, base_url=wrapkit_http_server.url + "/v1"
        ) as client:
            return (await client._send("GET", "start")).text

    try:
        _redirect_pair(wrapkit_http_server, other)
        assert asyncio.run(_run()) == "ok"
        assert [k for k, _ in _credentials(wrapkit_http_server)] == [KEY, KEY]
        assert [k for k, _ in _credentials(other)] == [None]
    finally:
        other.close()


def test_key_header_goes_only_to_the_base_url_origin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that a full URL on another host, port or on plain http is requested without the key."""
    urls = [
        "https://api.example.org/other/path",
        "https://files.example.org/data.zip",
        "https://api.example.org:8443/x",
        "http://api.example.org/x",
        "https://evil.test\\@api.example.org/x",
    ]
    session = _session(*(_resp() for _ in urls))
    client = HeaderKey(session=session, api_key=KEY)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for url in urls:
            client._send("GET", url)
    sent = ["X-ClientId" in call[2]["headers"] for call in session.calls]
    assert sent == [True, False, False, False, False]
    assert "Not sending X-ClientId to files.example.org: it is not" in caplog.text
    caplog.clear()
    keyless = HeaderKey(session=_session(_resp()))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        keyless._send("GET", urls[1])
    assert "Not sending" not in caplog.text


def test_key_header_without_a_base_url_goes_to_every_url() -> None:
    """This function checks that a client with no base URL (an API on several hosts) sends its key to each."""

    class Hosts(HeaderKey):
        """This class names its hosts in full URLs."""

        default_base_url = ""

    session = _session(_resp(), _resp())
    client = Hosts(session=session, api_key=KEY)
    client._send("GET", "https://a.example.org/x")
    client._send("GET", "https://b.example.org/x")
    assert [c[2]["headers"]["X-ClientId"] for c in session.calls] == [KEY, KEY]


def test_key_header_override_names_other_hosts() -> None:
    """This function checks that an override may send the key to a host of its choice and keep the check otherwise."""

    class Files(HeaderKey):
        """This class also sends its key to a file host."""

        @override
        def _key_header_for(self, path_or_url: str) -> str | None:
            """
            This method adds the file host to the base URL's origin.

            Args:
                path_or_url (str): The request's path or URL.

            Returns:
                str | None: The key header, or ``None``.
            """
            if path_or_url.startswith("https://files.example.org/"):
                return self.key_header
            return super()._key_header_for(path_or_url)

    session = _session(_resp(), _resp())
    client = Files(session=session, api_key=KEY)
    client._send("GET", "https://files.example.org/a")
    client._send("GET", "https://elsewhere.example/a")
    assert ["X-ClientId" in c[2]["headers"] for c in session.calls] == [True, False]


def test_async_key_header_goes_only_to_the_base_url_origin() -> None:
    """This function checks the async twin: no key on another host."""
    session, seen = _transport(httpx.Response(200), httpx.Response(200))
    client = AsyncHeaderKey(session=session, api_key=KEY)
    asyncio.run(client._send("GET", "x"))
    asyncio.run(client._send("GET", "https://files.example.org/x"))
    assert ["X-ClientId" in request.headers for request in seen] == [True, False]


class BodyKey(Keyless):
    """This class sends its key in the request's body."""

    key_params = ("regkey",)


class AsyncBodyKey(wk.AsyncBaseClient):
    """This class is the async twin of :class:`BodyKey`."""

    default_base_url = "https://api.example.org/v1"
    logger = package_logger(LOGGER)
    error_class = ExampleError
    key_params = ("regkey",)


def _body_redirect(
    origin: ScriptedServer, other: ScriptedServer, status: int = 307
) -> None:
    """
    This function scripts ``origin`` to redirect within itself, then to ``other``, repeating the body.

    Args:
        origin (ScriptedServer): The server the client is pointed at.
        other (ScriptedServer): The server on another origin.
        status (int): The status of both redirects.
    """
    port = other.url.rsplit(":", 1)[1]
    origin.reply(status, headers={"Location": "/v1/moved"})
    origin.reply(status, headers={"Location": f"http://localhost:{port}/elsewhere"})
    other.reply(200, "ok")


@pytest.mark.parametrize(
    "body",
    [
        {"json": {"regkey": KEY, "series": ["A"]}},
        {"data": {"regkey": KEY}},
        {"json": {"note": f"Bearer {KEY}"}},
        {"json": {"regkey": "short"}},
        {"data": f"note={KEY}".encode()},
    ],
)
@pytest.mark.parametrize("status", [307, 308])
def test_body_with_the_key_is_not_redirected_elsewhere(
    wrapkit_http_server: ScriptedServer,
    wrapkit_sleeps: list[float],
    body: dict[str, Any],
    status: int,
) -> None:
    """This function checks that a redirect repeating a body that holds the key stops at the origin, unretried."""
    other = ScriptedServer()
    try:
        _body_redirect(wrapkit_http_server, other, status)
        client = BodyKey(api_key=KEY, base_url=wrapkit_http_server.url + "/v1")
        with pytest.raises(
            requests.RequestException, match="request's body holds the key"
        ) as caught:
            client._send("POST", "start", **body)
        assert f"The {status} redirect from 127.0.0.1:" in str(caught.value)
        assert KEY not in str(caught.value)
        assert len(wrapkit_http_server.requests) == 2  # the first hop is followed
        assert other.requests == []
        assert wrapkit_sleeps == []
    finally:
        other.close()


def test_body_without_the_key_is_redirected(
    wrapkit_http_server: ScriptedServer,
) -> None:
    """This function checks that other bodies follow a 307, and that a 302 (which drops the body) is followed."""
    other = ScriptedServer()
    try:
        client = BodyKey(api_key=KEY, base_url=wrapkit_http_server.url + "/v1")
        _body_redirect(wrapkit_http_server, other)
        assert client._send("POST", "start", json={"series": "A"}).text == "ok"
        assert json.loads(other.requests[0].body) == {"series": "A"}
        _body_redirect(wrapkit_http_server, other)
        stream = io.BytesIO(b"a file is not read")
        assert client._send("POST", "start", data=stream).text == "ok"
        _body_redirect(wrapkit_http_server, other, 302)
        assert client._send("POST", "start", json={"regkey": KEY}).text == "ok"
        assert other.requests[-1].method == "GET"
        assert other.requests[-1].body == b""
    finally:
        other.close()


def test_redirect_the_caller_asked_for_is_returned(
    wrapkit_http_server: ScriptedServer,
) -> None:
    """This function checks that allow_redirects=False hands back the redirect of a body with the key."""
    location = {"Location": "http://elsewhere.example/x"}
    wrapkit_http_server.reply(307, headers=location)
    client = BodyKey(api_key=KEY, base_url=wrapkit_http_server.url)
    resp = client._send("POST", "x", json={"regkey": KEY}, allow_redirects=False)
    assert resp.status_code == 307

    async def _run() -> list[int]:
        """
        This function sends without following, by the request's option and by the session's default.

        Returns:
            list[int]: The two statuses.
        """
        async with httpx.AsyncClient() as session:
            twin = AsyncBodyKey(
                api_key=KEY, base_url=wrapkit_http_server.url, session=session
            )
            by_default = await twin._send("POST", "x", json={"regkey": KEY})
            asked = await twin._send(
                "POST", "x", json={"regkey": KEY}, allow_redirects=False
            )
            return [by_default.status_code, asked.status_code]

    assert asyncio.run(_run()) == [307, 307]


@pytest.mark.parametrize(
    "location",
    [
        "http://127.0.0.1:port/x",
        "http://127.0.0.1:99999/x",
        "http://[::1/x",
        "http://a\u2100b.example/x".encode().decode("latin-1"),
        "/Regi\xe3o",  # sent as Latin-1; requests reads UTF-8
        "http://a..b/x",
    ],
)
def test_redirect_to_a_malformed_address_is_the_wrappers_error(
    location: str, wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks that a Location that is no address goes through _transport_error, unretried."""
    wrapkit_http_server.reply(302, headers={"Location": location})
    client = Wrapping(base_url=wrapkit_http_server.url)
    # requests looks at the port again when it decides on this header.
    for headers in (None, {"Authorization": "Bearer x"}):
        with pytest.raises(ExampleError, match="Request to x failed: ") as caught:
            client._send("GET", "x", headers=headers)
        assert caught.value.__context__ is None
    plain = Example(base_url=wrapkit_http_server.url)
    with pytest.raises(requests.RequestException):
        plain._send("GET", "x")
    assert len(wrapkit_http_server.requests) == 3
    assert wrapkit_sleeps == []


@pytest.mark.parametrize("follow", [None, False])
@pytest.mark.parametrize("location", ["http://127.0.0.1:port/x", "http://[::1/x"])
def test_async_redirect_to_a_malformed_address_is_the_wrappers_error(
    location: str, wrapkit_sleeps: list[float], *, follow: bool | None
) -> None:
    """This function checks the async twin, which httpx refuses even when it is not to follow the redirect."""
    message = "The 302 redirect from api.example.org points at a malformed address: "
    for cls, error in ((AsyncWrapping, ExampleError), (AsyncExample, httpx.HTTPError)):
        session, seen = _transport(httpx.Response(302, headers={"Location": location}))
        client = cls(session=session)
        with pytest.raises(error, match=message):
            asyncio.run(client._send("GET", "x", allow_redirects=follow))
        assert len(seen) == 1
    assert wrapkit_sleeps == []


def test_malformed_redirect_that_is_not_followed(
    wrapkit_http_server: ScriptedServer,
) -> None:
    """This function checks what allow_redirects=False returns, and that an address requests cannot read is an error."""
    client = Wrapping(base_url=wrapkit_http_server.url)
    wrapkit_http_server.reply(302, headers={"Location": "http://127.0.0.1:port/x"})
    assert client._send("GET", "x", allow_redirects=False).status_code == 302
    wrapkit_http_server.reply(302, headers={"Location": "http://[::1/x"})
    with pytest.raises(ExampleError, match="Request to x failed: The 302 redirect"):
        client._send("GET", "x", allow_redirects=False)


def test_malformed_redirect_hides_the_key() -> None:
    """This function checks that a key in a malformed address is masked in the error."""
    location = {"Location": f"https://api.example.org:{KEY}/x"}
    raw = _Library(b"", location)
    raw.status = 302
    session = requests.Session()
    session.mount("https://", raw)
    client = Example(session=session, api_key=KEY)
    with pytest.raises(requests.exceptions.InvalidURL, match=r"\*\*\*") as caught:
        client._send("GET", "x")
    assert KEY not in "".join(traceback.format_exception(caught.value))
    twin_session, _ = _transport(httpx.Response(302, headers=location))
    twin = AsyncExample(session=twin_session, api_key=KEY)
    with pytest.raises(httpx.HTTPError, match=r"\*\*\*") as raised:
        asyncio.run(twin._send("GET", "x"))
    assert KEY not in "".join(traceback.format_exception(raised.value))


def test_malformed_link_hides_the_key_in_the_name_of_the_request() -> None:
    """This function checks that an address without a label is masked in the wrapper's own error."""
    link = f"https://api..example.org/x?api_key={KEY}"
    with pytest.raises(ExampleError, match=r"api_key=\*\*\*") as caught:
        Wrapping(api_key=KEY)._send("GET", link)
    assert KEY not in "".join(traceback.format_exception(caught.value))
    twin = AsyncWrapping(session=_transport()[0], api_key=KEY)
    with pytest.raises(ExampleError, match=r"api_key=\*\*\*") as caught:
        asyncio.run(twin._send("GET", link))
    assert KEY not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "link",
    [
        "https://[::1/x",
        "https://a\u2100b.example/x",
        "https://api.example.org:port/x",
        "https://api..example.org/x",
        f"https://{'a' * 64}.example/x",
    ],
)
def test_malformed_link_is_the_wrappers_error(link: str) -> None:
    """This function checks a full URL that is no address, such as a bad next-page link, in both clients."""

    class Sync(Wrapping):
        """This class has every setting that takes a URL apart."""

        key_header = "X-Key"
        rate_limits: ClassVar[Mapping[str, http.RateLimit | http.EndpointLimit]] = {
            "slow": http.RateLimit(per_minute=1000)
        }

    class Async(AsyncWrapping):
        """This class is the async twin."""

        key_header = "X-Key"
        rate_limits = Sync.rate_limits

    client = Sync(api_key=KEY)
    with pytest.raises(ExampleError, match="Request to next failed: ") as caught:
        client._send("GET", link, label="next")
    assert caught.value.__context__ is None
    session, seen = _transport()
    twin = Async(session=session, api_key=KEY)
    with pytest.raises(ExampleError, match="Request to next failed: ") as caught:
        asyncio.run(twin._send("GET", link, label="next"))
    assert caught.value.__context__ is None
    assert seen == []
    with pytest.raises(requests.exceptions.InvalidURL):
        Example()._send("GET", link)
    with pytest.raises(httpx.HTTPError):
        asyncio.run(AsyncExample(session=session)._send("GET", link))


@pytest.mark.parametrize(
    ("method", "status", "refused"),
    [
        ("POST", 307, True),
        ("POST", 308, True),
        ("PUT", 301, True),  # httpx repeats this body, unlike requests
        ("POST", 301, False),
        ("PUT", 302, False),
    ],
)
def test_async_body_with_the_key_is_not_redirected_elsewhere(
    wrapkit_http_server: ScriptedServer,
    method: str,
    status: int,
    *,
    refused: bool,
) -> None:
    """This function checks the async twin, over two hops, and that no redirect it follows carries the key."""
    other = ScriptedServer()

    async def _run() -> str:
        """
        This function sends one request with the key in its body.

        Returns:
            str: The final body.
        """
        base = wrapkit_http_server.url + "/v1"
        async with AsyncBodyKey(api_key=KEY, base_url=base) as client:
            return (await client._send(method, "start", json={"regkey": KEY})).text

    try:
        _body_redirect(wrapkit_http_server, other, status)
        if refused:
            with pytest.raises(httpx.RequestError, match="body holds the key"):
                asyncio.run(_run())
            assert len(wrapkit_http_server.requests) == 2
            assert other.requests == []
        else:
            assert asyncio.run(_run()) == "ok"
            assert KEY.encode() not in other.requests[0].body
    finally:
        other.close()


def test_password_in_the_base_url_is_not_recorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that user info stays out of records, cache entries and snapshots, and is masked in logs."""
    base = "https://someone:pass%2Fword1@api.example.org/v1"
    answer = _resp(200, "[]")
    answer.url = base + "/x"
    client = Keyless(
        session=_session(answer),
        base_url=base,
        cache_dir=tmp_path / "cache",
        snapshot=Snapshot(tmp_path / "snap", "record"),
    )
    client._send("GET", "x", cache=True)
    assert client.recorder is not None
    (item,) = client.recorder.retrievals()
    assert item.url == "https://api.example.org/v1/x"
    stored = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert b"api.example.org/v1/x" in stored
    assert b"someone" not in stored
    assert b"word1" not in stored
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        client.logger.warning("GET %s/x with pass/word1", base)
    assert "word1" not in caplog.text


@pytest.mark.parametrize("form", ["{}:@", "{}@"])
def test_key_given_as_the_user_name_is_masked(
    form: str, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a user name without a password, a common place for a key, is masked."""
    key = "FAKE/KEY-made-up-by-us"
    base = f"https://{form.format(quote(key, safe=''))}api.example.org/v1"
    failure = requests.ConnectionError(f"refused {base}/x")
    client = Keyless(session=_session(failure), base_url=base, max_retries=0)
    with pytest.raises(requests.ConnectionError) as caught:
        client._send("GET", "x")
    assert "made-up" not in str(caught.value)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        client.logger.warning("GET %s/x", base)
    assert "made-up" not in caplog.text
    # Next to a password it is a name like any other.
    named = Keyless(base_url="https://plain-user-name:pass%2Fword1@api.example.org")
    assert named._mask("plain-user-name pass/word1") == "plain-user-name ***"


def test_request_name_is_masked_wherever_it_is_shown(tmp_path: Path) -> None:
    """This function checks that a key in the address does not show in a replay miss, a retry event or a wrapper's own error."""
    seen: list[str] = []

    class Telling(Example):
        """This class words its errors itself."""

        @override
        def _on_retry(self, event: http.RetryEvent) -> None:
            """
            This method keeps the request's name.

            Args:
                event (http.RetryEvent): The retry.
            """
            seen.append(event.label)

        @override
        def _check(self, resp: requests.Response, label: str) -> None:
            """
            This method keeps the request's name.

            Args:
                resp (requests.Response): The answer.
                label (str): The name.
            """
            seen.append(label)

        @override
        def _no_attempts(self, label: str) -> Exception | None:
            """
            This method refuses the request by its name.

            Args:
                label (str): The name.

            Returns:
                Exception | None: The error.
            """
            return ExampleError(label)

    path = f"items?page=2&api_key={KEY}"
    client = Telling(session=_session(_resp(503), _resp()), api_key=KEY)
    client._send("GET", path)
    assert seen == ["items?page=2&api_key=***"] * 2
    with pytest.raises(ExampleError, match=r"^items\?page=2&api_key=\*\*\*$"):
        client._send("GET", path, retry_policy=http.RetryPolicy(max_retries=-1))
    replaying = Example(
        session=_session(), api_key=KEY, snapshot=Snapshot(tmp_path, "replay")
    )
    with pytest.raises(SnapshotMiss) as missed:
        replaying._send("GET", path)
    assert "no answer for items?page=2&api_key=***" in str(missed.value)
    assert KEY not in str(missed.value)


def test_encoded_key_is_masked_in_errors_and_snapshots(tmp_path: Path) -> None:
    """This function checks that a key with a slash is masked where the server percent-encodes or escapes it."""
    key = "ab/cd+ef==123"
    quoted = quote(key, safe="")
    escaped = key.replace("/", "\\/")
    body = f'{{"message": "no path /{quoted}/x", "key": "{escaped}"}}'
    client = Example(
        session=_session(_resp(403, body)),
        api_key=key,
        snapshot=Snapshot(tmp_path, "record"),
    )
    with pytest.raises(ExampleError) as caught:
        client._send("GET", "x")
    assert str(caught.value) == "HTTP 403 for x: no path /***/x"
    stored = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert b"no path /***/x" in stored
    assert quoted.encode() not in stored
    assert escaped.encode() not in stored


def test_too_deep_error_answer_is_the_clients_error() -> None:
    """This function checks that an error answer nested past the recursion limit raises error_class."""
    client = Example(session=_session(_resp(400, "[" * 200_000)))
    with pytest.raises(ExampleError, match=r"HTTP 400 for x: \[\[\["):
        client._send("GET", "x")


def test_one_guard_per_session_and_none_for_a_test_double() -> None:
    """This function checks that clients sharing a session share one guard, and that a stand-in session gets none."""
    shared = requests.Session()
    first = HeaderKey(api_key=KEY, session=shared)
    HeaderKey(api_key=KEY, session=shared)
    assert shared.hooks["response"] == [
        vars(shared)["_wrapkit_key_guard"].requests_hook
    ]
    later = requests.Session()
    first.session = later
    assert len(later.hooks["response"]) == 1
    assert wk._guard(object(), first.logger) is None


def _hook(calls: list[str]) -> Callable[..., None]:
    """
    This function returns a response hook of a caller's own.

    Args:
        calls (list[str]): Where it notes the URL of every answer it sees.

    Returns:
        Callable[..., None]: The hook.
    """
    return lambda resp, *_, **__: calls.append(str(resp.url))


AWAY = {"Location": "https://elsewhere.example/file"}


@pytest.mark.parametrize(
    ("give", "runs"),
    [
        (lambda f: {"response": f}, True),
        (lambda f: {"response": [f]}, True),
        (lambda f: {"response": (f,)}, True),
        (lambda f: {"response": iter([f])}, True),
        (lambda f: MappingProxyType({"response": [f]}), True),
        (lambda _: {"response": None}, False),
        (lambda _: {"response": []}, False),
        (lambda _: {}, False),
        (lambda _: None, False),
    ],
)
def test_every_form_of_session_hooks_is_kept_and_guarded(
    give: Callable[[Any], Any], runs: bool
) -> None:
    """This function checks that a session with any hooks ``requests`` takes makes a client, and may be given them later."""
    calls: list[str] = []
    hops = ["https://api.example.org/v1/x", AWAY["Location"]] if runs else []
    session, wire = _wired()
    session.hooks = give(_hook(calls))
    client = HeaderKey(session=session, api_key=KEY)
    for _ in range(2):
        wire.script = [_resp(302, headers=AWAY), _resp()]
        client._send("GET", "x")
        assert calls == hops  # the caller's hook ran once for each answer
        client._send("GET", "x")
        assert calls == [*hops, *hops[:1]]
        assert [r.headers.get("X-ClientId") for r in wire.seen] == [KEY, None, KEY]
        calls.clear()
        wire.seen.clear()
        session.hooks = give(_hook(calls))  # and once more with the hooks replaced


def test_replaced_session_hooks_keep_the_guard() -> None:
    """This function checks that the caller's own list is kept, and that a second client on the session is guarded too."""
    calls: list[str] = []
    session, wire = _wired(_resp(302, headers=AWAY))
    client = HeaderKey(session=session, api_key=KEY)
    mine = [_hook(calls)]
    session.hooks["response"] = mine
    client._send("GET", "x")
    assert session.hooks["response"] is mine  # the caller may still add to it
    assert len(mine) == 2
    session.hooks = {"response": tuple(mine)}  # holds the guard's hook already
    wire.script = [_resp(302, headers=AWAY)]
    HeaderKey(session=session, api_key="another-key-7890")._send("GET", "x")
    assert len(session.hooks["response"]) == 2
    assert [r.headers.get("X-ClientId") for r in wire.seen] == [
        KEY,
        None,
        "another-key-7890",
        None,
    ]
    assert len(calls) == 4


def test_async_replaced_event_hooks_keep_the_guard() -> None:
    """This function checks the async twin: the caller's hooks run once for each answer, and the key stays home."""
    calls: list[str] = []
    seen: list[str | None] = []

    async def _note(resp: httpx.Response) -> None:
        """
        This function notes the URL of an answer.

        Args:
            resp (httpx.Response): The answer.
        """
        calls.append(str(resp.url))

    def _answer(request: httpx.Request) -> httpx.Response:
        """
        This function redirects every request to the API.

        Args:
            request (httpx.Request): The request.

        Returns:
            httpx.Response: The answer.
        """
        seen.append(request.headers.get("X-ClientId"))
        away = request.url.host == "elsewhere.example"
        return httpx.Response(200) if away else httpx.Response(302, headers=AWAY)

    session = httpx.AsyncClient(
        transport=httpx.MockTransport(_answer), follow_redirects=True
    )
    client = AsyncHeaderKey(session=session, api_key=KEY)
    session.event_hooks = {"response": [_note]}
    asyncio.run(client._send("GET", "x"))
    session.event_hooks["response"] = cast("Any", (_note,))
    asyncio.run(client._send("GET", "x"))
    session.event_hooks = {}
    asyncio.run(AsyncHeaderKey(session=session, api_key=KEY)._send("GET", "x"))
    assert seen == [KEY, None] * 3
    assert calls == ["https://api.example.org/v1/x", AWAY["Location"]] * 2


@pytest.mark.parametrize(
    "body",
    [
        {"json": {"$$app_token": "FAKE123"}},
        {"data": {"$$app_token": "FAKE123"}},  # sent as %24%24app_token=
        {"json": {"a": {"$$app_token": "FAKE123"}}},
    ],
)
def test_guard_knows_a_body_field_that_starts_with_a_symbol(
    body: dict[str, Any],
) -> None:
    """This function checks that a redirect that would repeat a field such as ``$$app_token`` elsewhere is refused."""

    class Symbol(Example):
        """This class names its key parameter with symbols."""

        key_params = ("$$app_token",)

    session, wire = _wired(_resp(307, headers=AWAY))
    client = Symbol(session=session, max_retries=0)
    with pytest.raises(requests.RequestException, match="was not followed"):
        client._send("POST", "x", **body)
    assert len(wire.seen) == 1


def test_guard_reads_the_secrets_while_another_thread_registers_one() -> None:
    """This function checks that a redirect does not fail because a secret is registered at that moment."""
    client = HeaderKey(session=_wired()[0], api_key=KEY)
    guard = wk._guard(client.session, client.logger)
    assert guard is not None
    before = set(client._redact.secrets)
    stop = threading.Event()

    def _register() -> None:
        """This function registers secrets until it is stopped."""
        for number in itertools.count():
            if stop.is_set():
                break
            client._redact.secrets.discard(f"made-up-secret-{number - 50}")
            client._register_secret(f"made-up-secret-{number}")

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    thread = threading.Thread(target=_register)
    thread.start()
    try:
        for _ in range(3000):
            assert KEY in guard._secrets()
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(interval)
        client._redact.secrets.intersection_update(before)


def test_guard_knows_the_header_an_override_names() -> None:
    """This function checks that a key too short to be recognised stays home under a header chosen per request."""

    class Named(HeaderKey):
        """This class names its key header itself."""

        @override
        def _key_header_for(self, path_or_url: str) -> str | None:
            """
            This method names another header than ``key_header``.

            Args:
                path_or_url (str): The request's path or URL.

            Returns:
                str | None: The header.
            """
            return "X-Token"

    session, wire = _wired(_resp(302, headers=AWAY), _resp())
    Named(session=session, api_key="FAKE123")._send("GET", "x")
    assert [r.headers.get("X-Token") for r in wire.seen] == ["FAKE123", None]


def test_client_is_built_while_a_test_replaces_the_session_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that a function put in place of a session class does not stop the client."""
    stand_in = _session(_resp(200, "[]"))
    monkeypatch.setattr(requests, "Session", lambda: stand_in)
    client = HeaderKey(api_key=KEY)
    assert client.session is stand_in
    assert client._send("GET", "x").text == "[]"
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", functools.partial(real))
    twin = AsyncHeaderKey(api_key=KEY)
    assert isinstance(vars(twin.session)["_wrapkit_key_guard"], wk._KeyGuard)
    asyncio.run(twin.aclose())


def test_snapshot_masks_a_secret_the_answer_quotes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that an answer quoting the key is archived with the key masked, and still replays."""
    directory = tmp_path / "snap"
    quoted = quote(KEY, safe="")
    body = json.dumps(
        {"request": {"api_key": KEY}, "url": f"x?k={quoted}", "data": [1]}
    )
    recording = KeyedExample(
        session=_session(_resp(200, body, headers={"X-Echo": KEY})),
        api_key=KEY,
        snapshot=Snapshot(directory, "record"),
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        recording.series("A")
    assert "quotes the API key or another secret" in caplog.text
    stored = b"".join(p.read_bytes() for p in directory.rglob("*") if p.is_file())
    assert KEY.encode() not in stored
    assert quoted.encode() not in stored
    replaying = KeyedExample(session=_session(), snapshot=Snapshot(directory, "replay"))
    again = replaying.series("A")
    assert json.loads(again.text)["request"]["api_key"] == "***"
    assert again.headers["X-Echo"] == "***"
    assert json.loads(again.text)["data"] == [1]


def _stored(directory: Path) -> bytes:
    """
    This function returns everything a snapshot holds, file names included.

    Args:
        directory (Path): The snapshot folder.

    Returns:
        bytes: The names and contents of its files.
    """
    files = [p for p in sorted(directory.rglob("*")) if p.is_file()]
    return b"\n".join(p.name.encode() + b"\n" + p.read_bytes() for p in files)


#: Where a request may carry the key: the arguments of ``_send`` after the method.
PLACES: dict[str, Callable[[str], tuple[str, str, dict[str, Any]]]] = {
    "parameter": lambda k: ("GET", "x", {"params": {"api_key": k}}),
    "parameter of another name": lambda k: ("GET", "x", {"params": [("t", k)]}),
    "parameter in a list": lambda k: ("GET", "x", {"params": {"t": ["a", k]}}),
    "query of the address": lambda k: ("GET", f"x?api_key={quote(k)}&q=a%20b", {}),
    "query, another name": lambda k: ("GET", f"x?t={quote(k, safe='')}", {}),
    "path": lambda k: ("GET", f"v1/{quote(k, safe='')}/x", {}),
    "full address": lambda k: ("GET", f"https://b.example/{quote(k, safe='')}", {}),
    "user name": lambda k: ("GET", f"https://{quote(k, safe='')}:@b.example/", {}),
    "header": lambda k: ("GET", "x", {"headers": {"X-Any": k}}),
    "Accept header": lambda k: ("GET", "x", {"headers": {"Accept": f"a/b; k={k}"}}),
    "JSON field": lambda k: ("POST", "x", {"json": {"api_key": k, "q": 1}}),
    "nested JSON field": lambda k: ("POST", "x", {"json": {"a": {"api_key": k}}}),
    "JSON list": lambda k: ("POST", "x", {"json": [{"q": 1}, [f"Bearer {k}"]]}),
    "form field": lambda k: ("POST", "x", {"data": {"api_key": k, "q": "1"}}),
    "form pairs": lambda k: ("POST", "x", {"data": [("api_key", k), ("q", "1")]}),
    "text body": lambda k: ("POST", "x", {"data": f"<key>{k}</key>"}),
    "bytes body": lambda k: ("POST", "x", {"data": f"k={quote(k)}".encode()}),
}

#: The places above that no option of the client names: there a key is a value
#: like any other, and the entry is found only with the key it was recorded with.
UNNAMED = {
    "parameter of another name",
    "parameter in a list",
    "query, another name",
    "Accept header",
    "JSON list",
    "text body",
    "bytes body",
}


@pytest.mark.parametrize("cls", [Example, Prefixed])
@pytest.mark.parametrize("place", PLACES)
def test_snapshot_replays_without_the_key_wherever_it_was(
    cls: type[Example], place: str, tmp_path: Path
) -> None:
    """This function checks that a recorded request holds no key, and is found with another key and with none where the client knows the key's place."""
    key = "sekret/key+123456=="
    directory = tmp_path / "snap"
    recording = cls(
        session=_session(_resp(200, "data")),
        api_key=key,
        snapshot=Snapshot(directory, "record"),
    )
    method, path, options = PLACES[place](recording._require_key())
    recording._send(method, path, **options)
    stored = _stored(directory)
    for spelling in (key, quote(key), quote(key, safe=""), "sekret"):
        assert spelling.encode() not in stored
    assert recording.recorder is not None
    (first,) = recording.recorder.retrievals()
    for given in (key, "another-key/987654", None):
        offline = cls(
            session=_session(), api_key=given, snapshot=Snapshot(directory, "replay")
        )
        method, path, options = PLACES[place](offline._require_key())
        if place in UNNAMED and given != key:
            with pytest.raises(SnapshotMiss):
                offline._send(method, path, **options)
            continue
        assert offline._send(method, path, **options).text == "data"
        assert offline.recorder is not None
        (again,) = offline.recorder.retrievals()
        assert dataclasses.replace(again, source="network") == first


def test_snapshot_replays_a_short_key_in_a_named_field(tmp_path: Path) -> None:
    """This function checks a key too short to be recognised, or ``None`` on replay, in a field named like a key parameter."""
    for client in (
        Example(
            session=_session(*(_resp(200, t) for t in "abc")),
            api_key="demo",
            snapshot=Snapshot(tmp_path, "record"),
        ),
        Example(session=_session(), snapshot=Snapshot(tmp_path, "replay")),
    ):
        key = client._require_key()
        nested = {"auth": {"api_key": client._api_key}, "word": "demo"}
        assert client._send("POST", "x", json=nested).text == "a"
        assert client._send("POST", "x", data=[("api_key", key)]).text == "b"
        assert client._send("GET", f"x?api_key={key}&q=1").text == "c"


@pytest.mark.parametrize("header", [None, "X-Client-Id"])
def test_snapshot_replays_a_value_that_happens_to_equal_the_key(
    header: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks a client number that is also a date the build asks for: only the key in its own place is left out."""
    monkeypatch.setattr(Example, "key_header", header)
    key = "20250331"
    nested = {"from": key, "days": [key, {"day": key}], "text": f"since {key}"}
    calls: list[tuple[str, str, dict[str, Any]]] = [
        ("GET", "x", {"params": {"from": key}}),
        ("GET", "x", {"params": {"from": ["20250330", key]}}),
        ("GET", f"x?from={key}&to=20250401", {}),
        ("GET", f"days/{key}/x", {}),
        ("GET", "x", {"headers": {"Accept": f"text/csv; v={key}"}}),
        ("POST", "x", {"json": nested}),
        ("POST", "x", {"json": [key, key]}),
        ("POST", f"days/{key}", {"data": [("from", key)]}),
        ("POST", f"days/{key}/y", {"data": {"from": key}}),
        ("GET", f"days/{key}/z?q=1&", {}),
        ("POST", "x", {"data": f"from={key}"}),
    ]

    def _build(client: Example) -> list[str]:
        """
        This function asks for everything, with the key where the client puts it.

        Args:
            client (Example): The client.

        Returns:
            list[str]: The answers.
        """
        texts = []
        for method, path, options in calls:
            own = {} if header else {"api_key": client._require_key()}
            sent: dict[str, Any] = options
            data, query = options.get("data"), ""
            if isinstance(data, list):
                sent = {**options, "data": [*data, *own.items()]}
            elif isinstance(data, dict):
                sent = {**options, "data": {**data, **own}}
            elif path.endswith("&"):
                query = urlencode(own)
            else:
                sent = {**options, "params": {**options.get("params", {}), **own}}
            texts.append(client._send(method, path + query, **sent).text)
        return texts

    answers = [str(n) for n in range(len(calls))]
    recording = Example(
        session=_session(*(_resp(200, text) for text in answers)),
        api_key=key,
        snapshot=Snapshot(tmp_path, "record"),
    )
    assert _build(recording) == answers
    # The first name is the one wrapkit 0.11.8 gave the request.
    first = recording._cache_key(
        "GET", "https://api.example.org/v1/x", [("from", key)], None
    )
    assert (tmp_path / "entries" / "wrapkit" / f"{first}.json").is_file()
    # Another process, where no client has the number.
    monkeypatch.setattr(Example._redact, "secrets", set())
    for given in (None, "another-key/987654", key):
        offline = Example(
            session=_session(), api_key=given, snapshot=Snapshot(tmp_path, "replay")
        )
        assert _build(offline) == answers


def test_snapshot_takes_arrays_as_parameters(tmp_path: Path) -> None:
    """This function checks that an array is compared neither with the key's name nor with the key."""
    params = {"x": [np.array([1, 2]), np.array([3, 4])], "api_key": np.array([5, 6])}
    Example(
        session=_session(_resp(200, "data")),
        api_key=KEY,
        snapshot=Snapshot(tmp_path, "record"),
    )._send("GET", "x", params=params)
    replaying = Example(session=_session(), snapshot=Snapshot(tmp_path, "replay"))
    assert replaying._send("GET", "x", params=params).text == "data"


def test_field_named_like_the_key_still_tells_requests_apart(tmp_path: Path) -> None:
    """This function checks that only a field that holds the key is left out of a request's name."""
    recording = Example(
        session=_session(*(_resp(200, t) for t in "ab")),
        api_key=KEY,
        snapshot=Snapshot(tmp_path, "record"),
    )
    replaying = Example(session=_session(), snapshot=Snapshot(tmp_path, "replay"))
    for client in (recording, replaying):
        texts = [
            client._send("POST", "x", json={"filters": [{"api_key": name}]}).text
            for name in ("geo", "year")
        ]
        assert texts == ["a", "b"]


def test_snapshot_follows_a_next_link_that_quotes_the_key(tmp_path: Path) -> None:
    """This function checks a build that follows links holding the key, in the query or in the path."""
    key = "sekret/key+123456=="
    links = {
        "https://api.example.org/v1/items?page=1": (
            f"https://api.example.org/v1/items?api_key={quote(key, safe='')}&page=2"
        ),
        "https://api.example.org/v1/items?page=2": (
            f"https://api.example.org/v1/{quote(key, safe='')}/items?page=3"
        ),
    }

    def _follow(client: Example) -> list[str]:
        """
        This function reads every page.

        Args:
            client (Example): The client.

        Returns:
            list[str]: The pages.
        """
        seen = []
        path = "items?page=1"
        params = [("api_key", client._require_key())]
        while path:
            page = client._send("GET", path, params=params).json()
            seen.append(page["page"])
            path, params = page["next"] or "", []
        return seen

    answers = [
        _resp(200, json.dumps({"page": str(n), "next": link}))
        for n, link in enumerate([*links.values(), None], start=1)
    ]
    recording = Example(
        session=_session(*answers),
        api_key=key,
        snapshot=Snapshot(tmp_path, "record"),
    )
    assert _follow(recording) == ["1", "2", "3"]
    assert b"sekret" not in _stored(tmp_path)
    for given in (key, "another-key/987654", None):
        offline = Example(
            session=_session(), api_key=given, snapshot=Snapshot(tmp_path, "replay")
        )
        assert _follow(offline) == ["1", "2", "3"]


def test_password_in_the_base_url_is_not_needed_to_replay(tmp_path: Path) -> None:
    """This function checks that a recording made with a password in the base URL replays with another, and with none."""
    Keyless(
        session=_session(_resp(200, "data")),
        base_url="https://someone:pass%2Fword1@api.example.org/v1",
        snapshot=Snapshot(tmp_path, "record"),
    )._send("GET", "x")
    for info in ("", "other:pass-word-2@", "someone:pass%2Fword1@"):
        replaying = Keyless(
            session=_session(),
            base_url=f"https://{info}api.example.org/v1",
            snapshot=Snapshot(tmp_path, "replay"),
        )
        assert replaying._send("GET", "x").text == "data"


def test_cache_names_are_those_of_0_11_8_wherever_the_key_is(tmp_path: Path) -> None:
    """This function checks that only snapshots name a request without the key: a cached answer is still found."""
    path, body = f"v1/{KEY}/x?api_key={KEY}", {"a": {"api_key": KEY}}
    client = Example(
        session=_session(_resp(200, "1"), _resp(200, "2")),
        api_key=KEY,
        cache_dir=tmp_path / "cache",
        snapshot=Snapshot(tmp_path / "snap", "record"),
    )
    client._send("GET", path, cache=True)
    client._send("POST", path, json=body, cache=True)
    url = f"https://api.example.org/v1/{path}"
    names = {client._cache_key("GET", url, [], None)}
    names.add(client._cache_key("POST", url, [], body))
    assert {f.stem for f in (tmp_path / "cache").iterdir()} == names
    assert not names & {f.stem for f in (tmp_path / "snap").rglob("*.json")}


def test_answer_without_accept_never_stands_in_for_a_keyed_request(
    tmp_path: Path,
) -> None:
    """This function checks that a request with the key in its path and an Accept header gets no answer of another format."""
    replaying = Example(
        session=_session(), api_key=KEY, snapshot=Snapshot(tmp_path, "replay")
    )
    Snapshot(tmp_path, "record").put(
        "wrapkit",
        replaying._cache_key("GET", f"https://api.example.org/v1/{KEY}/x", [], None),
        status=200,
        headers={},
        url="https://api.example.org/",
        content=b"json",
        retrieved_at="2026-12-19T10:15:30Z",
        request={"accept_headers": {}},
    )
    with pytest.raises(SnapshotMiss):
        replaying._send("GET", f"{KEY}/x", headers={"Accept": "text/csv"})


@pytest.mark.parametrize("cls", [Example, Prefixed])
@pytest.mark.parametrize("accept", [None, "text/csv"])
@pytest.mark.parametrize(
    "place", ["path", "query of the address", "nested JSON field", "form pairs"]
)
def test_older_snapshot_replays_with_the_key_it_was_recorded_with(
    cls: type[Example],
    accept: str | None,
    place: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that an entry an older wrapkit named after the key is still found, with one line that says so."""
    method, path, options = PLACES[place](KEY)
    if accept:
        options["headers"] = {"Accept": accept}
    replaying = cls(
        session=_session(), api_key=KEY, snapshot=Snapshot(tmp_path, "replay")
    )
    url = replaying._url(path)
    body = options.get("json", options.get("data"))
    Snapshot(tmp_path, "record").put(
        "wrapkit",
        replaying._cache_key(method, url, [], body),
        status=200,
        headers={},
        url="https://api.example.org/",
        content=b"old",
        retrieved_at="2026-12-19T10:15:30Z",
        request={"method": method, "url": "", "params": [], "body_sha256": None},
    )
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(2):
            assert replaying._send(method, path, **options).text == "old"
    (line,) = caplog.messages
    assert "record the snapshot again" in line
    assert KEY not in line


def test_session_auth_leaves_no_key_in_a_snapshot(tmp_path: Path) -> None:
    """This function checks that a key an ``auth`` object adds to the request is neither stored nor needed to replay."""

    def _sign(request: requests.PreparedRequest) -> requests.PreparedRequest:
        """
        This function adds the key to the header and to the URL.

        Args:
            request (requests.PreparedRequest): The request.

        Returns:
            requests.PreparedRequest: The same request.
        """
        request.headers["Authorization"] = f"Bearer {KEY}"
        request.prepare_url(str(request.url), {"sig": KEY})
        return request

    session, wire = _wired(_resp(200, "data"))
    session.auth = _sign
    recording = Example(
        session=session, api_key=KEY, snapshot=Snapshot(tmp_path, "record")
    )
    recording._send("GET", "x?a=1")
    assert wire.seen[0].path_url == f"/v1/x?a=1&sig={KEY}"
    assert KEY.encode() not in _stored(tmp_path)
    replaying = Example(session=_session(), snapshot=Snapshot(tmp_path, "replay"))
    assert replaying._send("GET", "x?a=1").text == "data"


def test_token_too_short_to_be_masked_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a short token, stored as it is, names the next request on replay too."""
    monkeypatch.setattr(wk, "_ISSUED_TOKENS", set())
    answers = [_resp(200, '{"access_token": "demo"}'), _resp(200, "data")]
    for client in (
        Example(session=_session(*answers), snapshot=Snapshot(tmp_path, "record")),
        Example(session=_session(), snapshot=Snapshot(tmp_path, "replay")),
    ):
        wk._ISSUED_TOKENS.clear()  # as in another process
        issued = client._send("POST", "token").json()
        assert issued == {"access_token": "demo"}
        params = {"token": issued["access_token"]}
        assert client._send("GET", "x", params=params).text == "data"


@pytest.mark.parametrize("cls", [Example, AsyncExample])
def test_token_answer_is_archived_masked_and_replays(
    cls: type[wk.BaseClient | wk.AsyncBaseClient],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that the tokens an OAuth server issues are not stored, though the client gets them."""
    issued = {
        "access_token": "tok/en-0123456789",
        "token_type": "Bearer",
        "refreshToken": 'refresh"0123456789',
        "expires_in": 3600,
    }
    body = json.dumps({"data": issued}).replace("/", "\\/")

    def _send(client: Any, *args: Any, **kwargs: Any) -> Any:
        """
        This function sends a request with either client.

        Args:
            client (Any): The client.
            *args (Any): The method and path.
            **kwargs (Any): The request's options.

        Returns:
            Any: The answer.
        """
        sent = client._send(*args, **kwargs)
        return asyncio.run(sent) if cls is AsyncExample else sent

    def _build(client: Any) -> tuple[dict[str, Any], str]:
        """
        This function fetches a token and uses it in the address of the next request.

        Args:
            client (Any): The client.

        Returns:
            tuple[dict[str, Any], str]: The token answer and the data.
        """
        form = {"api_key": client._require_key()}
        token = _send(client, "POST", "token", data=form).json()["data"]
        access = token["access_token"]
        path = f"x/{quote(access, safe='')}?t={quote(access, safe='')}"
        params = {"token": access, "tokens": ("a", access)}
        headers = {"Authorization": f"Bearer {access}"}
        return token, _send(client, "GET", path, params=params, headers=headers).text

    session = (
        _transport(httpx.Response(200, text=body), httpx.Response(200, text="data"))[0]
        if cls is AsyncExample
        else _session(_resp(200, body), _resp(200, "data"))
    )
    recording = cls(
        session=cast("Any", session),
        api_key=KEY,
        snapshot=Snapshot(tmp_path, "record"),
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert _build(recording) == (issued, "data")
    assert "The answer for token quotes the API key or another secret" in caplog.text
    assert b"0123456789" not in _stored(tmp_path)
    monkeypatch.setattr(wk, "_ISSUED_TOKENS", set())  # as in another process
    offline = _transport()[0] if cls is AsyncExample else _session()
    replaying = cls(session=cast("Any", offline), snapshot=Snapshot(tmp_path, "replay"))
    token, data = _build(replaying)
    assert token == {**issued, "access_token": "***", "refreshToken": "***"}
    assert data == "data"


@pytest.mark.parametrize(
    "body",
    [
        '{"next_page_token": "0123456789", "token": "abcdefghij", "id_token": "12345678"}',
        '{"access_token": null, "refresh_token": "0123456789"}',
        '{"access_token": "broken \\escape 0123456789"}',
        "access_token,value\nabcdefghij,1\n",
    ],
)
def test_data_that_only_looks_like_a_token_is_stored_as_it_is(
    body: str, tmp_path: Path
) -> None:
    """This function checks that paging tokens and other fields are archived byte for byte."""
    client = Example(
        session=_session(_resp(200, body)), snapshot=Snapshot(tmp_path, "record")
    )
    client._send("GET", "x")
    (item,) = Snapshot(tmp_path, "replay").entries()
    assert item[2].content == body.encode()


def test_wrapper_can_mask_a_token_of_another_name(tmp_path: Path) -> None:
    """This function checks the documented way: a secret registered in ``_on_answer`` is masked in that answer."""

    class Login(Example):
        """This class gets its token in a field of its own name."""

        @override
        def _on_answer(self, resp: requests.Response, attempt: int) -> None:
            """
            This method registers the token.

            Args:
                resp (requests.Response): The answer.
                attempt (int): Ignored.
            """
            self._register_secret(resp.json()["ticket"])

    client = Login(
        session=_session(_resp(200, '{"ticket": "ticket-0123456789"}')),
        snapshot=Snapshot(tmp_path, "record"),
    )
    assert client._send("GET", "login").json() == {"ticket": "ticket-0123456789"}
    (item,) = Snapshot(tmp_path, "replay").entries()
    assert item[2].content == b'{"ticket": "***"}'


def test_deeply_nested_json_is_the_clients_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that a RecursionError from decoding too-deep JSON raises error_class, not RecursionError."""
    resp = _resp(200, "[[[[]]]]")

    def too_deep(**_: object) -> object:
        """
        This function fails as Response.json does on JSON nested too deeply.

        Args:
            **_ (object): The decoding options.

        Raises:
            RecursionError: Always.
        """
        msg = "maximum recursion depth exceeded"
        raise RecursionError(msg)

    monkeypatch.setattr(resp, "json", too_deep)
    client = HeaderKey(api_key=KEY, session=_session(resp))
    with pytest.raises(ExampleError, match="is not JSON"):
        client._decode_json(client._send("GET", "y"), "y")
