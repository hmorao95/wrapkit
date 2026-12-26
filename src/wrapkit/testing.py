"""
This module provides pytest fixtures and HTTP fakes for wrappers' test suites.

A wrapper's tests use these public names instead of patching wrapkit's
internals (the shared throttle state, the clock and sleeps of
:mod:`wrapkit.http`, the retry jitter, the daily ledger path), so a change
inside wrapkit does not break them. This module is part of wrapkit and is
the one place allowed to touch those internals.

Only test suites import this module. It imports ``pytest``, which is not a
runtime dependency of wrapkit; ``import wrapkit`` and the other modules never
import it. A wrapper registers the fixtures in its ``tests/conftest.py``::

    pytest_plugins = ["wrapkit.testing"]

No fixture is autouse; a conftest turns on the ones every test needs::

    @pytest.fixture(autouse=True)
    def _wrapkit(
        wrapkit_fresh_throttles: None, wrapkit_sleeps: list[float]
    ) -> None: ...

``wrapkit_http_server`` serves scripted answers from a local HTTP server, for
tests that need a real transport, such as a client that retries inside a
urllib3 adapter (``retries="adapter"``). With ``wrapkit_sleeps`` too, urllib3's
own retry waits are recorded on the same fake clock as wrapkit's, so such a
test asserts exact waits::

    def test_retries(wrapkit_http_server, wrapkit_sleeps):
        server = wrapkit_http_server
        for status in (503, 503, 503, 200):
            server.reply(status)

        class Client(BaseClient):
            default_base_url = server.url
            adapter_retry_args = {
                "total": 3,
                "backoff_factor": 1.0,
                "status_forcelist": (503,),
            }

        with Client(retries="adapter") as client:
            assert client._send("GET", "data").status_code == 200
        assert wrapkit_sleeps == [2.0, 4.0]  # urllib3 waits 0, 2 and 4 s
        assert len(server.requests) == 4

The module docstring carries ``PYTEST_DONT_REWRITE`` (it holds no ``assert``),
so a conftest may import names from this module before ``pytest_plugins``
loads it without pytest warning that the module cannot be rewritten.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import asyncio  # For the async sleep the fake clock replaces
import dataclasses  # For the ReceivedRequest dataclass
import http as _http_status  # For the standard reason phrase of a status code
import io  # For the open stream of a FakeResponse
import json as _json  # For the JSON body of a FakeResponse
import logging  # For resetting a CLI's logger and closing its handlers
import math  # For rounding the fake clock's start up to a whole second
import sys  # For reaching urllib3's retry module to patch its clock
import threading  # For the scripted server's thread and lock
import time  # For the real clocks the fake clock starts from and stands in for
import types  # For the stand-in modules with replaced functions
from http.server import (
    BaseHTTPRequestHandler,  # For the scripted server's request handler
    ThreadingHTTPServer,  # For the scripted server itself
)
from typing import TYPE_CHECKING, Any, ClassVar, override  # For type hints and override

import pytest  # For the fixtures this plugin provides
import requests  # For the Response and Session the fakes subclass
import urllib3  # For the open stream of a FakeResponse (a dependency of requests)
from requests.adapters import Retry  # For finding urllib3's retry module
from requests.structures import CaseInsensitiveDict  # For case-insensitive headers

from wrapkit import http  # For the throttle, clock and ledger internals it patches
from wrapkit.log import CLI_HANDLER_FLAG  # For the default flag of the CLI handlers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence  # For type hints
    from pathlib import Path  # For type hints

__all__ = [
    "FakeResponse",
    "FakeSession",
    "ReceivedRequest",
    "ScriptedServer",
    "cli_logger_fixture",
    "isolated_home",
    "reset_cli_logger",
    "reset_throttles",
    "wrapkit_fresh_throttles",
    "wrapkit_http_server",
    "wrapkit_sleeps",
]

#: What a :class:`FakeSession` hands back for a request: a response to
#: return or an exception to raise.
type Answer = requests.Response | BaseException

# The positional parameters of ``requests.Session.request`` after the URL.
_REQUEST_ARGS = (
    "params",
    "data",
    "headers",
    "cookies",
    "files",
    "auth",
    "timeout",
    "allow_redirects",
    "proxies",
    "hooks",
    "stream",
    "verify",
    "cert",
    "json",
)

# Tells "no ``json`` given" apart from ``json=None`` (a JSON ``null`` body).
_UNSET = object()


def reset_throttles() -> None:
    """
    This function forgets every throttle's shared request history in this process.

    Throttles built with the same key share one history (and one daily
    ledger) for the life of the process, so a test that sent a request would
    otherwise make the next test wait. Throttle objects that already exist
    keep the state they hold; build clients after the reset.
    """
    with http._SHARED_LOCK:  # ruff: ignore[private-member-access] - wrapkit.testing owns these internals
        http._SHARED.clear()  # ruff: ignore[private-member-access] - wrapkit.testing owns these internals


@pytest.fixture
def wrapkit_fresh_throttles(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """
    This function gives the test a fresh throttle history and a temporary daily ledger.

    Clears the shared throttle state for the test and puts it back afterwards,
    and keeps the daily-quota ledgers of throttles built without a
    ``ledger_dir`` under ``tmp_path / "rate_limits"`` instead of
    ``~/.cache/wrapkit``. A throttle given its own ``ledger_dir`` keeps it.
    Tests marked ``live`` are left alone: their requests count towards the
    provider's limit, so each waits for the ones before it and is written to
    the real ledger. Turn it on for every test in ``conftest.py``::

        pytest_plugins = ["wrapkit.testing"]


        @pytest.fixture(autouse=True)
        def _fresh(wrapkit_fresh_throttles: None) -> None: ...

    Args:
        request (pytest.FixtureRequest): Tells whether the test is ``live``.
        tmp_path (Path): The test's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Redirects the ledger path.

    Yields:
        None: Control to the test.
    """
    if request.node.get_closest_marker("live") is not None:
        yield
        return
    default_path = http._ledger_path  # ruff: ignore[private-member-access] - wrapkit.testing owns these internals
    ledgers = tmp_path / "rate_limits"

    def ledger_path(key: str | None, ledger_dir: Path | None) -> Path | None:
        return default_path(key, ledger_dir or ledgers)

    monkeypatch.setattr(http, "_ledger_path", ledger_path)
    # A new record for the test, so that the one of the live tests is kept.
    monkeypatch.setattr(http, "_SHARED", {})
    yield


class _FakeClock:
    """This class is a clock that stands still until a sleep moves it on."""

    def __init__(self) -> None:
        """
        This method starts at the next whole second of the real monotonic and wall-clock times.

        A whole-second start keeps the clock's sums exact for waits such as
        ``1.0`` or ``0.5``. From a fractional start, ``(start + 2.0) - (start +
        1.0)`` can miss ``1.0`` by a rounding step, and a throttle then asks
        for a leftover wait of a few femtoseconds that depends on the
        machine's clock. Rounding up keeps the fake times at or after any real
        time already recorded.
        """
        self.slept = 0.0
        self.monotonic_start = float(math.ceil(time.monotonic()))
        self.wall_start = float(math.ceil(time.time()))
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        """
        This method returns the fake monotonic time.

        Returns:
            float: The start time plus every sleep so far.
        """
        return self.monotonic_start + self.slept

    def time(self) -> float:
        """
        This method returns the fake wall-clock time.

        Returns:
            float: The start time plus every sleep so far.
        """
        return self.wall_start + self.slept

    def sleep(self, seconds: float) -> None:
        """
        This method records a sleep and moves the clock on by it, without waiting.

        Args:
            seconds (float): The requested sleep.
        """
        self.sleeps.append(seconds)
        self.slept += max(seconds, 0.0)

    async def asleep(self, seconds: float) -> None:
        """
        This method records an async sleep, moves the clock on, and yields to the loop once.

        Yielding keeps the scheduling of a real sleep: other tasks get a turn.

        Args:
            seconds (float): The requested sleep.
        """
        self.sleep(seconds)
        await _REAL_ASYNC_SLEEP(0)


_REAL_ASYNC_SLEEP = asyncio.sleep


def _module_proxy(
    module: types.ModuleType, **overrides: Callable[..., Any]
) -> types.SimpleNamespace:
    """
    This function returns a stand-in for ``module`` with some functions replaced.

    Every other attribute is copied from the module, so code that uses the
    stand-in sees the real module apart from the replaced functions.

    Args:
        module (types.ModuleType): The module to imitate.
        **overrides (Callable[..., Any]): Replacement functions by name.

    Returns:
        types.SimpleNamespace: The stand-in.
    """
    proxy = types.SimpleNamespace(**vars(module))
    for name, func in overrides.items():
        setattr(proxy, name, func)
    return proxy


@pytest.fixture
def wrapkit_sleeps(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> list[float]:
    """
    This function records the sleeps of wrapkit's retries and throttles instead of sleeping.

    Inside :mod:`wrapkit.http`, ``time.sleep`` and ``asyncio.sleep`` append
    the requested seconds to the returned list and return at once, and the
    monotonic and wall clocks stand still except that each sleep moves them on
    by its length, so a throttle sees exactly the time it waited pass and its
    waits come out exact. Retry jitter is removed, so backoff waits are exact
    too (1, 2, 4, ... with the default policy). urllib3's ``Retry`` (the
    retries of an adapter session, :class:`~wrapkit.http.ThrottledRetry`
    included) sleeps and reads the wall clock (for an HTTP-date
    ``Retry-After``) on the same fake clock, so its waits land in the same
    list, in order with the throttle's; urllib3 skips a wait of 0, so its
    first backoff wait leaves no entry. Tests marked ``live`` are left
    alone: they really sleep, which keeps them within the provider's limit,
    and the list stays empty. Use it in ``conftest.py``::

        pytest_plugins = ["wrapkit.testing"]


        @pytest.fixture(autouse=True)
        def _instant(wrapkit_sleeps: list[float]) -> None: ...

    or ask for ``wrapkit_sleeps`` in a test to assert the waits.

    Args:
        request (pytest.FixtureRequest): Tells whether the test is ``live``.
        monkeypatch (pytest.MonkeyPatch): Patches :mod:`wrapkit.http`.

    Returns:
        list[float]: The requested sleeps in seconds, in order.
    """
    clock = _FakeClock()
    if request.node.get_closest_marker("live") is not None:
        return clock.sleeps
    monkeypatch.setattr(
        http,
        "time",
        _module_proxy(
            time, sleep=clock.sleep, monotonic=clock.monotonic, time=clock.time
        ),
    )
    monkeypatch.setattr(http, "asyncio", _module_proxy(asyncio, sleep=clock.asleep))
    monkeypatch.setattr(http, "_jitter", lambda: 1.0)
    # urllib3's retry module, reached through requests (urllib3 is requests'
    # dependency, not wrapkit's): Retry.sleep and Retry-After dates use it.
    monkeypatch.setattr(
        sys.modules[Retry.__module__],
        "time",
        _module_proxy(time, sleep=clock.sleep, time=clock.time),
    )
    return clock.sleeps


@dataclasses.dataclass(frozen=True)
class ReceivedRequest:
    """
    This class holds a request that :class:`ScriptedServer` received.

    Attributes:
        method (str): The HTTP method, as sent.
        path (str): The path, without the query string.
        query (str): The raw query string, ``""`` when there is none.
        headers (Mapping[str, str]): The request headers, looked up in any
            case.
        body (bytes): The body (read by its ``Content-Length``).
    """

    method: str
    path: str
    query: str
    headers: Mapping[str, str]
    body: bytes


class _ScriptedHandler(BaseHTTPRequestHandler):
    """This class answers every request, whatever its method, from a server's script."""

    protocol_version = "HTTP/1.1"  # keep-alive, as urllib3 expects
    server_version = "wrapkit-test"
    timeout = 10  # a kept-alive connection left idle is closed after this
    script: ClassVar[ScriptedServer]

    def __getattr__(self, name: str) -> Callable[[], None]:
        """
        This method answers any method: ``do_GET``, ``do_PATCH``, ``do_PURGE``, ...

        Args:
            name (str): The attribute looked up.

        Returns:
            Callable[[], None]: The answering method, for ``do_*`` names.

        Raises:
            AttributeError: For any other name.
        """
        if name.startswith("do_"):
            return self._answer
        raise AttributeError(name)

    def _answer(self) -> None:
        """This method records the request, then sends the next scripted answer."""
        length = int(self.headers.get("Content-Length") or 0)
        path, _, query = self.path.partition("?")
        received = ReceivedRequest(
            self.command,
            path,
            query,
            CaseInsensitiveDict(self.headers.items()),
            self.rfile.read(length) if length else b"",
        )
        status, body, headers = self.script._take(received)  # ruff: ignore[private-member-access] - the server's own handler
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        if not any(name.lower() == "content-length" for name in headers):
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        """
        This method keeps the server quiet: no access line on stderr.

        Args:
            format (str): The message format.
            *args (Any): Its arguments.
        """
        del format, args


class ScriptedServer:
    """
    This class is a threaded HTTP server on ``127.0.0.1`` that answers from a script.

    Queue answers with :meth:`reply`; they are served in order, whatever the
    method, and the last one repeats once the queue runs out (before any is
    queued, every request gets a 200 with an empty body). Every request is
    recorded in :attr:`requests`. It binds a free port on the loopback
    interface only. The ``wrapkit_http_server`` fixture builds one and shuts
    it down after the test; outside it, call :meth:`close`.

    Attributes:
        url (str): The base URL, ``http://127.0.0.1:<port>``.
        requests (list[ReceivedRequest]): The requests received, in order.
    """

    def __init__(self) -> None:
        """This method starts serving on a free loopback port, in a background thread."""
        self._lock = threading.Lock()
        self._answers: list[tuple[int, bytes, dict[str, str]]] = []
        self._last: tuple[int, bytes, dict[str, str]] = (200, b"", {})
        self.requests: list[ReceivedRequest] = []
        handler = type("_Handler", (_ScriptedHandler,), {"script": self})
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="wrapkit-http-server",
            daemon=True,
        )
        self._thread.start()

    def reply(
        self,
        status: int,
        body: bytes | str = b"",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """
        This method queues an answer.

        Args:
            status (int): The HTTP status.
            body (bytes | str): The body; a str is sent as UTF-8. Not sent
                to a HEAD request.
            headers (Mapping[str, str] | None): Answer headers;
                ``Content-Length`` is added unless given.
        """
        data = body.encode("utf-8") if isinstance(body, str) else body
        with self._lock:
            self._answers.append((status, data, dict(headers or {})))

    def _take(self, received: ReceivedRequest) -> tuple[int, bytes, dict[str, str]]:
        """
        This method records a request and returns its answer.

        Args:
            received (ReceivedRequest): The request.

        Returns:
            tuple[int, bytes, dict[str, str]]: The status, body and headers.
        """
        with self._lock:
            self.requests.append(received)
            if self._answers:
                self._last = self._answers.pop(0)
            return self._last

    def close(self) -> None:
        """This method stops serving and frees the port."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture
def wrapkit_http_server() -> Iterator[ScriptedServer]:
    """
    This function serves scripted HTTP answers from ``127.0.0.1`` for the test.

    A :class:`ScriptedServer` on a free loopback port, shut down after the
    test. Queue answers with ``reply`` and read what arrived from
    ``requests``::

        def test_retry(wrapkit_http_server):
            wrapkit_http_server.reply(503)
            wrapkit_http_server.reply(200, b'{"ok": true}')
            url = f"{wrapkit_http_server.url}/data?q=1"
            ...
            assert wrapkit_http_server.requests[0].query == "q=1"

    Yields:
        ScriptedServer: The running server.
    """
    server = ScriptedServer()
    try:
        yield server
    finally:
        server.close()


def reset_cli_logger(
    logger_or_name: logging.Logger | str, flag: str = CLI_HANDLER_FLAG
) -> None:
    """
    This function undoes a CLI's logging setup: drops its handlers and resets the level.

    Removes and closes the handlers :func:`wrapkit.log.configure_logging`
    attached (those carrying the ``flag`` attribute), so no log file stays
    open, and sets the logger's level back to ``NOTSET``. Other handlers,
    such as the package logger's ``NullHandler``, stay.

    Args:
        logger_or_name (logging.Logger | str): The package logger or its name.
        flag (str): The attribute that marks the CLI handlers; pass the
            wrapper's own when its CLI uses a different one.
    """
    logger = (
        logging.getLogger(logger_or_name)
        if isinstance(logger_or_name, str)
        else logger_or_name
    )
    for handler in list(logger.handlers):
        if getattr(handler, flag, False):
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(logging.NOTSET)


def cli_logger_fixture(
    logger_or_name: logging.Logger | str,
    flag: str = CLI_HANDLER_FLAG,
    *,
    autouse: bool = True,
) -> Callable[[], Iterator[None]]:
    """
    This function builds a fixture that runs :func:`reset_cli_logger` after each test.

    Assign it to a name in ``conftest.py``; pytest finds it there::

        from wrapkit.testing import cli_logger_fixture

        _reset_cli_logger = cli_logger_fixture("pyexample")

    Args:
        logger_or_name (logging.Logger | str): The package logger or its name.
        flag (str): The attribute that marks the CLI handlers.
        autouse (bool): Run it for every test without asking for it.

    Returns:
        Callable[[], Iterator[None]]: The fixture.
    """

    @pytest.fixture(autouse=autouse)
    def _reset_cli_logger() -> Iterator[None]:
        yield
        reset_cli_logger(logger_or_name, flag)

    return _reset_cli_logger


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    This function points ``HOME`` and ``USERPROFILE`` at an empty directory for the test.

    ``Path.home()`` and ``os.path.expanduser`` then resolve there on every
    platform (``USERPROFILE`` on Windows, ``HOME`` elsewhere), so default
    caches, ledgers and config files never touch the real home. The directory
    is ``tmp_path / "home"``, apart from the files a test writes to
    ``tmp_path``. Use it in ``conftest.py``::

        pytest_plugins = ["wrapkit.testing"]


        @pytest.fixture(autouse=True)
        def _home(isolated_home: Path) -> None: ...

    Args:
        tmp_path (Path): The test's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Sets the environment variables.

    Returns:
        Path: The fake home directory.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


class FakeResponse(requests.Response):
    """
    This class is a canned :class:`requests.Response`, built without a network.

    It is a real ``requests.Response``, so everything a wrapper reads behaves
    as it would on a live answer: ``.json()`` raises a ``ValueError`` (a
    ``requests.JSONDecodeError``) when the body is not JSON, ``.ok``,
    ``.text``, ``.content``, ``.encoding``, case-insensitive ``.headers`` and
    ``raise_for_status()``, and reading it in pieces (``iter_content``,
    ``iter_lines``) or in a ``with`` block. Only ``encoding`` has a default of
    its own, UTF-8. For example::

        FakeResponse(json={"data": []})
        FakeResponse(429, headers={"Retry-After": "5"})
        FakeResponse(503, text="<html>Service Unavailable</html>")
    """

    def __init__(
        self,
        status_code: int = 200,
        *,
        json: object = _UNSET,
        text: str | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        reason: str | None = None,
        url: str = "https://example.test/",
        encoding: str | None = "utf-8",
    ) -> None:
        """
        This method builds the response; the body is empty unless one is given.

        Args:
            status_code (int): The HTTP status.
            json (object): A body to serialise as JSON (``None`` gives ``null``).
                Sets ``Content-Type: application/json`` unless ``headers``
                gives one.
            text (str | None): A text body, encoded with the encoding that
                ``.text`` reads it with (UTF-8 when it has to guess).
            content (bytes | None): A raw body, such as a file download.
            headers (Mapping[str, str] | None): Response headers.
            reason (str | None): The reason phrase; the standard one for the
                status when ``None`` (empty for an unknown status).
            url (str): The URL the answer came from, shown by
                ``raise_for_status``.
            encoding (str | None): What ``.text`` decodes with, whatever
                ``headers`` says. ``None`` takes it from the ``Content-Type``,
                as for a live answer: its charset, ISO-8859-1 for a text
                without one, and a guess from the body without that header.

        Raises:
            ValueError: If more than one of ``json``, ``text`` and ``content``
                is given.
        """
        super().__init__()
        given = [json is not _UNSET, text is not None, content is not None]
        if sum(given) > 1:
            msg = "Give at most one of json, text and content."
            raise ValueError(msg)
        self.status_code = status_code
        self.headers = CaseInsensitiveDict(headers or {})
        self.url = url
        if reason is None:
            try:
                reason = _http_status.HTTPStatus(status_code).phrase
            except ValueError:
                reason = ""
        self.reason = reason
        if json is not _UNSET:
            self.headers.setdefault("Content-Type", "application/json")
        self.encoding = encoding or requests.utils.get_encoding_from_headers(
            self.headers
        )
        if json is not _UNSET:
            body = _json.dumps(json).encode("utf-8")
        elif text is not None:
            body = text.encode(self.encoding or "utf-8")
        else:
            body = content or b""
        # The body as a response that has been read keeps it, and once more as
        # the open stream that a live answer has.
        self._content = body
        self._content_consumed = True
        self.raw = urllib3.HTTPResponse(
            io.BytesIO(body), status=status_code, preload_content=False
        )


class FakeSession(requests.Session):
    """
    This class is a :class:`requests.Session` that answers from a script, never the network.

    Answers are responses to return or exceptions to raise. Positional
    answers are used once each, in order. ``routes`` maps a URL substring to
    an answer, used for every request whose URL contains it, or to a list of
    answers used once each in order; the first matching route wins and an
    exhausted list falls back to the positional answers. A request with no
    answer left fails the test with an ``AssertionError``. Every request is
    recorded in :attr:`calls` as ``(method, url, kwargs)``, with the keyword
    arguments exactly as the caller passed them. For example::

        session = FakeSession(
            FakeResponse(503),
            FakeResponse(json={"value": 1}),
            routes={"/metadata": FakeResponse(json={"name": "x"})},
        )

    ``headers``, ``mount`` and the adapters are a real session's, and
    ``close()`` sets :attr:`closed`. Being a ``requests.Session`` it can be
    passed wherever one is expected.

    Attributes:
        calls (list[tuple[str, str, dict[str, Any]]]): The requests made.
        answers (list[Answer]): Positional answers not used yet.
        routes (dict[str, Answer | list[Answer]]): Answers by URL substring.
        closed (bool): Whether ``close()`` was called.
    """

    def __init__(
        self,
        *answers: Answer,
        routes: Mapping[str, Answer | Sequence[Answer]] | None = None,
    ) -> None:
        """
        This method keeps the script.

        Args:
            *answers (Answer): Answers used once each, in order.
            routes (Mapping[str, Answer | Sequence[Answer]] | None): Answers
                by URL substring: one used for every match, or a sequence
                used once each.
        """
        super().__init__()
        self.answers: list[Answer] = list(answers)
        self.routes: dict[str, Answer | list[Answer]] = {
            part: (
                answer
                if isinstance(answer, (requests.Response, BaseException))
                else list(answer)
            )
            for part, answer in (routes or {}).items()
        }
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.closed = False

    def _next_answer(self, method: str, url: str) -> Answer:
        """
        This method finds the answer for a request and takes it off the script.

        Args:
            method (str): The HTTP method.
            url (str): The URL.

        Returns:
            Answer: The answer.

        Raises:
            AssertionError: If the script has no answer left for the request.
        """
        for part, answer in self.routes.items():
            if part not in url:
                continue
            if not isinstance(answer, list):
                return answer
            if answer:
                return answer.pop(0)
        if self.answers:
            return self.answers.pop(0)
        msg = f"FakeSession has no answer left for {method} {url}"
        raise AssertionError(msg)

    def request(
        self, method: str | bytes, url: str | bytes, *args: Any, **kwargs: Any
    ) -> requests.Response:
        """
        This method records the request and returns its scripted answer, or raises it.

        Args:
            method (str | bytes): The HTTP method.
            url (str | bytes): The URL.
            *args (Any): ``params``, ``data``, ... in the order
                ``requests.Session.request`` takes them; recorded by name.
            **kwargs (Any): Recorded as given.

        Returns:
            requests.Response: The scripted response.
        """
        method = (method.decode() if isinstance(method, bytes) else method).upper()
        url = url.decode() if isinstance(url, bytes) else url
        kwargs.update(zip(_REQUEST_ARGS, args, strict=False))
        self.calls.append((method, url, kwargs))
        answer = self._next_answer(method, url)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def get(self, url: str | bytes, *args: Any, **kwargs: Any) -> requests.Response:
        """
        This method answers a GET.

        Args:
            url (str | bytes): The URL.
            *args (Any): ``params``, as ``requests.Session.get`` takes it;
                recorded by name.
            **kwargs (Any): Recorded as given.

        Returns:
            requests.Response: The scripted response.
        """
        kwargs.update(zip(("params",), args, strict=False))
        return self.request("GET", url, **kwargs)

    def post(self, url: str | bytes, *args: Any, **kwargs: Any) -> requests.Response:
        """
        This method answers a POST.

        Args:
            url (str | bytes): The URL.
            *args (Any): ``data`` and ``json``, as ``requests.Session.post``
                takes them; recorded by name.
            **kwargs (Any): Recorded as given.

        Returns:
            requests.Response: The scripted response.
        """
        kwargs.update(zip(("data", "json"), args, strict=False))
        return self.request("POST", url, **kwargs)

    def head(self, url: str | bytes, **kwargs: Any) -> requests.Response:
        """
        This method answers a HEAD.

        Args:
            url (str | bytes): The URL.
            **kwargs (Any): Recorded as given.

        Returns:
            requests.Response: The scripted response.
        """
        return self.request("HEAD", url, **kwargs)

    def send(
        self, request: requests.PreparedRequest, **kwargs: Any
    ) -> requests.Response:
        """
        This method answers a prepared request, so not even ``send`` reaches the network.

        Args:
            request (requests.PreparedRequest): The prepared request.
            **kwargs (Any): Recorded as given.

        Returns:
            requests.Response: The scripted response.
        """
        return self.request(request.method or "GET", request.url or "", **kwargs)

    def close(self) -> None:
        """This method closes the adapters, as a real session does, and sets :attr:`closed`."""
        super().close()
        self.closed = True
