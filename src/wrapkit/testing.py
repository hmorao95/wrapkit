"""
Pytest fixtures and HTTP fakes for the wrappers' test suites.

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

The module docstring carries ``PYTEST_DONT_REWRITE`` (it holds no ``assert``),
so a conftest may import names from this module before ``pytest_plugins``
loads it without pytest warning that the module cannot be rewritten.
"""

from __future__ import annotations

import asyncio
import http as _http_status
import json as _json
import logging
import time
import types
from typing import TYPE_CHECKING, Any

import pytest
import requests
from requests.structures import CaseInsensitiveDict

from wrapkit import http
from wrapkit.log import CLI_HANDLER_FLAG

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

__all__ = [
    "FakeResponse",
    "FakeSession",
    "cli_logger_fixture",
    "isolated_home",
    "reset_cli_logger",
    "reset_throttles",
    "wrapkit_fresh_throttles",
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
    Forget every throttle's shared request history in this process.

    Throttles built with the same key share one history (and one daily
    ledger) for the life of the process, so a test that sent a request would
    otherwise make the next test wait. Throttle objects that already exist
    keep the state they hold; build clients after the reset.
    """
    with http._SHARED_LOCK:  # ruff: ignore[private-member-access] - wrapkit.testing owns these internals
        http._SHARED.clear()  # ruff: ignore[private-member-access] - wrapkit.testing owns these internals


@pytest.fixture
def wrapkit_fresh_throttles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """
    Give the test a fresh throttle history and a temporary daily ledger.

    Clears the shared throttle state before and after the test, and keeps the
    daily-quota ledgers of throttles built without a ``ledger_dir`` under
    ``tmp_path / "rate_limits"`` instead of ``~/.cache/wrapkit``. A throttle
    given its own ``ledger_dir`` keeps it. Turn it on for every test in
    ``conftest.py``::

        pytest_plugins = ["wrapkit.testing"]


        @pytest.fixture(autouse=True)
        def _fresh(wrapkit_fresh_throttles: None) -> None: ...

    Args:
        tmp_path (Path): The test's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Redirects the ledger path.

    Yields:
        None: Control to the test.
    """
    default_path = http._ledger_path  # ruff: ignore[private-member-access] - wrapkit.testing owns these internals
    ledgers = tmp_path / "rate_limits"

    def ledger_path(key: str | None, ledger_dir: Path | None) -> Path | None:
        return default_path(key, ledger_dir or ledgers)

    monkeypatch.setattr(http, "_ledger_path", ledger_path)
    reset_throttles()
    yield
    reset_throttles()


class _FakeClock:
    """A clock that stands still until a sleep moves it on."""

    def __init__(self) -> None:
        """Start at the real monotonic and wall-clock times."""
        self.slept = 0.0
        self.monotonic_start = time.monotonic()
        self.wall_start = time.time()
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        """
        Return the fake monotonic time.

        Returns:
            float: The start time plus every sleep so far.
        """
        return self.monotonic_start + self.slept

    def time(self) -> float:
        """
        Return the fake wall-clock time.

        Returns:
            float: The start time plus every sleep so far.
        """
        return self.wall_start + self.slept

    def sleep(self, seconds: float) -> None:
        """
        Record a sleep and move the clock on by it, without waiting.

        Args:
            seconds (float): The requested sleep.
        """
        self.sleeps.append(seconds)
        self.slept += max(seconds, 0.0)

    async def asleep(self, seconds: float) -> None:
        """
        Record an async sleep, move the clock on, and yield to the loop once.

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
    Return a stand-in for ``module`` with some functions replaced.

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
    Record the sleeps of wrapkit's retries and throttles instead of sleeping.

    Inside :mod:`wrapkit.http`, ``time.sleep`` and ``asyncio.sleep`` append
    the requested seconds to the returned list and return at once, and the
    monotonic and wall clocks stand still except that each sleep moves them on
    by its length, so a throttle sees exactly the time it waited pass and its
    waits come out exact. Retry jitter is removed, so backoff waits are exact
    too (1, 2, 4, ... with the default policy). Tests marked ``live`` are left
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
    return clock.sleeps


def reset_cli_logger(
    logger_or_name: logging.Logger | str, flag: str = CLI_HANDLER_FLAG
) -> None:
    """
    Undo a CLI's logging setup: drop its handlers and reset the level.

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
    Build a fixture that runs :func:`reset_cli_logger` after each test.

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
    Point ``HOME`` and ``USERPROFILE`` at an empty directory for the test.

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
    A canned :class:`requests.Response`, built without a network.

    It is a real ``requests.Response``, so everything a wrapper reads behaves
    as it would on a live answer: ``.json()`` raises a ``ValueError`` (a
    ``requests.JSONDecodeError``) when the body is not JSON, ``.ok``,
    ``.text``, ``.content``, ``.encoding``, case-insensitive ``.headers`` and
    ``raise_for_status()``. For example::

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
        Build the response; the body is empty unless one is given.

        Args:
            status_code (int): The HTTP status.
            json (object): A body to serialise as JSON (``None`` gives ``null``).
                Sets ``Content-Type: application/json`` unless ``headers``
                gives one.
            text (str | None): A text body, encoded with ``encoding`` (UTF-8
                when ``None``).
            content (bytes | None): A raw body, such as a file download.
            headers (Mapping[str, str] | None): Response headers.
            reason (str | None): The reason phrase; the standard one for the
                status when ``None`` (empty for an unknown status).
            url (str): The URL the answer came from, shown by
                ``raise_for_status``.
            encoding (str | None): What ``.text`` decodes with; ``None`` lets
                ``requests`` guess, as it does for a live answer without a
                charset.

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
        self.encoding = encoding
        if reason is None:
            try:
                reason = _http_status.HTTPStatus(status_code).phrase
            except ValueError:
                reason = ""
        self.reason = reason
        if json is not _UNSET:
            body = _json.dumps(json).encode("utf-8")
            self.headers.setdefault("Content-Type", "application/json")
        elif text is not None:
            body = text.encode(encoding or "utf-8")
        else:
            body = content or b""
        self._content = body


class FakeSession(requests.Session):
    """
    A :class:`requests.Session` that answers from a script, never the network.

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
        Keep the script.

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
        Find the answer for a request and take it off the script.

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
        Record the request and return its scripted answer, or raise it.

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
        Answer a GET.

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
        Answer a POST.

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
        Answer a HEAD.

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
        Answer a prepared request, so not even ``send`` reaches the network.

        Args:
            request (requests.PreparedRequest): The prepared request.
            **kwargs (Any): Recorded as given.

        Returns:
            requests.Response: The scripted response.
        """
        return self.request(request.method or "GET", request.url or "", **kwargs)

    def close(self) -> None:
        """Close the adapters, as a real session does, and set :attr:`closed`."""
        super().close()
        self.closed = True
