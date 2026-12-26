"""This module tests :mod:`wrapkit.testing` (its fixtures run here as a wrapper uses them)."""

from __future__ import annotations  # For postponed evaluation of annotations

import asyncio  # For running the async retry and throttle test
import contextlib  # For closing a scripted server
import email.utils  # For an HTTP-date Retry-After header
import io  # For the empty body of a urllib3 response
import json  # For reading the daily ledger file
import logging  # For the loggers and handlers of the CLI-logger tests
import os  # For the child process's environment and the home variables
import subprocess  # For running a fresh Python that imports wrapkit  # ruff: ignore[suspicious-subprocess-import] - runs this Python with a fixed argv
import sys  # For the running Python's executable
import time  # For timing the retry loop and the real clock functions
from pathlib import Path  # For the source path and the temporary directories
from typing import TYPE_CHECKING, Any, ClassVar  # For type hints

import httpx  # For the async mock transport and its responses
import pytest  # For fixtures, parametrization and pytester
import requests  # For real sessions and requests and their errors
from requests.adapters import (
    HTTPAdapter,  # For the adapter mounted on a fake session
    Retry,  # For urllib3's retries on the fake clock
)
from urllib3.response import HTTPResponse  # For the responses urllib3's Retry reads

from wrapkit import http  # For the throttles, retries and their internals
from wrapkit.client import BaseClient  # For the adapter-mode example client
from wrapkit.testing import (
    FakeResponse,  # For canned responses
    FakeSession,  # For the scripted session under test
    ScriptedServer,  # For the scripted HTTP server under test
    reset_cli_logger,  # For the CLI-logger reset under test
    reset_throttles,  # For the throttle reset under test
)

if TYPE_CHECKING:
    from collections.abc import Mapping  # For type hints

pytest_plugins = ["wrapkit.testing", "pytester"]


def test_importing_wrapkit_does_not_import_pytest() -> None:
    """This function checks that only wrapkit.testing needs pytest and the runtime modules never load it."""
    code = (
        "import sys\n"
        "import wrapkit, wrapkit.cache, wrapkit.cli, wrapkit.http, wrapkit.log\n"
        "print('pytest' in sys.modules)\n"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src}
    out = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- #
# Throttle state
# --------------------------------------------------------------------------- #


def test_reset_throttles_forgets_shared_history() -> None:
    """This function checks that a throttle built after the reset does not wait on an earlier request."""
    http.Throttle(1.0, key="reset.example").wait()
    assert "reset.example" in http._SHARED
    reset_throttles()
    assert http._SHARED == {}


def test_fresh_throttles_keeps_ledgers_under_tmp_path(
    wrapkit_fresh_throttles: None, tmp_path: Path
) -> None:
    """This function checks that default ledgers go to tmp_path and an explicit ledger_dir is kept."""
    assert http._SHARED == {}
    limit = http.RateLimit(per_day=5)
    http.Throttle(limit=limit, key="ledger.example").wait()
    assert json.loads((tmp_path / "rate_limits" / "ledger.example.json").read_text())
    own = tmp_path / "own"
    assert http._ledger_path("k", own) == own / "k.json"
    assert http._ledger_path(None, None) is None


# --------------------------------------------------------------------------- #
# Sleeps and the clock
# --------------------------------------------------------------------------- #


def test_sleeps_make_retry_loop_instant(wrapkit_sleeps: list[float]) -> None:
    """This function checks that a real retry loop records exact, jitter-free waits and never sleeps."""
    session = FakeSession(FakeResponse(503), FakeResponse(500), FakeResponse(200))
    started = time.perf_counter()
    resp = http.get_with_retries(session, "https://example.test/data")
    assert resp.status_code == 200
    assert wrapkit_sleeps == [1.0, 2.0]
    assert time.perf_counter() - started < 1.0


def _patched_time() -> Any:
    """
    This function returns what :mod:`wrapkit.http` currently uses as its ``time`` module.

    Returns:
        Any: The module, or the stand-in ``wrapkit_sleeps`` put there.
    """
    return vars(http)["time"]


def test_sleeps_move_the_throttle_clock(wrapkit_sleeps: list[float]) -> None:
    """This function checks that a throttle waits exactly its interval, and the clock moves by the wait."""
    clock = _patched_time()
    before = clock.monotonic(), clock.time()
    throttle = http.Throttle(0.5)
    for _ in range(3):
        throttle.wait()
    assert wrapkit_sleeps == [2.0, 2.0]
    assert clock.monotonic() == before[0] + 4.0
    assert clock.time() == before[1] + 4.0
    # Everything else in the module is the real one.
    assert clock.perf_counter is time.perf_counter


def test_sleeps_start_on_a_whole_second(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """This function checks that the fake clock starts on a whole second, so a throttle leaves no rounding leftover."""
    # From this real start, (start + 2.0) - (start + 1.0) falls short of 1.0.
    monkeypatch.setattr(time, "monotonic", lambda: 6.042496408799793)
    monkeypatch.setattr(time, "time", lambda: 1_766_180_000.123)
    sleeps = request.getfixturevalue("wrapkit_sleeps")
    clock = _patched_time()
    assert (clock.monotonic(), clock.time()) == (7.0, 1_766_180_001.0)
    throttle = http.Throttle(1.0)
    throttle.wait()
    throttle.wait()
    clock.sleep(1.0)  # A retry's backoff, which already spaces the next request.
    throttle.wait()
    assert sleeps == [1.0, 1.0]


def test_sleeps_ignore_negative_waits(wrapkit_sleeps: list[float]) -> None:
    """This function checks that a negative sleep is recorded but does not move the clock back."""
    clock = _patched_time()
    before = clock.monotonic()
    clock.sleep(-1.0)
    assert wrapkit_sleeps == [-1.0]
    assert clock.monotonic() == before


def test_sleeps_async(wrapkit_sleeps: list[float]) -> None:
    """This function checks that async retries and throttles record their waits too."""
    answers = [httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200)]
    throttle = http.AsyncThrottle(0.5)

    async def _run() -> list[int]:
        """This function retries once, then takes the throttle's next turn."""
        transport = httpx.MockTransport(lambda _request: answers.pop(0))
        async with httpx.AsyncClient(transport=transport) as client:
            first = await http.aget_with_retries(
                client, "https://example.test/", throttle=throttle
            )
            await throttle.await_turn()
        return [first.status_code]

    assert asyncio.run(_run()) == [200]
    # The retry waits out Retry-After; the next turn waits the rest of 2 s.
    assert wrapkit_sleeps == [7.0, 2.0]


def test_plugin_in_a_wrapper_suite(pytester: pytest.Pytester) -> None:
    """
    This function runs a small suite set up the way a wrapper's conftest uses the module.

    The conftest imports names before ``pytest_plugins`` loads the module
    (no rewrite warning, even with warnings as errors) and builds the CLI
    logger fixture; a ``live`` test keeps the real clock, sleeps and jitter,
    and the request history of the live tests before it.
    """
    reset_throttles()
    pytester.makeini(
        "[pytest]\nfilterwarnings =\n    error\n"
        "markers =\n    live: hits the real API\n"
    )
    pytester.makeconftest(
        """
        from wrapkit.testing import cli_logger_fixture

        pytest_plugins = ["wrapkit.testing"]

        _reset_cli_logger = cli_logger_fixture("demo_cli")
        """
    )
    pytester.makepyfile(
        """
        import logging
        import time

        import pytest

        from wrapkit import http
        from wrapkit.log import CLI_HANDLER_FLAG


        @pytest.mark.live
        def test_live(wrapkit_sleeps):
            assert http.time is time
            assert wrapkit_sleeps == []


        LIMIT = http.RateLimit(requests_per_second=100)


        @pytest.mark.live
        def test_live_request(wrapkit_fresh_throttles, tmp_path):
            http.Throttle(limit=LIMIT, key="live.example").wait()
            ledger = http._ledger_path("live.example", None)
            assert ledger is not None and tmp_path not in ledger.parents


        def test_offline_between(wrapkit_fresh_throttles, tmp_path):
            assert http._SHARED == {}
            http.Throttle(limit=LIMIT, key="offline.example").wait()
            ledger = http._ledger_path("offline.example", None)
            assert ledger is not None and tmp_path in ledger.parents


        @pytest.mark.live
        def test_next_live_request_counts_the_first(wrapkit_fresh_throttles):
            assert list(http._SHARED) == ["live.example"]


        def test_offline(wrapkit_sleeps):
            assert http.time is not time
            assert http._jitter() == 1.0


        def test_cli_run_adds_handler():
            handler = logging.NullHandler()
            setattr(handler, CLI_HANDLER_FLAG, True)
            logging.getLogger("demo_cli").addHandler(handler)
            logging.getLogger("demo_cli").setLevel(logging.DEBUG)


        def test_cli_logger_was_reset():
            assert logging.getLogger("demo_cli").handlers == []
            assert logging.getLogger("demo_cli").level == logging.NOTSET
        """
    )
    result = pytester.runpytest_inprocess("-p", "no:cov", "-p", "no:cacheprovider")
    reset_throttles()
    result.assert_outcomes(passed=7)


# --------------------------------------------------------------------------- #
# CLI logger and home
# --------------------------------------------------------------------------- #


def _add_handlers(logger: logging.Logger, flag: str) -> logging.Handler:
    """
    This function attaches a flagged handler and a plain one, as a CLI run would.

    Args:
        logger (logging.Logger): The logger.
        flag (str): The flag attribute to set on the first handler.

    Returns:
        logging.Handler: The plain handler, which must survive a reset.
    """
    flagged = logging.StreamHandler()
    setattr(flagged, flag, True)
    plain = logging.NullHandler()
    logger.addHandler(flagged)
    logger.addHandler(plain)
    logger.setLevel(logging.DEBUG)
    return plain


@pytest.mark.parametrize("by_name", [True, False])
def test_reset_cli_logger(by_name: bool) -> None:
    """This function checks that flagged handlers go, others stay, and the level is reset."""
    logger = logging.getLogger("wrapkit_testing_demo")
    plain = _add_handlers(logger, "_custom_flag")
    reset_cli_logger(logger.name if by_name else logger, "_custom_flag")
    assert logger.handlers == [plain]
    assert logger.level == logging.NOTSET
    logger.removeHandler(plain)


def test_isolated_home(isolated_home: Path, tmp_path: Path) -> None:
    """This function checks that ``~`` resolves to an empty directory under tmp_path."""
    assert isolated_home == tmp_path / "home"
    assert list(isolated_home.iterdir()) == []
    assert os.environ["HOME"] == os.environ["USERPROFILE"] == str(isolated_home)
    assert Path("~").expanduser() == isolated_home


# --------------------------------------------------------------------------- #
# FakeResponse
# --------------------------------------------------------------------------- #


def test_fake_response_json() -> None:
    """This function checks that a JSON body decodes, with a JSON content type and the status phrase."""
    resp = FakeResponse(json={"a": [1, 2]})
    assert resp.json() == {"a": [1, 2]}
    assert resp.ok
    assert resp.reason == "OK"
    assert resp.headers["content-type"] == "application/json"
    assert resp.encoding == "utf-8"
    assert FakeResponse(json=None).json() is None


def test_fake_response_text_and_errors() -> None:
    """This function checks that a non-JSON body raises ValueError and an error status raises HTTPError."""
    resp = FakeResponse(503, text="<html>Down</html>", headers={"Retry-After": "5"})
    assert resp.text == "<html>Down</html>"
    assert resp.content == b"<html>Down</html>"
    assert resp.headers["retry-after"] == "5"
    assert not resp.ok
    with pytest.raises(ValueError, match="Expecting value"):
        resp.json()
    with pytest.raises(
        requests.HTTPError, match="503 Server Error: Service Unavailable"
    ):
        resp.raise_for_status()


def test_fake_response_content_reason_and_encoding() -> None:
    """This function checks that raw bytes, an unknown status, a custom reason and URL are kept."""
    resp = FakeResponse(299, content=b"\x00\x01", url="https://example.test/f")
    assert resp.content == b"\x00\x01"
    assert not resp.reason
    assert resp.url == "https://example.test/f"
    assert FakeResponse(404, reason="Nope").reason == "Nope"
    assert FakeResponse().content == b""
    latin = FakeResponse(text="é", encoding="latin-1")
    assert latin.content == b"\xe9"
    assert latin.text == "é"
    assert FakeResponse(text="é", encoding=None).content == "é".encode()


@pytest.mark.parametrize(
    ("content_type", "text"),
    [
        ("text/csv", "é"),  # ISO-8859-1, which HTTP gives a text without a charset
        ("text/csv; charset=utf-8", "Łódź"),
        ("text/html; charset=windows-1250", "Łódź"),
        ("application/json", "Łódź"),
    ],
)
def test_fake_response_text_comes_back_as_given(content_type: str, text: str) -> None:
    """This function checks that a text body is encoded with the encoding that ``.text`` then reads it with."""
    headers = {"content-type": content_type}
    assert FakeResponse(text=text, headers=headers, encoding=None).text == text


@pytest.mark.parametrize(
    ("content_type", "expected"),
    [
        ("text/csv", "ISO-8859-1"),
        ("text/csv; charset=windows-1250", "windows-1250"),
        ("application/json", "utf-8"),
        (None, None),
    ],
)
def test_fake_response_reads_the_encoding_of_the_headers(
    content_type: str | None, expected: str | None
) -> None:
    """This function checks that ``encoding=None`` reads the text as a live answer with the same headers is read."""
    body = "Região".encode()
    headers = {"Content-Type": content_type} if content_type else {}
    with contextlib.closing(ScriptedServer()) as server:
        server.reply(200, body, headers)
        live = requests.get(server.url, timeout=5)
    fake = FakeResponse(content=body, headers=headers, encoding=None)
    assert fake.encoding == expected
    if content_type:  # the test server names a type of its own
        assert (fake.encoding, fake.text) == (live.encoding, live.text)
    assert FakeResponse(content=body, headers=headers).text == "Região"


def test_fake_response_streams_and_closes() -> None:
    """This function checks that a fake is read in pieces and closed as a live answer is, more than once."""
    resp = FakeResponse(text="a\nbé", headers={"Content-Type": "text/csv"})
    for _ in range(2):  # a FakeSession may hand one response out again
        with resp:
            assert b"".join(resp.iter_content(2)) == "a\nbé".encode()
            assert list(resp.iter_lines()) == [b"a", "bé".encode()]
            assert list(resp.iter_lines(decode_unicode=True)) == ["a", "bé"]
            assert resp.text == "a\nbé"
    assert resp.raw.read(decode_content=True) == "a\nbé".encode()
    with FakeSession(FakeResponse(404)).get("https://x.test", stream=True) as unread:
        assert not unread.ok


def test_fake_response_rejects_two_bodies() -> None:
    """This function checks that only one of json, text and content may be given."""
    with pytest.raises(ValueError, match="at most one"):
        FakeResponse(json={}, text="x")


# --------------------------------------------------------------------------- #
# FakeSession
# --------------------------------------------------------------------------- #


def test_fake_session_answers_in_order_and_records() -> None:
    """This function checks that positional answers are used once each and calls are recorded as given."""
    first, second = FakeResponse(json=1), FakeResponse(json=2)
    session = FakeSession(first, second, requests.ConnectionError("down"))
    assert session.get("https://e.test/a", params={"q": "1"}) is first
    assert session.post("https://e.test/b", {"k": "v"}, timeout=5) is second
    with pytest.raises(requests.ConnectionError, match="down"):
        session.request(b"put", b"https://e.test/c", None, "body")
    assert session.calls == [
        ("GET", "https://e.test/a", {"params": {"q": "1"}}),
        ("POST", "https://e.test/b", {"timeout": 5, "data": {"k": "v"}}),
        ("PUT", "https://e.test/c", {"params": None, "data": "body"}),
    ]
    with pytest.raises(
        AssertionError, match=r"no answer left for HEAD https://e\.test/d"
    ):
        session.head("https://e.test/d")


def test_fake_session_routes() -> None:
    """This function checks that routes answer by URL substring: fixed answers repeat, lists run out."""
    meta = FakeResponse(json={"name": "x"})
    page1, page2, fallback = FakeResponse(json=1), FakeResponse(json=2), FakeResponse()
    session = FakeSession(
        fallback,
        routes={"/meta": meta, "/data": [page1, page2], "/never": FakeResponse()},
    )
    assert session.get("https://e.test/meta") is meta
    assert session.get("https://e.test/meta", {"p": 1}) is meta
    assert session.get("https://e.test/data") is page1
    assert session.get("https://e.test/data") is page2
    assert session.get("https://e.test/data") is fallback
    assert session.calls[1] == ("GET", "https://e.test/meta", {"params": {"p": 1}})


def test_fake_session_send_headers_mount_close() -> None:
    """This function checks that send() is answered too and headers, mount and close act as a real session."""
    session = FakeSession(FakeResponse(204), FakeResponse(200))
    prepared = requests.Request("DELETE", "https://e.test/x").prepare()
    assert session.send(prepared, timeout=3).status_code == 204
    assert session.calls == [("DELETE", "https://e.test/x", {"timeout": 3})]
    bare = requests.PreparedRequest()
    assert session.send(bare).status_code == 200
    assert session.calls[-1] == ("GET", "", {})
    assert "python-requests" in str(session.headers["user-agent"])
    adapter = HTTPAdapter()
    session.mount("https://e.test/", adapter)
    assert session.get_adapter("https://e.test/y") is adapter
    assert not session.closed
    with session:
        pass
    assert session.closed
    assert isinstance(session, requests.Session)


# --------------------------------------------------------------------------- #
# urllib3's retries on the fake clock, and the scripted HTTP server
# --------------------------------------------------------------------------- #


def test_sleeps_cover_urllib3_retries(wrapkit_sleeps: list[float]) -> None:
    """This function checks that urllib3's backoff and Retry-After waits land on the same fake clock."""

    def _answer(status: int, retry_after: str | None = None) -> HTTPResponse:
        headers = {"Retry-After": retry_after} if retry_after else {}
        return HTTPResponse(io.BytesIO(b""), headers, status, preload_content=False)

    retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(503,))
    retry = retry.increment("GET", "/", response=_answer(503))
    retry.sleep()  # urllib3 skips its first wait of 0
    retry = retry.increment("GET", "/", response=_answer(503))
    retry.sleep()
    retry.sleep(_answer(503, "7"))
    assert wrapkit_sleeps == [2.0, 7.0]
    now = _patched_time().time()
    when = email.utils.formatdate(now + 30, usegmt=True)
    retry.sleep(_answer(503, when))
    assert 29.0 < wrapkit_sleeps[-1] <= 30.0
    # The throttle's clock moved by every one of them.
    assert _patched_time().time() == now + wrapkit_sleeps[-1]


def test_adapter_retry_example(
    wrapkit_http_server: ScriptedServer, wrapkit_sleeps: list[float]
) -> None:
    """This function checks the module docstring's example: exact waits of an adapter-mode client."""
    server = wrapkit_http_server
    for status in (503, 503, 503, 200):
        server.reply(status)

    class Client(BaseClient):
        """This class is an adapter-mode client of the local server."""

        default_base_url = server.url
        adapter_retry_args: ClassVar[Mapping[str, Any] | None] = {
            "total": 3,
            "backoff_factor": 1.0,
            "status_forcelist": (503,),
        }

    with Client(retries="adapter") as client:
        assert client._send("GET", "data").status_code == 200
    assert wrapkit_sleeps == [2.0, 4.0]
    assert len(server.requests) == 4


def test_http_server_answers_from_its_script(
    wrapkit_http_server: ScriptedServer,
) -> None:
    """This function checks that any method gets the answers in order, the last one repeats, and requests are recorded."""
    server = wrapkit_http_server
    assert server.url.startswith("http://127.0.0.1:")
    with requests.Session() as session:
        first = session.get(f"{server.url}/before")
        assert (first.status_code, first.content) == (200, b"")
        server.reply(201, b"made", {"X-Id": "7"})
        server.reply(
            202, "accepted", {"Content-Type": "text/plain", "Content-Length": "8"}
        )
        made = session.post(f"{server.url}/items?a=1&b=2", json={"n": 1})
        assert (made.status_code, made.text, made.headers["X-Id"]) == (201, "made", "7")
        for method in ("PATCH", "PURGE", "DELETE"):
            resp = session.request(method, f"{server.url}/items/1")
            assert (resp.status_code, resp.text) == (202, "accepted")
        head = session.head(f"{server.url}/items/1")
        assert head.status_code == 202
        assert head.content == b""
        assert head.headers["Content-Length"] == "8"
    methods = [r.method for r in server.requests]
    assert methods == ["GET", "POST", "PATCH", "PURGE", "DELETE", "HEAD"]
    posted = server.requests[1]
    assert (posted.path, posted.query) == ("/items", "a=1&b=2")
    assert posted.body == b'{"n": 1}'
    assert posted.headers["content-type"] == "application/json"
    assert not server.requests[0].query
    assert server.requests[0].body == b""


def test_http_server_closes() -> None:
    """This function checks that close() stops the server and its handler knows only do_* methods."""
    server = ScriptedServer()
    server.reply(204)
    assert requests.get(f"{server.url}/", timeout=5).status_code == 204
    server.close()
    with pytest.raises(requests.ConnectionError):
        requests.get(f"{server.url}/", timeout=0.5)
    handler_class: Any = server._server.RequestHandlerClass
    handler: Any = object.__new__(handler_class)
    with pytest.raises(AttributeError, match="nothing"):
        _ = handler.nothing
