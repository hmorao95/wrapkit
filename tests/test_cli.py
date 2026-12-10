"""Tests for :mod:`wrapkit.cli`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import requests
from fire import decorators

from wrapkit import cli, log

if TYPE_CHECKING:
    from collections.abc import Iterator

#: A fake API key; the tests check it never reaches stderr in clear.
_KEY = "DUMMYKEY12345"
#: A second fake secret, masked by a second filter.
_OTHER = "OTHERVALUE987"
#: What requests says when the connection is refused (no request is sent).
_REFUSED = (
    "HTTPConnectionPool(host='127.0.0.1', port=9): Max retries exceeded with "
    f"url: /v2?api_key={_KEY} (Caused by NewConnectionError('refused'))"
)


class _Tool:
    """A tiny Fire CLI for the tests."""

    def __init__(self, no_cache: bool = False) -> None:
        """
        Keep the global flag.

        Args:
            no_cache (bool): A boolean global flag.
        """
        self.no_cache = no_cache

    def show(self, codes: object = None) -> str:
        """
        Echo the parsed codes and the flag.

        Args:
            codes (object): Anything.

        Returns:
            str: ``repr`` of the values.
        """
        return repr((codes, self.no_cache))

    @staticmethod
    def fail() -> str:
        """
        Raise an expected error.

        Raises:
            ValueError: Always.
        """
        msg = "bad input"
        raise ValueError(msg)

    @staticmethod
    def _hidden(codes: object) -> object:
        """
        Stay out of the command list.

        Args:
            codes (object): Anything.

        Returns:
            object: ``codes``.
        """
        return codes


class _Remote:
    """A Fire CLI whose commands fail the way a keyed HTTP request does."""

    @staticmethod
    def refused() -> str:
        """
        Fail like a refused connection, quoting the request path and query.

        Raises:
            requests.ConnectionError: Always.
        """
        raise requests.ConnectionError(_REFUSED)

    @staticmethod
    def missing() -> None:
        """
        Fail like ``raise_for_status`` on a 404, quoting the full URL.

        The response is built by hand and the URL only prepared, so nothing is
        sent.

        Raises:
            requests.HTTPError: Always, from ``raise_for_status``.
        """
        resp = requests.Response()
        resp.status_code = 404
        resp.reason = "Not Found"
        params = {"api_key": _KEY, "sig": _OTHER}
        prepared = requests.Request(
            "GET", "https://api.example.invalid/v2", params=params
        ).prepare()
        resp.url = prepared.url or ""
        resp.raise_for_status()

    @staticmethod
    def crash() -> None:
        """
        Fail with an error the CLI does not expect, caused by a keyed one.

        Raises:
            RuntimeError: Always, from a ``requests.ConnectionError``.
        """
        try:
            raise requests.ConnectionError(_REFUSED)  # ruff: ignore[raise-within-try]
        except requests.ConnectionError as exc:
            msg = "could not read the answer"
            raise RuntimeError(msg) from exc


@pytest.fixture
def keyed_logger() -> Iterator[logging.Logger]:
    """
    Yield a logger wired as the README shows, and unwire it afterwards.

    ``RedactFilter(["api_key"]).install(name)`` attaches the filter to the
    HTTP loggers and to the logger, and the key is registered. The filter is
    removed from the HTTP loggers, and every filter from the logger, after the
    test.

    Yields:
        logging.Logger: The logger ``wrapkit_cli_keyed_test``.
    """
    name = "wrapkit_cli_keyed_test"
    flt = log.RedactFilter(["api_key"]).install(name)
    flt.register(_KEY)
    lg = log.package_logger(name)
    yield lg
    for http_name in log.HTTP_LOGGERS:
        logging.getLogger(http_name).removeFilter(flt)
    for added in list(lg.filters):
        lg.removeFilter(added)


def test_resolve_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bare names go to outputs/; paths with a folder are kept."""
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_out("a.csv") == str(Path("outputs") / "a.csv")
    assert (tmp_path / "outputs").is_dir()
    assert cli.resolve_out("b.csv", tmp_path / "x" / "y") == str(
        tmp_path / "x" / "y" / "b.csv"
    )
    assert cli.resolve_out("dir/c.csv") == "dir/c.csv"


def test_as_text() -> None:
    """Numbers become text; None stays None."""
    assert cli.as_text(2024) == "2024"
    assert cli.as_text(None) is None


def test_bind_bool_flags() -> None:
    """Bare flags are pinned, both spellings, up to a standalone --."""
    argv = ["--no-cache", "show", "--no_cache", "--", "--no-cache", "--help"]
    assert cli.bind_bool_flags(argv, ["no_cache"]) == [
        "--no_cache=True",
        "show",
        "--no_cache=True",
        "--",
        "--no-cache",
        "--help",
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("{gen: 01}", {"gen": "01"}),
        ("{gen: 00}", {"gen": "00"}),
        ("{gen: '01', n: [1, 2]}", {"gen": "01", "n": [1, 2]}),
        ("010.5x", "010.5x"),
        ("7", 7),
    ],
)
def test_literal_keeping_codes(raw: str, expected: object) -> None:
    """Leading-zero words stay text; other literals parse as usual."""
    assert cli.literal_keeping_codes(raw) == expected


def test_set_parse_fns_and_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Registered parsers apply through Fire; run pins bool flags."""
    cli.set_parse_fns(_Tool, {"codes": cli.literal_keeping_codes})
    cli.set_parse_fns(_Tool, {"codes": cli.literal_keeping_codes})  # harmless twice
    assert decorators.GetParseFns(_Tool.show)["named"] == {
        "codes": cli.literal_keeping_codes
    }
    assert decorators.GetParseFns(_Tool._hidden)["named"] == {}
    lg = logging.getLogger("wrapkit_cli_test")
    cli.run(
        _Tool,
        name="tool",
        logger=lg,
        expected=(ValueError,),
        argv=["--no-cache", "show", "--codes", "{g: 01}"],
        bool_flags=["no_cache"],
    )
    assert capsys.readouterr().out.strip() == "({'g': '01'}, True)"
    monkeypatch.setattr(sys, "argv", ["tool", "show"])
    result = cli.run(_Tool, name="tool", logger=lg, expected=(ValueError,))
    assert capsys.readouterr().out.strip() == "(None, False)"
    assert result == "(None, False)"


def test_run_expected_error(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """An expected error prints one line, logs the traceback and exits 1."""
    lg = logging.getLogger("wrapkit_cli_test")
    with (
        caplog.at_level(logging.DEBUG, logger="wrapkit_cli_test"),
        pytest.raises(SystemExit) as info,
    ):
        cli.run(_Tool, name="tool", logger=lg, expected=(ValueError,), argv=["fail"])
    assert info.value.code == 1
    assert capsys.readouterr().err.strip() == "Error: bad input"
    assert "Command failed" in caplog.text
    assert "Traceback" in caplog.text


def test_run_expected_error_in_the_callers_words(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """The printed prefix and the log line can be given in another language."""
    lg = logging.getLogger("wrapkit_cli_test")
    with (
        caplog.at_level(logging.DEBUG, logger="wrapkit_cli_test"),
        pytest.raises(SystemExit),
    ):
        cli.run(
            _Tool,
            name="tool",
            logger=lg,
            expected=(ValueError,),
            argv=["fail"],
            error_prefix="Fehler",
            failure_message="Befehl fehlgeschlagen",
        )
    assert capsys.readouterr().err.strip() == "Fehler: bad input"
    assert "Befehl fehlgeschlagen" in caplog.text
    assert "Command failed" not in caplog.text


def test_run_masks_a_key_in_a_requests_error(
    keyed_logger: logging.Logger,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A key quoted in a requests error is masked on stderr, as in the log."""
    with (
        caplog.at_level(logging.DEBUG, logger=keyed_logger.name),
        pytest.raises(SystemExit) as info,
    ):
        cli.run(
            _Remote,
            name="tool",
            logger=keyed_logger,
            expected=(requests.RequestException,),
            argv=["refused"],
        )
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert _KEY not in err
    assert "api_key=***" in err
    assert err.strip() == "Error: " + _REFUSED.replace(_KEY, "***")
    assert _KEY not in caplog.text
    assert "api_key=***" in caplog.text


def test_run_masks_the_traceback_of_an_unexpected_error(
    keyed_logger: logging.Logger,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An error outside ``expected`` prints its whole traceback, masked; exit 1."""
    with (
        caplog.at_level(logging.DEBUG, logger=keyed_logger.name),
        pytest.raises(SystemExit) as info,
    ):
        cli.run(
            _Remote,
            name="tool",
            logger=keyed_logger,
            expected=(ValueError,),
            argv=["crash"],
        )
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert _KEY not in err
    assert "Traceback (most recent call last)" in err
    assert "url: /v2?api_key=*** (Caused by" in err
    assert err.rstrip().endswith("RuntimeError: could not read the answer")
    assert _KEY not in caplog.text
    assert "Command failed" in caplog.text


def test_run_lets_keyboard_interrupt_through(keyed_logger: logging.Logger) -> None:
    """Ctrl+C is not an error to report: it propagates unchanged."""

    class _Interrupted:
        """A CLI whose command is interrupted."""

        @staticmethod
        def go() -> None:
            """
            Stop as Ctrl+C does.

            Raises:
                KeyboardInterrupt: Always.
            """
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli.run(
            _Interrupted, name="tool", logger=keyed_logger, expected=(), argv=["go"]
        )


def test_run_masks_with_the_filters_of_an_adapters_logger(
    keyed_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    """A LoggerAdapter's records are made on its logger, so its filters mask."""
    # run() is annotated for a Logger; an untyped wrapper may still pass this.
    adapter = cast("logging.Logger", logging.LoggerAdapter(keyed_logger, {}))
    with pytest.raises(SystemExit):
        cli.run(
            _Remote,
            name="tool",
            logger=adapter,
            expected=(requests.RequestException,),
            argv=["refused"],
        )
    err = capsys.readouterr().err
    assert _KEY not in err
    assert "api_key=***" in err


def test_run_masks_a_url_with_every_redact_filter_on_the_logger(
    keyed_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    """An HTTPError's URL is masked by each RedactFilter; other filters are skipped."""
    keyed_logger.addFilter(logging.Filter())
    keyed_logger.addFilter(log.RedactFilter(["sig"]))
    with pytest.raises(SystemExit):
        cli.run(
            _Remote,
            name="tool",
            logger=keyed_logger,
            expected=(requests.HTTPError,),
            argv=["missing"],
        )
    err = capsys.readouterr().err
    assert _KEY not in err
    assert _OTHER not in err
    assert err.strip() == (
        "Error: 404 Client Error: Not Found for url: "
        "https://api.example.invalid/v2?api_key=***&sig=***"
    )


def test_run_without_a_filter_prints_the_message_unchanged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With no RedactFilter on the logger, the message is printed as it is."""
    lg = logging.getLogger("wrapkit_cli_plain_test")
    assert not lg.filters
    with pytest.raises(SystemExit):
        cli.run(
            _Remote,
            name="tool",
            logger=lg,
            expected=(requests.RequestException,),
            argv=["refused"],
        )
    assert capsys.readouterr().err.strip() == f"Error: {_REFUSED}"


def test_run_does_not_use_a_parent_loggers_filter(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A parent logger's filter masks neither the child's record nor the line."""
    parent = logging.getLogger("wrapkit_cli_parent_test")
    child = logging.getLogger("wrapkit_cli_parent_test.child")
    monkeypatch.setattr(parent, "filters", [log.RedactFilter(["api_key"])])
    with (
        caplog.at_level(logging.DEBUG, logger=child.name),
        pytest.raises(SystemExit),
    ):
        cli.run(
            _Remote,
            name="tool",
            logger=child,
            expected=(requests.RequestException,),
            argv=["refused"],
        )
    assert capsys.readouterr().err.strip() == f"Error: {_REFUSED}"
    assert f"api_key={_KEY}" in caplog.text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024-01-15", "2024-01-15"),
        ("06/2024", "06/2024"),
        ("2024-06", "2024-06"),
        ("08:30", "08:30"),
        ("0612/2024", "0612/2024"),
        ("{gen: 01, n: 007}", {"gen": "01", "n": "007"}),
        ("[01, 02]", ["01", "02"]),
    ],
)
def test_literal_keeping_codes_leaves_dates_alone(raw: str, expected: object) -> None:
    """Zero-led parts of a date or time are not quoted into the text."""
    assert cli.literal_keeping_codes(raw) == expected


def test_resolve_out_keeps_explicit_current_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``./data.csv`` names the current directory and is kept as typed."""
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_out("./data.csv") == "./data.csv"
    assert cli.resolve_out(".\\data.csv") == ".\\data.csv"
    assert not (tmp_path / "outputs").exists()
