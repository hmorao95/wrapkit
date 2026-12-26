"""This module tests :mod:`wrapkit.cli`."""

from __future__ import annotations  # For postponed evaluation of annotations

import io  # For a stdout with another encoding
import logging  # For the test loggers, adapters and filters
import sys  # For patching sys.argv

# ``run`` reads the return annotation of a command, so its names must exist.
from collections.abc import Callable  # ruff: ignore[typing-only-standard-library-import]
from pathlib import Path  # For the expected output paths
from typing import TYPE_CHECKING, Any, cast  # For type hints and the adapter cast

import fire  # For what Fire does without wrapkit
import pytest  # For fixtures, parametrize and raises
import requests  # For the connection and HTTP errors the CLI masks
from fire import core, decorators, parser  # For the functions of Fire that are used

from wrapkit import cli, log  # For the module under test and its redact filter

if TYPE_CHECKING:
    from collections.abc import Iterator  # For the fixture's type hint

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
    """This class is a tiny Fire CLI for the tests."""

    def __init__(self, no_cache: bool = False) -> None:
        """
        This method keeps the global flag.

        Args:
            no_cache (bool): A boolean global flag.
        """
        self.no_cache = no_cache

    def show(self, codes: object = None) -> str:
        """
        This method echoes the parsed codes and the flag.

        Args:
            codes (object): Anything.

        Returns:
            str: ``repr`` of the values.
        """
        return repr((codes, self.no_cache))

    @staticmethod
    def fail() -> str:
        """
        This method raises an expected error.

        Raises:
            ValueError: Always.
        """
        msg = "bad input"
        raise ValueError(msg)

    @staticmethod
    def _hidden(codes: object) -> object:
        """
        This method stays out of the command list.

        Args:
            codes (object): Anything.

        Returns:
            object: ``codes``.
        """
        return codes


class _Remote:
    """This class is a Fire CLI whose commands fail the way a keyed HTTP request does."""

    @staticmethod
    def refused() -> str:
        """
        This method fails like a refused connection, quoting the request path and query.

        Raises:
            requests.ConnectionError: Always.
        """
        raise requests.ConnectionError(_REFUSED)

    @staticmethod
    def missing() -> None:
        """
        This method fails like ``raise_for_status`` on a 404, quoting the full URL.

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
        This method fails with an error the CLI does not expect, caused by a keyed one.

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
    This function yields a logger wired as the README shows, and unwires it afterwards.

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
    """This function checks that bare names go to outputs/ and paths with a folder are kept."""
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_out("a.csv") == str(Path("outputs") / "a.csv")
    assert (tmp_path / "outputs").is_dir()
    assert cli.resolve_out("b.csv", tmp_path / "x" / "y") == str(
        tmp_path / "x" / "y" / "b.csv"
    )
    assert cli.resolve_out("dir/c.csv") == "dir/c.csv"


def test_as_text() -> None:
    """This function checks that numbers become text and None stays None."""
    assert cli.as_text(2024) == "2024"
    assert cli.as_text(None) is None


def test_bind_bool_flags() -> None:
    """This function checks that bare flags are pinned, both spellings, up to a standalone --."""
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
    """This function checks that leading-zero words stay text and other literals parse as usual."""
    assert cli.literal_keeping_codes(raw) == expected


def test_set_parse_fns_and_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that registered parsers apply through Fire and that run pins bool flags."""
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
    """This function checks that an expected error prints one line, logs the traceback and exits 1."""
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
    """This function checks that the printed prefix and the log line can be given in another language."""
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
    """This function checks that a key quoted in a requests error is masked on stderr, as in the log."""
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
    """This function checks that an error outside ``expected`` prints its whole traceback, masked, and exits 1."""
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
    """This function checks that Ctrl+C is not an error to report: it propagates unchanged."""

    class _Interrupted:
        """This class is a CLI whose command is interrupted."""

        @staticmethod
        def go() -> None:
            """
            This method stops as Ctrl+C does.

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
    """This function checks that a LoggerAdapter's records are made on its logger, so its filters mask."""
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
    """This function checks that an HTTPError's URL is masked by each RedactFilter and other filters are skipped."""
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
    """This function checks that the message is printed as it is when the logger has no RedactFilter."""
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
    """This function checks that a parent logger's filter masks neither the child's record nor the line."""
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
    """This function checks that zero-led parts of a date or time are not quoted into the text."""
    assert cli.literal_keeping_codes(raw) == expected


def test_resolve_out_keeps_explicit_current_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that ``./data.csv`` names the current directory and is kept as typed."""
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_out("./data.csv") == "./data.csv"
    assert cli.resolve_out(".\\data.csv") == ".\\data.csv"
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--near-month", "False", "bids"], ["--near_month=False", "bids"]),
        (["bids", "--near_month", "True"], ["bids", "--near_month=True"]),
        (["bids", "--near-month=False"], ["bids", "--near-month=False"]),
        # Any other word is not the flag's value.
        (["--near-month", "bids", "False"], ["--near_month=True", "bids", "False"]),
        (["--near-month", "--", "False"], ["--near_month=True", "--", "False"]),
    ],
)
def test_bind_bool_flags_takes_a_value_after_a_space(
    argv: list[str], expected: list[str]
) -> None:
    """This function checks that ``--near-month False`` turns the flag off instead of on."""
    assert cli.bind_bool_flags(argv, ["near_month"]) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Area 01",
        "M.01+02.X",
        "01;02",
        "code = 01",
        "01000 02000",
        "[01 02]",
        "['01' 02]",
        "{code: 01, name: New York}",
        "16E0603 11E0402",
    ],
)
def test_literal_keeping_codes_leaves_plain_text_alone(text: str) -> None:
    """This function checks that text that is no list or mapping comes back as typed."""
    assert cli.literal_keeping_codes(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("01", "01"),
        ("'01'", "01"),
        ("01,02", ("01", "02")),
        ("{code: [02, 3]}", {"code": ["02", 3]}),
        # Codes of digits, an E and digits, which Python reads as a power of ten.
        ("16E0603", "16E0603"),
        ("16E1808", "16E1808"),
        ("[1106, 16E0603, 11E0402]", [1106, "16E0603", "11E0402"]),
        # A zero in front makes a code of one that could be a number.
        ("07E10", "07E10"),
        ("{generatorid: [01E5, 02]}", {"generatorid": ["01E5", "02"]}),
        # Numbers written with an exponent are still numbers.
        ("[1e5, 2E3, 1e05, 1e300, 1.5e-05]", [1e5, 2e3, 1e5, 1e300, 1.5e-05]),
    ],
)
def test_literal_keeping_codes_that_look_like_numbers(
    raw: str, expected: object
) -> None:
    """This function checks that codes stay text in every position, and numbers numbers."""
    assert cli.literal_keeping_codes(raw) == expected


class _Dates:
    """This class is a Fire CLI whose commands echo their arguments as text."""

    @staticmethod
    def since(start: object = None) -> str:
        """
        This method echoes ``start`` as :func:`wrapkit.cli.as_text` gives it.

        Args:
            start (object): Anything.

        Returns:
            str: The text and the value.
        """
        return f"{cli.as_text(start)} {start!r}"

    @staticmethod
    def many(*codes: object, sep: object = None) -> str:
        """
        This method echoes its arguments.

        Args:
            *codes (object): Anything.
            sep (object): Anything.

        Returns:
            str: ``repr`` of the values.
        """
        return repr((codes, sep))

    @classmethod
    def of_class(cls, codes: object = None) -> str:
        """
        This method echoes ``codes``.

        Args:
            codes (object): Anything.

        Returns:
            str: ``repr`` of the value.
        """
        return repr(codes)


def _run(tool: type, *argv: str, **options: Any) -> Any:
    """
    This function runs a test CLI through :func:`wrapkit.cli.run`.

    Args:
        tool (type): The CLI class.
        *argv (str): The command line.
        **options (Any): Further arguments of ``run``.

    Returns:
        Any: What the command returned.
    """
    options.setdefault("logger", logging.getLogger("wrapkit_cli_plain_test"))
    options.setdefault("expected", (ValueError,))
    return cli.run(tool, name="tool", argv=[*argv], **options)


@pytest.mark.parametrize(
    ("typed", "text", "value"),
    [
        ("2024.10", "2024.10", 2024.1),
        ("12.00", "12.00", 12.0),
        ("1e5", "1e5", 1e5),
        ("16E0603", "16E0603", float("inf")),
        ("007", "007", "007"),
        ("2024", "2024", 2024),
        ("2024-06", "2024-06", "2024-06"),
        ("None", "None", None),
    ],
)
def test_as_text_keeps_the_typed_number(typed: str, text: str, value: object) -> None:
    """This function checks that a number passed through ``as_text`` reads as it was typed, October included."""
    assert _run(_Dates, "since", "--start", typed) == f"{text} {value!r}"


def test_as_text_tells_equal_numbers_apart(capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that January and October, the same number to Python, keep their own text."""

    class _Range:
        """This class is a CLI with two dates."""

        @staticmethod
        def show(start: object, end: object) -> str:
            """
            This method echoes both dates as text.

            Args:
                start (object): The first date.
                end (object): The last date.

            Returns:
                str: Both texts.
            """
            return f"{cli.as_text(start)} {cli.as_text(end)}"

    assert _run(_Range, "show", "2024.1", "2024.10") == "2024.1 2024.10"
    # Nothing is left behind: help and later calls are Fire's own.
    assert cli.as_text(parser.DefaultParseValue("2024.10")) == "2024.1"
    with pytest.raises(SystemExit):
        _run(_Range, "show", "--help")
    assert "FIRE_METADATA" not in capsys.readouterr().err


def test_set_parse_fns_covers_varargs_and_class_methods() -> None:
    """This function checks that ``*codes`` and a class method get the registered parser, and other parameters do not."""
    cli.set_parse_fns(_Dates, {"codes": str})
    assert _run(_Dates, "many", "12.00", "1e5", "--sep=3") == "(('12.00', '1e5'), 3)"
    assert _run(_Dates, "of-class", "12.00") == "'12.00'"


class _Table:
    """This class is what a command may return for further commands to use."""

    @staticmethod
    def head(n: int = 1) -> str:
        """
        This method echoes its option.

        Args:
            n (int): A number.

        Returns:
            str: The number, as text.
        """
        return f"head {n}"


class _Group:
    """This class is a nested command group."""

    @staticmethod
    def update(path: str, town: str | None = None) -> None:
        """
        This method records a call.

        Args:
            path (str): A file name.
            town (str | None): A filter.
        """
        _CALLS.append(("group", path, town))


#: The commands of :class:`_Files` that ran, with their arguments.
_CALLS: list[tuple[object, ...]] = []


class _Files:
    """This class is a CLI whose commands record that they ran."""

    group = _Group()

    def __init__(self, lang: str = "en") -> None:
        """
        This method keeps a global option.

        Args:
            lang (str): The language.
        """
        self.lang = lang

    def update_csv(
        self, path: str, town: str | None = None, limit: int = 0
    ) -> str | None:
        """
        This method records a call that would write a file.

        Args:
            path (str): A file name.
            town (str | None): A filter.
            limit (int): A number.
        """
        _CALLS.append(("update", path, town, limit, self.lang))
        return None

    @staticmethod
    def plain(town=None):  # type: ignore[no-untyped-def]  # ruff: ignore[unannotated-parameter, missing-return-annotation-for-static-method] - as a user may write it
        """
        This method records a call; it has no annotations and returns nothing.

        Args:
            town (str | None): A filter.
        """
        _CALLS.append(("plain", town))

    @staticmethod
    def word() -> str:
        """
        This method records a call and returns text.

        Returns:
            str: A word.
        """
        _CALLS.append(("word",))
        return "word"

    @staticmethod
    def towns() -> dict[str, list[int]]:
        """
        This method records a call and returns numbers by town.

        Returns:
            dict[str, list[int]]: The numbers.
        """
        _CALLS.append(("towns",))
        return {"Oeiras": [1, 2]}

    @staticmethod
    def years() -> list[int]:
        """
        This method records a call and returns years.

        Returns:
            list[int]: The years.
        """
        _CALLS.append(("years",))
        return [2024, 2025]

    @property
    def lazy(self) -> _Group:
        """
        This method returns a command group, and records that its code ran.

        Returns:
            _Group: The group.
        """
        _CALLS.append(("lazy",))
        return _Group()

    @staticmethod
    def extra(*names: str, **filters: str) -> str:
        """
        This method records a call that accepts any option.

        Args:
            *names (str): Any words.
            **filters (str): Any options.

        Returns:
            str: Nothing of interest.
        """
        _CALLS.append(("extra", names, filters))
        return ""

    @staticmethod
    def table() -> _Table:
        """
        This method returns an object with a command of its own.

        Returns:
            _Table: The object.
        """
        _CALLS.append(("table",))
        return _Table()

    @staticmethod
    def maker() -> Callable[..., str]:
        """
        This method returns a function that takes the options left over.

        Returns:
            Callable[..., str]: The function.
        """
        _CALLS.append(("maker",))
        return _Table.head

    @staticmethod
    def unsaid():  # type: ignore[no-untyped-def]  # ruff: ignore[missing-return-annotation-for-static-method] - as a user may write it
        """
        This method returns such a function without saying so.

        Returns:
            Callable[..., str]: The function.
        """
        _CALLS.append(("unsaid",))
        return _Table.head


@pytest.fixture
def calls() -> list[tuple[object, ...]]:
    """
    This function empties the record of the commands that ran.

    Returns:
        list[tuple[object, ...]]: The record.
    """
    _CALLS.clear()
    return _CALLS


@pytest.mark.parametrize(
    ("argv", "option"),
    [
        (["update-csv", "a.csv", "--towns=Oeiras"], "--towns=Oeiras"),
        (["update-csv", "a.csv", "--towns", "Oeiras"], "--towns"),
        (["update_csv", "--towns", "--limit=1", "a.csv"], "--towns"),
        (["--towns=Oeiras", "update-csv", "a.csv"], "--towns=Oeiras"),
        (["--lang=pt", "update-csv", "a.csv", "-towns", "x"], "-towns"),
        (["update-csv", "a.csv", "-x"], "-x"),
        (["update-csv", "a.csv", "--no-town=1"], "--no-town=1"),
        (["update-csv", "a.csv", "-", "--town=x"], "--town=x"),
        (["update-csv", "a.csv", "--towns=x", "--", "--trace"], "--towns=x"),
        (["update-csv", "a.csv", "--towns=x", "--", "--help"], "--towns=x"),
        (["update-csv", "a.csv", "x", "5", "extra"], "extra"),
        (["word", "nosuch"], "nosuch"),
        (["towns", "--Oeiras"], "--Oeiras"),
        (["group", "update", "a.csv", "--towns=x"], "--towns=x"),
    ],
)
def test_run_refuses_a_misspelt_option_before_the_command_runs(
    argv: list[str],
    option: str,
    calls: list[tuple[object, ...]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This function checks that an option nothing takes ends with Fire's error and exit code 2, and that no command ran."""
    with pytest.raises(SystemExit) as info:
        _run(_Files, *argv)
    assert info.value.code == 2
    assert calls == []
    err = capsys.readouterr().err
    assert f"ERROR: Could not consume arg: {option}\n" in err
    assert "Usage: tool " in err
    assert err.rstrip().endswith("--help")


@pytest.mark.parametrize(
    ("argv", "call"),
    [
        (["update-csv", "a.csv", "--town=x"], ("update", "a.csv", "x", 0, "en")),
        (["update-csv", "a.csv", "--town", "x"], ("update", "a.csv", "x", 0, "en")),
        (["--town=x", "update_csv", "a.csv"], ("update", "a.csv", "x", 0, "en")),
        (["update-csv", "a.csv", "--lang=pt"], ("update", "a.csv", None, 0, "pt")),
        (["--lang=pt", "update-csv", "a.csv"], ("update", "a.csv", None, 0, "pt")),
        (["-l", "pt", "update-csv", "a.csv"], ("update", "a.csv", None, 0, "pt")),
        (["update-csv", "-p", "a.csv"], ("update", "a.csv", None, 0, "en")),
        (["update-csv", "a.csv", "--notown"], ("update", "a.csv", False, 0, "en")),
        (["update-csv", "a.csv", "--limit", "-5"], ("update", "a.csv", None, -5, "en")),
        (["update-csv", "a.csv", "x", "-5"], ("update", "a.csv", "x", -5, "en")),
        (["update-csv", "a.csv", "--town=-x"], ("update", "a.csv", "-x", 0, "en")),
        (["update-csv", "a.csv", "-"], ("update", "a.csv", None, 0, "en")),
        (["extra", "a", "--any=1", "--b"], ("extra", ("a",), {"any": 1, "b": True})),
        (["group", "update", "a.csv", "-t=x"], ("group", "a.csv", "x")),
        (["table", "head", "--n=3"], ("table",)),
        (["table", "--n=3", "head"], ("table",)),
        (["table", "-", "head", "--n=3"], ("table",)),
        (["maker", "--n=3"], ("maker",)),
        (["unsaid", "--n=3"], ("unsaid",)),
        # A member of the result, a key and a position in it.
        (["word", "upper"], ("word",)),
        (["word", "format-map", "x"], ("word",)),
        (["towns", "Oeiras"], ("towns",)),
        (["towns", "Oeiras", "1"], ("towns",)),
        (["years", "1"], ("years",)),
    ],
)
def test_run_still_accepts_what_fire_accepts(
    argv: list[str], call: tuple[object, ...], calls: list[tuple[object, ...]]
) -> None:
    """This function checks that the check lets every call through that Fire carries out, and the same call runs."""
    fire.Fire(_Files, command=list(argv))
    alone = list(calls)
    calls.clear()
    _run(_Files, *argv)
    assert calls == alone == [call]


def test_run_does_not_run_a_property_twice(calls: list[tuple[object, ...]]) -> None:
    """This function checks that the check reads no property, whose code would run once more than Fire runs it."""
    argv = ["lazy", "update", "a.csv"]
    fire.Fire(_Files, command=list(argv))
    alone = list(calls)
    calls.clear()
    _run(_Files, *argv)
    assert calls == alone
    assert calls[-1] == ("group", "a.csv", None)


def test_run_leaves_a_command_without_a_return_annotation_to_fire(
    calls: list[tuple[object, ...]], capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that Fire runs such a command, which may return something that takes the option, and then reports it."""
    with pytest.raises(SystemExit) as info:
        _run(_Files, "plain", "--towns=Oeiras")
    assert info.value.code == 2
    assert calls == [("plain", None)]
    assert "Could not consume arg: --towns=Oeiras" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (parser, "DefaultParseValue"),
        (parser, "SeparateFlagArgs"),
        (parser, "CreateParser"),
        (core, "_MakeParseFn"),
        (core, "_IsFlag"),
        (core, "_DisplayError"),
        (core, "FireExit"),
        (decorators, "GetMetadata"),
    ],
)
def test_run_with_a_fire_that_lacks_a_function(
    module: Any,
    name: str,
    calls: list[tuple[object, ...]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This function checks that a later Fire without one of the functions used here runs every command, and reports a misspelt option itself."""
    kept, run_fire = getattr(module, name), fire.Fire

    def later_fire(*args: Any, **options: Any) -> Any:
        """
        This function runs Fire, which has the function under another name.

        Args:
            *args (Any): The arguments of ``fire.Fire``.
            **options (Any): Its options.

        Returns:
            Any: What the command returned.
        """
        monkeypatch.setattr(module, name, kept, raising=False)
        return run_fire(*args, **options)

    monkeypatch.setattr(fire, "Fire", later_fire)
    monkeypatch.delattr(module, name)
    _run(_Files, "update-csv", "a.csv", "--limit=2")
    assert calls == [("update", "a.csv", None, 2, "en")]
    monkeypatch.delattr(module, name)
    with pytest.raises(SystemExit) as info:
        _run(_Files, "towns", "--limit=2")
    assert info.value.code == 2
    assert capsys.readouterr().err.count("ERROR: ") == 1


def test_run_leaves_help_to_fire(
    calls: list[tuple[object, ...]], capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that help is shown as Fire shows it, without running the command."""
    for argv in (["update-csv", "--help"], ["--help"], ["update-csv", "--", "--help"]):
        with pytest.raises(SystemExit) as info:
            _run(_Files, *argv)
        assert info.value.code == 0
        assert "SYNOPSIS" in capsys.readouterr().err
    assert calls == []


def test_run_works_when_the_options_cannot_be_checked(
    calls: list[tuple[object, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a failure of the check itself, as after a change in Fire, leaves the command to Fire."""
    monkeypatch.setattr(cli, "_left_over", lambda *_: 1 / 0)
    _run(_Files, "update-csv", "a.csv")
    assert calls == [("update", "a.csv", None, 0, "en")]


def test_run_masks_the_key_in_a_usage_error(
    keyed_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that a key given as a flag is masked where Fire repeats the command line."""

    class _Keyed:
        """This class is a CLI that takes its key as a flag."""

        def __init__(self, api_key: str = "") -> None:
            """
            This method keeps the key.

            Args:
                api_key (str): The key.
            """
            self.api_key = api_key

        def show(self) -> str:
            """
            This method returns the key, as data the user asked for.

            Returns:
                str: The key.
            """
            return self.api_key

    for argv in (["nosuch"], ["show", "more"], ["show", f"--apikey={_KEY}"]):
        with pytest.raises(SystemExit) as info:
            _run(_Keyed, f"--api_key={_KEY}", *argv, logger=keyed_logger)
        assert info.value.code == 2
        err = capsys.readouterr().err
        assert "Could not consume arg" in err
        assert _KEY not in err
    # What a command prints is its result, and stays as it is.
    _run(_Keyed, f"--api_key={_KEY}", "show", logger=keyed_logger)
    assert capsys.readouterr().out.strip() == _KEY


def _redirected(
    monkeypatch: pytest.MonkeyPatch, encoding: str, errors: str
) -> io.BytesIO:
    """
    This function makes stdout a file in another encoding, as Windows does with a pipe.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces ``sys.stdout``.
        encoding (str): The encoding.
        errors (str): What the stream does with a letter it cannot write.

    Returns:
        io.BytesIO: What was written.
    """
    raw = io.BytesIO()
    stream = io.TextIOWrapper(
        raw, encoding=encoding, errors=errors, newline="\n", write_through=True
    )
    monkeypatch.setattr(sys, "stdout", stream)
    return raw


@pytest.mark.parametrize(
    ("text", "encoding", "errors"),
    [
        ("São Tomé", "cp1252", "strict"),
        ("São Tomé", "cp1252", "surrogateescape"),
        # The user asked for question marks (PYTHONIOENCODING=cp1252:replace).
        ("Łódź", "cp1252", "replace"),
        ("Αθήνα", "utf-8", "strict"),
    ],
)
def test_run_leaves_the_encoding_of_the_output_alone(
    text: str,
    encoding: str,
    errors: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This function checks that what the output can hold is written with the same bytes as by Fire alone."""
    raw = _redirected(monkeypatch, encoding, errors)
    _run(_Dates, "since", "--start", text)
    assert raw.getvalue() == f"{text} {text!r}\n".encode(encoding, errors)
    assert not capsys.readouterr().err


@pytest.mark.parametrize("expected", [(ValueError,), (KeyError,)])
@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_run_stops_at_a_letter_the_output_lacks(
    errors: str,
    expected: tuple[type[Exception], ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This function checks that a letter outside the encoding of a file ends with exit code 1 and a way out, not with altered data."""

    class _Outer:
        """This class is a CLI whose command runs another CLI."""

        @staticmethod
        def show() -> None:
            """This method runs the inner command."""
            _run(_Dates, "since", "Łódź", expected=expected)

    # Windows sets "surrogateescape" for a file or a pipe.
    raw = _redirected(monkeypatch, "cp1252", errors)
    for tool, argv in ((_Dates, ["since", "Łódź"]), (_Outer, ["show"])):
        with pytest.raises(SystemExit) as info:
            _run(tool, *argv, expected=expected, error_prefix="Fehler")
        assert info.value.code == 1
        prefix = "Fehler" if tool is _Dates else "Error"
        assert capsys.readouterr().err == (
            f"{prefix}: The output's encoding (cp1252) does not have the letter 'Ł'. "
            "Set the environment variable PYTHONUTF8=1 to write the output as UTF-8.\n"
        )
    assert raw.getvalue() == b""


@pytest.mark.parametrize(
    ("text", "encoding"), [("Łódź", "latin-1"), ("\udc81", "utf-8")]
)
def test_run_keeps_the_error_of_another_encoding(
    text: str,
    encoding: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This function checks that text which cannot be sent or encoded elsewhere is not blamed on the output."""

    class _Sender:
        """This class is a CLI that encodes text itself."""

        @staticmethod
        def send() -> str:
            """
            This method encodes the text, as an HTTP header is encoded.

            Returns:
                str: Never returned.
            """
            return str(text.encode(encoding))

    for output in ("cp1252", "utf-8"):
        _redirected(monkeypatch, output, "strict")
        with pytest.raises(SystemExit) as info:
            _run(_Sender, "send")
        assert info.value.code == 1
        err = capsys.readouterr().err
        assert err.startswith(f"Error: '{encoding}' codec can't encode character")
        assert "PYTHONUTF8" not in err


def test_run_without_a_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that a command runs in a program that has no output streams."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert _run(_Dates, "since", "2024.10") == "2024.10 2024.1"
    with pytest.raises(SystemExit) as info:
        _run(_Dates, "since", "--strat=2024")
    assert info.value.code == 2
