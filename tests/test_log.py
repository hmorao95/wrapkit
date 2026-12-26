"""This module tests :mod:`wrapkit.log`."""

from __future__ import annotations  # For postponed evaluation of annotations

import logging  # For loggers, levels and log records
import logging.handlers  # For the BufferingHandler on a parent logger
from typing import TYPE_CHECKING  # For importing names for type hints only

import pytest  # For fixtures, parametrize and raises

from wrapkit import log  # For the module under test

if TYPE_CHECKING:
    from collections.abc import Iterator  # For the fixtures' type hints
    from pathlib import Path  # For the tmp_path type hints

# Every logger in urllib3 2.x, httpcore 1.x and hpack 4.x that writes a request
# URL or HTTP headers. A filter on a parent logger does not run on its children's records,
# so install() must cover each of these names exactly.
URL_OR_HEADER_LOGGERS = (
    "urllib3.connectionpool",
    "urllib3.util.retry",
    "httpx",
    "urllib3.connection",
    "urllib3.poolmanager",
    "httpcore.http11",
    "httpcore.http2",
    "hpack.hpack",
    "hpack.table",
)

SECRET = "supersecretkey123"  # ruff: ignore[hardcoded-password-string] - a dummy key
URL = f"https://h:443/v2/x?api_key={SECRET}&y=1"
LOCATION = f"https://h/v2/x/?api_key={SECRET}"


@pytest.fixture
def logger() -> Iterator[logging.Logger]:
    """
    This function yields a fresh logger and removes its handlers and filters afterwards.

    Yields:
        logging.Logger: The logger ``wrapkit_test``.
    """
    lg = log.package_logger("wrapkit_test")
    yield lg
    for handler in list(lg.handlers):
        lg.removeHandler(handler)
        handler.close()
    for flt in list(lg.filters):
        lg.removeFilter(flt)
    lg.setLevel(logging.NOTSET)


def test_package_logger_adds_one_null_handler(logger: logging.Logger) -> None:
    """This function checks that calling package_logger twice keeps a single NullHandler."""
    again = log.package_logger("wrapkit_test")
    assert again is logger
    nulls = [h for h in logger.handlers if isinstance(h, logging.NullHandler)]
    assert len(nulls) == 1


def test_redact_masks_param_and_registered_secret() -> None:
    """This function checks that the parameter value and registered secrets become ***."""
    flt = log.RedactFilter(["api_key"])
    flt.register("SECRETSECRET")
    text = "GET /x?api_key=abc&y=1 used SECRETSECRET"
    assert flt.redact(text) == "GET /x?api_key=***&y=1 used ***"


def test_redact_word_boundary() -> None:
    """This function checks that ``key`` does not match inside ``api_key``."""
    flt = log.RedactFilter(["key"])
    assert flt.redact("?api_key=abc&key=def") == "?api_key=abc&key=***"


def test_redact_without_params_only_masks_secrets() -> None:
    """This function checks that only registered secrets are masked when there are no parameter names."""
    flt = log.RedactFilter()
    flt.register("longsecret1")
    assert flt.redact("a=1 longsecret1") == "a=1 ***"


def test_redact_masks_overlapping_secrets_whole() -> None:
    """This function checks that a secret containing a shorter one is masked whole, not in pieces."""
    flt = log.RedactFilter()
    for secret in ("username1", "username1-password", "1-password"):
        flt.register(secret)
    assert flt.redact("login username1-password") == "login ***"


@pytest.mark.parametrize("mark", ["&", "'", '"', " "])
def test_redact_masks_the_whole_of_a_secret_that_ends_a_parameter(mark: str) -> None:
    """
    This function checks that a secret holding a character that ends a value is masked whole.

    Args:
        mark (str): The character.
    """
    secret = f"FAKE{mark}KEY0123456789"
    flt = log.RedactFilter(["api_key"])
    flt.register(secret)
    assert flt.redact(f"bad api_key={secret} here") == "bad api_key=*** here"


@pytest.mark.parametrize(
    ("name", "text", "masked"),
    [
        ("$$app_token", "/r.json?$$app_token=TOK&x=1", "/r.json?$$app_token=***&x=1"),
        ("$$app_token", "/r.json?%24%24app_token=TOK", "/r.json?%24%24app_token=***"),
        ("$token", "/r?a$token=TOK", "/r?a$token=***"),
        ("auth[key]", "/r?auth%5Bkey%5D=TOK", "/r?auth%5Bkey%5D=***"),
    ],
)
def test_redact_matches_names_with_symbols(name: str, text: str, masked: str) -> None:
    """
    This function checks that a parameter name with symbols matches, percent-encoded too.

    Args:
        name (str): The parameter name.
        text (str): A URL with the parameter.
        masked (str): The URL as it must be logged.
    """
    assert log.RedactFilter([name]).redact(text) == masked


def test_register_ignores_short_and_none() -> None:
    """This function checks that short or missing secrets are not registered."""
    flt = log.RedactFilter()
    flt.register(None)
    flt.register("short")
    assert flt.secrets == set()


def test_filter_freezes_cleaned_message(
    logger: logging.Logger, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a record with a secret is rewritten and others pass untouched."""
    flt = log.RedactFilter(["token"])
    logger.addFilter(flt)
    logger.propagate = True
    with caplog.at_level(logging.DEBUG, logger="wrapkit_test"):
        logger.warning("url %s", "https://h/?token=zzz")
        logger.warning("plain %s", "text")
    assert caplog.records[0].getMessage() == "url https://h/?token=***"
    assert caplog.records[0].args == ()
    assert caplog.records[1].args == ("text",)


@pytest.fixture
def installed() -> Iterator[log.RedactFilter]:
    """
    This function yields a filter installed as a wrapper does, then detaches it everywhere.

    Yields:
        log.RedactFilter: A filter for ``api_key`` with :data:`SECRET`
        registered, on the HTTP loggers and ``wrapkit_test``.
    """
    flt = log.RedactFilter(["api_key"]).install("wrapkit_test")
    flt.register(SECRET)
    yield flt
    for name in (*log.HTTP_LOGGERS, "wrapkit_test"):
        logging.getLogger(name).removeFilter(flt)


def test_install_attaches_once() -> None:
    """This function checks that install() covers the HTTP loggers and extra names, without duplicates."""
    assert set(URL_OR_HEADER_LOGGERS) <= set(log.HTTP_LOGGERS)
    flt = log.RedactFilter(["api_key"])
    try:
        assert flt.install("wrapkit_test") is flt
        flt.install("wrapkit_test")
        for name in (*log.HTTP_LOGGERS, "wrapkit_test"):
            assert logging.getLogger(name).filters.count(flt) == 1
    finally:
        for name in (*log.HTTP_LOGGERS, "wrapkit_test"):
            logging.getLogger(name).removeFilter(flt)


@pytest.mark.parametrize(
    ("name", "level", "msg", "args"),
    [
        # urllib3/connection.py: a response header block that fails to parse.
        pytest.param(
            "urllib3.connection",
            logging.WARNING,
            "Failed to parse headers (url=%s): %s",
            (URL, "[MissingHeaderBodySeparatorDefect()], unparsed data: ''"),
            id="urllib3.connection",
        ),
        # urllib3/poolmanager.py: a redirect followed by a PoolManager.
        pytest.param(
            "urllib3.poolmanager",
            logging.INFO,
            "Redirecting %s -> %s",
            (URL, LOCATION),
            id="urllib3.poolmanager",
        ),
        # httpcore/_trace.py formats the message itself; these are the
        # response-header traces of http11.py and http2.py.
        pytest.param(
            "httpcore.http11",
            logging.DEBUG,
            "receive_response_headers.complete return_value="
            + repr(
                (
                    b"HTTP/1.1",
                    301,
                    b"Moved Permanently",
                    [(b"Location", LOCATION.encode()), (b"X-Echo", SECRET.encode())],
                )
            ),
            (),
            id="httpcore.http11",
        ),
        pytest.param(
            "httpcore.http2",
            logging.DEBUG,
            "receive_response_headers.complete return_value="
            + repr((301, [(b"location", LOCATION.encode())])),
            (),
            id="httpcore.http2",
        ),
    ],
)
def test_install_masks_child_http_loggers(
    installed: log.RedactFilter,
    caplog: pytest.LogCaptureFixture,
    name: str,
    level: int,
    msg: str,
    args: tuple[object, ...],
) -> None:
    """This function checks that a key logged on a URL- or header-writing logger reaches handlers masked."""
    assert installed in logging.getLogger(name).filters
    # A handler on the parent ("urllib3" or "httpcore"), besides caplog's on root.
    parent = logging.getLogger(name.split(".", maxsplit=1)[0])
    buffer = logging.handlers.BufferingHandler(capacity=100)
    parent.addHandler(buffer)
    try:
        with caplog.at_level(logging.DEBUG, logger=name):
            logging.getLogger(name).log(level, msg, *args)
        at_parent = [r.getMessage() for r in buffer.buffer]
    finally:
        parent.removeHandler(buffer)
        buffer.close()
    at_root = [r.getMessage() for r in caplog.records if r.name == name]
    assert len(at_root) == len(at_parent) == 1
    for message in (*at_root, *at_parent):
        assert SECRET not in message
        assert "api_key=***" in message
    assert SECRET not in caplog.text


@pytest.mark.parametrize(
    ("name", "msg", "args", "masked"),
    [
        # hpack/hpack.py: each header of a request, then the block they make.
        (
            "hpack.hpack",
            "Adding %s=%s to the header table, sensitive:%s, huffman:%s",
            (b"x-api-key", SECRET.encode(), False, True),
            "Adding b'x-api-key'=b'***' to the header table, sensitive:False, huffman:True",
        ),
        (
            "hpack.hpack",
            "Encoded header block to %s",
            (b"\x82@\x86\xf2\xb1",),
            "Encoded header block to <5 bytes of compressed headers>",
        ),
        ("hpack.hpack", "Decoded %d, consumed %d bytes", (3, 1), None),
        # hpack/table.py: a header dropped from the table.
        (
            "hpack.table",
            "Evicting %s: %s from the header table",
            (b"x-api-key", SECRET.encode()),
            "Evicting b'x-api-key': b'***' from the header table",
        ),
    ],
)
@pytest.mark.usefixtures("installed")
def test_install_masks_http2_header_loggers(
    caplog: pytest.LogCaptureFixture,
    name: str,
    msg: str,
    args: tuple[object, ...],
    masked: str | None,
) -> None:
    """
    This function checks that the key header is masked in the lines hpack writes over HTTP/2.

    Args:
        caplog (pytest.LogCaptureFixture): Captures the records.
        name (str): The logger.
        msg (str): The format of the line.
        args (tuple[object, ...]): Its arguments.
        masked (str | None): The line expected, or ``None`` for it unchanged.
    """
    with caplog.at_level(logging.DEBUG, logger=name):
        logging.getLogger(name).debug(msg, *args)
    assert caplog.messages == [msg % args if masked is None else masked]


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
@pytest.mark.parametrize(
    ("params", "secret", "hidden"),
    [
        (["api_key"], None, True),
        ([], SECRET, True),
        ([], None, False),
    ],
)
def test_a_header_block_is_hidden_by_a_filter_with_something_to_mask(
    kind: type[bytes | bytearray | memoryview],
    params: list[str],
    secret: str | None,
    hidden: bool,
) -> None:
    """
    This function checks when the compressed headers of an HTTP/2 request are left out of the log.

    Args:
        kind (type[bytes | bytearray | memoryview]): The type of the block.
        params (list[str]): The filter's parameter names.
        secret (str | None): Its registered secret.
        hidden (bool): Whether the block is replaced by its size.
    """
    flt = log.RedactFilter(params)
    flt.register(secret)
    block = kind(b"\x82@\x86\xf2\xb1")
    record = logging.LogRecord(
        "hpack.hpack", logging.DEBUG, __file__, 1, "Decoding %s", (block,), None
    )
    assert flt.filter(record)
    shown = "<5 bytes of compressed headers>" if hidden else str(block)
    assert record.getMessage() == f"Decoding {shown}"


def test_loggable_hides_names() -> None:
    """This function checks that hidden parameters are left out of the log text."""
    params = [("api_key", "s"), ("a", "1"), ("b", "2")]
    assert log.loggable(params, ["api_key"]) == "a=1&b=2"


def test_configure_logging_rejects_unknown_level(logger: logging.Logger) -> None:
    """This function checks that an unknown level fails before any handler is touched."""
    with pytest.raises(ValueError, match="log_level must be one of"):
        log.configure_logging(logger, "loud")


def test_configure_logging_rejects_numeric_level(logger: logging.Logger) -> None:
    """This function checks that the int Fire makes of ``--log-level 10`` fails cleanly, with no crash."""
    with pytest.raises(ValueError, match="got 10"):
        log.configure_logging(logger, 10)


def test_configure_logging_replaces_its_handlers(logger: logging.Logger) -> None:
    """This function checks that a second call replaces the CLI handlers instead of stacking them."""
    log.configure_logging(logger, "INFO")
    log.configure_logging(logger, "debug")
    ours = [h for h in logger.handlers if getattr(h, log.CLI_HANDLER_FLAG, False)]
    assert len(ours) == 1
    assert logger.level == logging.DEBUG


def test_configure_logging_custom_flag(logger: logging.Logger) -> None:
    """This function checks that the marker attribute can be chosen by the caller."""
    log.configure_logging(logger, "WARNING", flag="_mine")
    assert any(getattr(h, "_mine", False) for h in logger.handlers)
    assert logger.level == logging.WARNING


def test_file_log_is_plain_debug(logger: logging.Logger, tmp_path: Path) -> None:
    """This function checks that the file gets DEBUG records and tracebacks with no ANSI codes."""
    path = tmp_path / "run.log"
    log.configure_logging(logger, "ERROR", str(path))
    logger.debug("detail")
    try:
        msg = "boom"
        raise RuntimeError(msg)  # ruff: ignore[raise-within-try]
    except RuntimeError:
        logger.exception("failed")
    for handler in logger.handlers:
        handler.flush()
    text = path.read_text("utf-8")
    assert "detail" in text
    assert "RuntimeError: boom" in text
    assert "\x1b[" not in text
    assert logger.level == logging.DEBUG


def test_plain_formatter_restores_cache() -> None:
    """This function checks that a colored cache is re-rendered plain, then put back after formatting."""
    try:
        msg = "boom"
        raise RuntimeError(msg)  # ruff: ignore[raise-within-try]
    except RuntimeError:
        import sys  # For the exception info of the caught error

        record = logging.LogRecord(
            "n", logging.ERROR, __file__, 1, "m", (), sys.exc_info()
        )
    record.exc_text = "\x1b[31mcolored\x1b[0m"
    out = log.PlainFormatter("%(message)s").format(record)
    assert "RuntimeError: boom" in out
    assert "\x1b[" not in out
    assert record.exc_text == "\x1b[31mcolored\x1b[0m"


def test_plain_formatter_uses_redacted_text() -> None:
    """This function checks that a record cleaned by RedactFilter has only text and is written as is."""
    record = logging.LogRecord("n", logging.ERROR, __file__, 1, "m", (), None)
    record.exc_text = "Traceback: api_key=***"
    out = log.PlainFormatter("%(message)s").format(record)
    assert out == "m\nTraceback: api_key=***"


def test_filter_redacts_tracebacks_in_the_log_file(
    logger: logging.Logger, tmp_path: Path
) -> None:
    """This function checks that a key quoted in an exception message is masked in the logged traceback."""
    path = tmp_path / "run.log"
    log.configure_logging(logger, "ERROR", str(path))
    flt = log.RedactFilter(["api_key"]).install(logger.name)
    flt.register("supersecretkey123")
    try:
        msg = "Max retries exceeded with url: /v2?api_key=supersecretkey123"
        raise ConnectionError(msg)  # ruff: ignore[raise-within-try]
    except ConnectionError:
        logger.debug("Command failed", exc_info=True)
        logger.debug("no secret here", exc_info=(None, None, None))
    logger.warning("where supersecretkey123", stack_info=True)
    for handler in logger.handlers:
        handler.flush()
    text = path.read_text("utf-8")
    assert "supersecretkey123" not in text
    assert "ConnectionError: Max retries exceeded with url: /v2?api_key=***" in text
    assert "Traceback (most recent call last)" in text
    for name in log.HTTP_LOGGERS:
        logging.getLogger(name).removeFilter(flt)


def test_cli_handlers_mask_records_of_child_loggers(
    logger: logging.Logger, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that a child logger's records reach the console and file masked."""
    path = tmp_path / "run.log"
    log.configure_logging(logger, "WARNING", str(path))
    # Installed after the handlers: they look the filters up on each record.
    flt = log.RedactFilter(["api_key"]).install(logger.name)
    flt.register(SECRET)
    child = logging.getLogger(f"{logger.name}.client")
    child.debug("GET %s", URL)
    child.warning("slow answer from %s", URL)
    try:
        msg = f"Max retries exceeded with url: {URL}"
        raise ConnectionError(msg)  # ruff: ignore[raise-within-try]
    except ConnectionError:
        child.debug("Command failed", exc_info=True)
    for handler in logger.handlers:
        handler.flush()
    text = path.read_text("utf-8")
    err = capsys.readouterr().err
    for name in log.HTTP_LOGGERS:
        logging.getLogger(name).removeFilter(flt)
    assert SECRET not in text
    assert SECRET not in err
    assert "GET https://h:443/v2/x?api_key=***&y=1" in text
    assert "ConnectionError: Max retries exceeded with url:" in text
    assert "slow answer from https://h:443/v2/x?api_key=***&y=1" in err


def test_filter_keeps_clean_tracebacks_structured() -> None:
    """This function checks that a traceback without a secret keeps its exc_info for other handlers."""
    flt = log.RedactFilter(["api_key"])
    try:
        msg = "boom"
        raise RuntimeError(msg)  # ruff: ignore[raise-within-try]
    except RuntimeError:
        import sys  # For the exception info of the caught error

        record = logging.LogRecord(
            "n", logging.ERROR, __file__, 1, "m", (), sys.exc_info()
        )
    assert flt.filter(record)
    assert record.exc_info is not None
    assert record.exc_text is None


def test_filter_redacts_a_cached_traceback() -> None:
    """This function checks that traceback text another handler already rendered is cleaned too."""
    flt = log.RedactFilter(["token"])
    record = logging.LogRecord("n", logging.ERROR, __file__, 1, "m", (), None)
    record.exc_text = "Traceback ... ValueError: /x?token=abc"
    assert flt.filter(record)
    assert record.exc_text == "Traceback ... ValueError: /x?token=***"


class _Unprintable:
    """This class is a log argument that cannot be turned into text."""

    def __repr__(self) -> str:
        """
        This method fails.

        Raises:
            RuntimeError: Always.
        """
        msg = "no text"
        raise RuntimeError(msg)


@pytest.mark.parametrize(
    ("msg", "args"),
    [
        ("50% done %s", (SECRET,)),
        ("%s and %s", (URL,)),
        ("%s", (URL, {"key": SECRET})),
        ("%d rows", (SECRET.encode(),)),
        ("%(url)s %(rows)d", ({"url": URL, "rows": SECRET},)),
        (f"{SECRET} %s %s", (1,)),
        ("%s", (_Unprintable(),)),
        (_Unprintable(), ()),
    ],
)
def test_a_wrong_log_call_is_reported_and_masked(
    logger: logging.Logger,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    msg: object,
    args: tuple[object, ...],
) -> None:
    """
    This function checks that a log call whose message cannot be built does not stop the program.

    ``logging`` reports it on stderr with its arguments, which are masked.

    Args:
        logger (logging.Logger): The logger, with a filter and a handler.
        capsys (pytest.CaptureFixture[str]): Reads stderr.
        monkeypatch (pytest.MonkeyPatch): Keeps pytest's own handler, which
            raises such errors, away from the record.
        msg (object): The format.
        args (tuple[object, ...]): Arguments that do not fit it.
    """
    monkeypatch.setattr(logger, "propagate", False)
    flt = log.RedactFilter(["api_key"])
    flt.register(SECRET)
    logger.addFilter(flt)
    logger.addHandler(logging.StreamHandler())
    logger.warning(msg, *args)
    logger.warning("went on")
    err = capsys.readouterr().err
    assert "--- Logging error ---" in err
    assert err.endswith("went on\n")
    assert SECRET not in err


def test_filter_keeps_a_record_with_a_wrong_exc_info() -> None:
    """This function checks that an ``exc_info`` that is no exception info does not stop the program."""
    flt = log.RedactFilter(["api_key"])
    for info in ((1,), (ValueError, ValueError("x"), "no traceback")):
        record = logging.LogRecord("n", logging.ERROR, __file__, 1, "m", (), None)
        vars(record)["exc_info"] = info
        assert flt.filter(record)
        assert vars(record)["exc_info"] is info
