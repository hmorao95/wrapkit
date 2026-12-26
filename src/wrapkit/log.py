"""
This module sets up logging for the wrappers: a quiet library logger, CLI handlers, secret redaction.

A wrapper, as a library, only emits records on its package logger
(:func:`package_logger`); nothing is printed until an application or the
wrapper's CLI attaches handlers. The CLI calls :func:`configure_logging`, which
adds a colored console handler on stderr and, optionally, a plain-text DEBUG
log file.

API keys often travel in the query string, and both HTTP clients log full URLs
(``urllib3`` at DEBUG, and at WARNING when a response's headers fail to parse;
``httpx`` at INFO), while ``httpcore``, the transport under ``httpx``, logs
response headers at DEBUG, and ``hpack``, under both over HTTP/2, the request's
headers too. A :class:`RedactFilter` installed on those loggers
masks the key's query parameter by pattern and every registered secret wherever
it appears, without dropping any record. A logger's filters only see records
created on that logger, not those its children pass up, so :data:`HTTP_LOGGERS`
names each module logger that writes them rather than a parent such as
``urllib3``. For the same reason, the handlers :func:`configure_logging`
attaches apply the package logger's own :class:`RedactFilter` instances
themselves, so a record from a child logger (``<package>.client``) reaches the
console and the log file masked too.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import logging  # For loggers, filters, handlers and formatters
import re  # For the pattern that masks secret query parameters
import sys  # For the console handler's stream (stderr)
from typing import TYPE_CHECKING  # For the type-only imports below

from wrapkit._secrets import (
    mask_text,  # For masking every spelling of a secret
    named,  # For matching a parameter name in every spelling
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence  # For parameter type hints

__all__ = [
    "CLI_HANDLER_FLAG",
    "HTTP_LOGGERS",
    "LOG_LEVELS",
    "PlainFormatter",
    "RedactFilter",
    "configure_logging",
    "loggable",
    "package_logger",
]

#: Levels accepted by a CLI's ``--log-level`` flag.
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

#: Attribute set on the handlers :func:`configure_logging` installs, so a second
#: call replaces them instead of stacking duplicates.
CLI_HANDLER_FLAG = "_wrapkit_cli_handler"

#: Third-party loggers that write request URLs or HTTP headers (and so any key
#: in them). Each is named exactly: a filter on a parent logger does not run on
#: records from its children.
HTTP_LOGGERS = (
    "urllib3.connectionpool",
    "urllib3.util.retry",
    "httpx",
    # urllib3 2.x: the request URL with its query, at WARNING, when a response's
    # headers fail to parse; and "Redirecting <url> -> <location>" at INFO when a
    # PoolManager follows a redirect.
    "urllib3.connection",
    "urllib3.poolmanager",
    # httpcore: the response headers (a redirect's Location can repeat the
    # query) in its DEBUG traces of HTTP/1.1 and HTTP/2 exchanges.
    "httpcore.http11",
    "httpcore.http2",
    # hpack, which httpx and urllib3 use over HTTP/2: every header sent or
    # received, the key header among them, at DEBUG.
    "hpack.hpack",
    "hpack.table",
)

# The logger that also writes whole header blocks as bytes. They are
# compressed, so a secret in them cannot be found, but anyone can read it back.
_HEADER_BLOCK_LOGGER = "hpack.hpack"

# Secrets shorter than this are not masked as plain text: replacing a tiny
# string everywhere would mangle unrelated words, in a log line as in the data
# a snapshot stores. The query-parameter pattern still masks short keys inside
# the URLs of log lines and errors.
_MIN_SECRET_LENGTH = 8

# Renders a record's traceback as plain text, so it can be redacted.
_TRACEBACKS = logging.Formatter()


def package_logger(name: str) -> logging.Logger:
    """
    This function returns a package's logger, silent until someone attaches a handler.

    Adds a :class:`logging.NullHandler` once, so the library never prints on its
    own and never triggers the "no handlers" fallback.

    Args:
        name (str): The logger name, normally the import name of the package.

    Returns:
        logging.Logger: The logger.
    """
    logger = logging.getLogger(name)
    if not any(isinstance(h, logging.NullHandler) for h in logger.handlers):
        logger.addHandler(logging.NullHandler())
    return logger


def _traceback(record: logging.LogRecord) -> str:
    """
    This function returns the traceback a handler would write for a record.

    Args:
        record (logging.LogRecord): The record.

    Returns:
        str: The text, or ``""`` when the record has no traceback or its
        ``exc_info`` is not one, so that no handler can write it.
    """
    if record.exc_text:
        return record.exc_text
    info = record.exc_info
    try:
        if isinstance(info, tuple) and isinstance(info[1], BaseException):
            return _TRACEBACKS.formatException((type(info[1]), info[1], info[2]))
    except Exception:  # ruff: ignore[catch-exception-or-base-exception] - whatever the caller passed as exc_info
        return ""
    return ""


class RedactFilter(logging.Filter):
    """
    This class removes secrets from log records.

    Each record's message is rewritten with ``***`` in place of the value of
    any of the given query parameters (``api_key=<value>``) and of every
    registered secret, and so are its traceback and stack (an exception
    message often quotes the request URL). Records are never dropped, so
    applications keep their HTTP logs, minus the secret. The cleaned text is
    frozen into the record, so later formatting cannot put the secret back: a
    traceback that held a secret is kept as text only (``exc_info`` is
    cleared). A log call that is itself wrong (more placeholders than
    arguments, say) is reported by ``logging`` as without the filter, with the
    secrets masked.
    """

    def __init__(self, params: Iterable[str] = ()) -> None:
        """
        This method builds a filter that masks the given query parameters.

        Args:
            params (Iterable[str]): Query-parameter names whose values are
                secret, such as ``"api_key"`` or ``"token"``. The names match
                at a word boundary, so ``key`` does not match inside
                ``api_key``, and also as a URL encodes them
                (``%24%24app_token`` for ``$$app_token``).
        """
        super().__init__()
        self.secrets: set[str] = set()
        names = set(params)
        self._pattern = re.compile(rf"({named(names)}=)[^&\s\"']+") if names else None

    def register(self, secret: str | None) -> None:
        """
        This method masks ``secret`` wherever it appears in a record.

        A client looks for the same secrets in the answers a snapshot stores
        and in the headers and body a redirect would send to another host. A
        shorter value is ignored in all of these, because it may well be an
        ordinary word or number of the data: masking ``demo`` or ``2024``
        everywhere would damage a stored answer for good. Such a key is
        still masked as the value of its query parameter, in log lines and
        errors. A secret made only of digits is not masked inside a longer
        number.

        No secret is found in base64 (a Basic ``Authorization`` header), in
        the stored bytes of a UTF-16 answer, or where a server read its ``+``
        as a space and repeats it so.

        Args:
            secret (str | None): The secret; ``None`` or a value shorter than
                eight characters is ignored.
        """
        if secret and len(secret) >= _MIN_SECRET_LENGTH:
            self.secrets.add(secret)

    def redact(self, text: str) -> str:
        r"""
        This method returns ``text`` with every secret masked.

        A registered secret is masked as it is and as a URL, JSON, HTML or
        Python's ``repr`` writes it: percent-encoded, with escapes such as
        ``\/``, ``\n`` and ``\u002f``, or with references such as ``&#x2F;``.
        Also useful outside logging, for example on an exception message that
        quotes the request URL.

        Args:
            text (str): Any text.

        Returns:
            str: The text with secret parameter values and registered secrets
            replaced by ``***``.
        """
        # Whole secrets first: the value of a parameter ends at "&" or a quote,
        # which a secret may hold.
        text = mask_text(text, self.secrets)
        if self._pattern is not None:
            text = self._pattern.sub(r"\g<1>***", text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        """
        This method redacts secrets from a record's message, traceback and stack.

        Args:
            record (logging.LogRecord): The record about to be emitted.

        Returns:
            bool: Always ``True``: the record is kept, only its text changes.
        """
        if record.name == _HEADER_BLOCK_LOGGER:
            self._hide_header_block(record)
        try:
            message = record.getMessage()
        except Exception:  # ruff: ignore[catch-exception-or-base-exception] - whatever the caller's arguments raise
            self._mask_arguments(record)
        else:
            cleaned = self.redact(message)
            if cleaned != message:
                record.msg, record.args = cleaned, ()
        trace = _traceback(record)
        safe = self.redact(trace)
        if safe != trace:
            record.exc_info, record.exc_text = None, safe
        if record.stack_info:
            record.stack_info = self.redact(record.stack_info)
        return True

    def _hide_header_block(self, record: logging.LogRecord) -> None:
        """
        This method replaces a compressed header block in a record by its size.

        ``hpack`` logs each block as the only argument of its message, next to
        a readable (and masked) line for every header in it.

        Args:
            record (logging.LogRecord): A record of the ``hpack.hpack`` logger;
                left as it is by a filter with no parameter name and no secret.
        """
        args = record.args
        masks = bool(self.secrets or self._pattern)
        if masks and isinstance(args, tuple) and len(args) == 1:
            block = args[0]
            if isinstance(block, bytes | bytearray | memoryview):
                record.args = (f"<{len(block)} bytes of compressed headers>",)

    def _mask_arguments(self, record: logging.LogRecord) -> None:
        """
        This method masks the parts of a record whose message cannot be built.

        ``logging`` reports such a log call on stderr when a handler formats
        the record, and prints the message and its arguments there.

        Args:
            record (logging.LogRecord): The record; it stays as wrong as it was.
        """
        record.msg = self._mask_argument(record.msg)
        args = record.args
        if isinstance(args, tuple):
            record.args = tuple(map(self._mask_argument, args))
        elif (masked := self._mask_argument(args)) is not args:  # a mapping
            record.args = (masked,)

    def _mask_argument(self, value: object) -> object:
        """
        This method masks one argument of a log call.

        Args:
            value (object): The argument.

        Returns:
            object: The argument itself, or its masked text if it holds a secret.
        """
        try:
            text = value if isinstance(value, str) else repr(value)
        except Exception:  # ruff: ignore[catch-exception-or-base-exception] - an object that cannot be shown shows no secret
            return value
        cleaned = self.redact(text)
        return value if cleaned == text else cleaned

    def install(self, *loggers: str) -> RedactFilter:
        """
        This method attaches this filter to the HTTP loggers and to the named loggers.

        Args:
            *loggers (str): Further logger names, normally the package logger,
                as a safety net.

        Returns:
            RedactFilter: This filter, so ``f = RedactFilter(...).install(...)``
            reads in one line.
        """
        for name in (*HTTP_LOGGERS, *loggers):
            logger = logging.getLogger(name)
            if self not in logger.filters:
                logger.addFilter(self)
        return self


class _HandlerRedaction(logging.Filter):
    """
    This class applies a logger's :class:`RedactFilter` instances on a handler.

    A logger's filters do not run on records its child loggers pass up, but a
    handler's filters run on every record it emits. Attached to the handlers
    of a package logger, this masks the records of ``<package>.client`` and
    other children as the package logger's own filters mask its records. The
    filters are looked up on each record, so one installed after the handlers
    applies as well.
    """

    def __init__(self, logger: logging.Logger) -> None:
        """
        This method remembers whose filters to apply.

        Args:
            logger (logging.Logger): The logger the handler is attached to.
        """
        super().__init__()
        self.logger = logger

    def filter(self, record: logging.LogRecord) -> bool:
        """
        This method redacts the record with each of the logger's redaction filters.

        Args:
            record (logging.LogRecord): The record about to be emitted.

        Returns:
            bool: Always ``True``: the record is kept, only its text changes.
        """
        for flt in list(self.logger.filters):
            if isinstance(flt, RedactFilter):
                flt.filter(record)
        return True


def loggable(params: Sequence[tuple[str, str]], hidden: Iterable[str]) -> str:
    """
    This function renders request parameters for a log line, leaving secret ones out.

    Args:
        params (Sequence[tuple[str, str]]): Request parameters as (name, value)
            pairs.
        hidden (Iterable[str]): Names of the parameters to leave out.

    Returns:
        str: ``name=value`` pairs joined by ``&``.
    """
    skip = set(hidden)
    return "&".join(f"{k}={v}" for k, v in params if k not in skip)


class PlainFormatter(logging.Formatter):
    """
    This class is a file formatter that always renders tracebacks without color.

    ``logging`` caches a record's formatted traceback in ``exc_text`` for the
    next handler. The colored console formatter (on Python 3.13+) renders it
    with ANSI color codes, which would then leak into the log file; this
    formatter ignores the cache and formats the traceback itself. A record
    whose traceback :class:`RedactFilter` cleaned keeps only that (plain) text,
    and it is used as it is.
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        This method formats a record, re-rendering any traceback as plain text.

        Args:
            record (logging.LogRecord): The record to format.

        Returns:
            str: The formatted line(s).
        """
        if record.exc_info is None:
            return super().format(record)
        cached, record.exc_text = record.exc_text, None
        try:
            return super().format(record)
        finally:
            record.exc_text = cached


def configure_logging(
    logger: logging.Logger,
    level: str | int = "WARNING",
    log_file: str | None = None,
    *,
    flag: str = CLI_HANDLER_FLAG,
) -> None:
    """
    This function attaches a CLI's console (and optional file) handlers to a package logger.

    Only a command line calls this; libraries never configure logging. The
    console handler writes colored records to stderr, so stdout keeps only the
    command's output and can still be piped. The file handler, when requested,
    appends every record down to DEBUG with full timestamps, whatever the
    console level. Both handlers apply the :class:`RedactFilter` instances
    attached to ``logger`` to every record they write, the records of its
    child loggers included. Calling it again replaces the handlers it added
    earlier (those carrying the ``flag`` attribute) rather than stacking
    duplicates.

    Args:
        logger (logging.Logger): The package logger.
        level (str | int): Console threshold, one of ``DEBUG``, ``INFO``,
            ``WARNING`` or ``ERROR`` (case-insensitive). Anything else, such as
            the number Fire makes of ``--log-level 10``, is rejected.
        log_file (str | None): Path of a log file to append to, or ``None`` for
            console logging only.
        flag (str): Attribute name that marks the installed handlers.

    Raises:
        ValueError: If ``level`` is not one of the accepted names.
    """
    # Imported lazily: only a CLI needs colored output.
    import colorlog  # For the colored console handler and formatter

    name = str(level).upper()
    if name not in LOG_LEVELS:
        msg = f"log_level must be one of {', '.join(LOG_LEVELS)}, got {level!r}."
        raise ValueError(msg)
    console_level = getattr(logging, name)

    for handler in list(logger.handlers):
        if getattr(handler, flag, False):
            logger.removeHandler(handler)
            handler.close()

    console = colorlog.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(
        colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s - %(levelname)s%(reset)s %(message)s",
            datefmt="%H:%M:%S",
            log_colors={
                "DEBUG": "cyan",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "red,bg_white",
            },
        )
    )
    handlers: list[logging.Handler] = [console]

    if log_file:
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            PlainFormatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        handlers.append(file_handler)

    for handler in handlers:
        setattr(handler, flag, True)
        # A child logger's records skip the logger's own filters; mask them here.
        handler.addFilter(_HandlerRedaction(logger))
        logger.addHandler(handler)
    # The logger must pass the most verbose level any handler wants.
    logger.setLevel(logging.DEBUG if log_file else console_level)
