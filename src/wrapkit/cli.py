"""
This module holds helpers for the wrappers' python-fire command lines.

Fire turns a class's methods into subcommands with no hand-written parsing,
but a few of its habits need correcting in every wrapper:

* a bare boolean flag takes the next word as its value, so ``--no-cache
  browse`` swallows the subcommand (:func:`bind_bool_flags`);
* arguments that look like numbers arrive as ints, so ``--start 2024`` is
  ``2024`` and the code ``01`` cannot be written bare (:func:`as_text`,
  :func:`literal_keeping_codes`, :func:`set_parse_fns`).

:func:`run` wraps the Fire call itself: expected errors print a short
``Error: ...`` line and exit 1, with the traceback sent to the log; any other
error prints its full traceback and exits 1. Both are masked by the logger's
:class:`~wrapkit.log.RedactFilter`, as the log is.
:func:`resolve_out` routes bare output file names into ``outputs/``.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import inspect  # For finding the CLI's commands and their parameters
import re  # For spotting bare file names and leading-zero codes
import sys  # For the default argv and printing errors to stderr
import traceback  # For printing an unexpected error's full traceback
from pathlib import Path  # For the output path and the outputs folder
from typing import TYPE_CHECKING, Any  # For type hints

from wrapkit.log import RedactFilter  # For masking secrets in printed errors

if TYPE_CHECKING:
    import logging  # For the logger type hint
    from collections.abc import Callable, Iterable, Mapping  # For parameter type hints

__all__ = [
    "as_text",
    "bind_bool_flags",
    "literal_keeping_codes",
    "resolve_out",
    "run",
    "set_parse_fns",
]


def resolve_out(path: str, outputs: str | Path = "outputs") -> str:
    """
    This function routes a bare filename into the outputs folder.

    A path with no directory part (``data.csv``) is written under ``outputs``
    (created if needed); a path that already has a directory, relative or
    absolute, is returned unchanged, ``./data.csv`` included.

    Args:
        path (str): The user-supplied destination.
        outputs (str | Path): The folder for bare names.

    Returns:
        str: The path to write to.
    """
    candidate = Path(path)
    # Path("./data.csv").parent is Path() too, so look at the text as typed.
    if candidate.parent == Path() and not re.search(r"[\\/]", path):
        folder = Path(outputs)
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder / candidate.name)
    return path


def as_text(value: object) -> str | None:
    """
    This function passes a CLI value through as text.

    Fire parses arguments that look like numbers, so ``--start 2024`` arrives
    as the int ``2024``. Turning it back into a string keeps a ``str | None``
    contract and gives the same query (and cache entry) as the library call.

    Args:
        value (object): The value Fire passed, or ``None``.

    Returns:
        str | None: ``None`` unchanged, anything else as ``str(value)``.
    """
    return None if value is None else str(value)


def bind_bool_flags(argv: list[str], flags: Iterable[str]) -> list[str]:
    """
    This function pins bare boolean flags to ``True`` wherever they appear.

    ``--no-cache`` (or ``--no_cache``) becomes ``--no_cache=True``, so the flag
    works before or after the subcommand. Arguments after a standalone ``--``
    (Fire's own flags such as ``--help``) are left alone.

    Args:
        argv (list[str]): The arguments, without the program name.
        flags (Iterable[str]): Flag names with underscores, such as
            ``"no_cache"``.

    Returns:
        list[str]: A new argument list.
    """
    spellings: dict[str, str] = {}
    for flag in flags:
        bound = f"--{flag}=True"
        spellings[f"--{flag}"] = bound
        spellings[f"--{flag.replace('_', '-')}"] = bound
    out: list[str] = []
    for i, arg in enumerate(argv):
        if arg == "--":
            return out + argv[i:]
        out.append(spellings.get(arg, arg))
    return out


#: A quoted string literal (group 1, left alone) or a bare word that starts with
#: a zero followed by a digit (group 2), such as the code ``01``. A word joined
#: to a ``-``, ``/`` or ``:`` is part of a date or a time (``2024-01-15``,
#: ``06/2024``, ``08:30``) and is left alone.
_LEADING_ZERO_WORD = re.compile(
    r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"""
    r"""|(?<![\w./-])(0\d[\w.]*)(?![\w./:-])"""
)


def literal_keeping_codes(value: str) -> object:
    """
    This function parses a Fire argument, keeping leading-zero codes as text.

    Fire reads an argument as a Python literal with bare words allowed
    (``{stateid: CO}``), but ``{generatorid: 01}`` is not valid Python, so Fire
    passes the whole text on as a string, and ``00`` becomes the int ``0``.
    Such words are quoted first, so they arrive as ``"01"`` and ``"00"``.
    Quoted values and other numbers parse as before.

    Args:
        value (str): The argument's raw command-line text.

    Returns:
        object: The parsed value.
    """
    from fire import parser  # For Fire's own literal parsing of an argument

    quoted = _LEADING_ZERO_WORD.sub(
        lambda match: match.group(1) or repr(match.group(2)), value
    )
    return parser.DefaultParseValue(quoted)


def set_parse_fns(cli: type, parsers: Mapping[str, Callable[[str], object]]) -> None:
    """
    This function registers Fire parse functions on every command that takes those parameters.

    Fire stores the setting on the method itself, so calling this again is
    harmless.

    Args:
        cli (type): The CLI class.
        parsers (Mapping[str, Callable[[str], object]]): Parameter name to
            parse function.
    """
    from fire import decorators  # For SetParseFns, which registers the parsers

    for name in dir(cli):
        command = getattr(cli, name)
        if name.startswith("_") or not inspect.isfunction(command):
            continue
        params = inspect.signature(command).parameters
        if chosen := {k: fn for k, fn in parsers.items() if k in params}:
            decorators.SetParseFns(**chosen)(command)


def _masked(text: str, logger: logging.Logger) -> str:
    """
    This function masks secrets in text the way ``logger``'s own filters mask its records.

    Text printed outside logging never reaches a filter, so the ``redact`` of
    every :class:`~wrapkit.log.RedactFilter` attached to ``logger`` itself is
    applied to it, in the order the filters run on a record. Other filters are
    skipped: they cannot rewrite plain text.

    Args:
        text (str): Text shown outside logging, such as an error message.
        logger (logging.Logger): The logger whose filters apply.

    Returns:
        str: ``text`` with its secrets replaced by ``***``; unchanged when no
        filter matches.
    """
    # A LoggerAdapter creates its records on the logger it wraps, so that
    # logger's filters are the ones that mask them.
    target = getattr(logger, "logger", logger)
    for flt in getattr(target, "filters", ()):
        if isinstance(flt, RedactFilter):
            text = flt.redact(text)
    return text


def run(
    cli: type,
    *,
    name: str,
    logger: logging.Logger,
    expected: tuple[type[BaseException], ...],
    argv: list[str] | None = None,
    bool_flags: Iterable[str] = (),
    error_prefix: str = "Error",
    failure_message: str = "Command failed",
) -> Any:  # ruff: ignore[any-type] - whatever the command returns
    """
    This function runs a Fire CLI, turning expected errors into a short message and exit 1.

    The two texts a user sees come from the caller, so a wrapper whose CLI
    speaks another language keeps it (``error_prefix="Fehler"``).

    The error's message is printed, not logged, so no logging filter sees it.
    It gets the masking its DEBUG record gets instead: the ``redact`` of every
    :class:`~wrapkit.log.RedactFilter` attached to ``logger`` itself. A
    ``requests`` error quotes the request URL, so with the usual
    ``RedactFilter(["api_key"]).install(package)`` and that package's logger
    passed here, the line shows ``api_key=***``, as the log does. A filter on
    a parent logger or on a handler is not used, so attach it to ``logger``.
    A message with no secret is printed unchanged.

    Any other error (not ``SystemExit`` or ``KeyboardInterrupt``) would
    otherwise reach Python's own handler, which prints its traceback, URLs
    and all, with no masking. It is caught too: the traceback goes to the log
    at DEBUG and is printed to stderr, masked the same way, and the exit code
    is 1, as Python's would be.

    Args:
        cli (type): The CLI class (Fire instantiates it with the global flags).
        name (str): The program name shown in help.
        logger (logging.Logger): Receives the traceback at DEBUG. The
            :class:`~wrapkit.log.RedactFilter` instances attached to it also
            mask the printed message.
        expected (tuple[type[BaseException], ...]): Errors shown as
            ``Error: <message>`` on stderr instead of a traceback, with
            secrets masked as in the log.
        argv (list[str] | None): Arguments without the program name;
            ``sys.argv[1:]`` when ``None``.
        bool_flags (Iterable[str]): Boolean flags to pin with
            :func:`bind_bool_flags`.
        error_prefix (str): Printed before an expected error's message, as
            ``<prefix>: <message>``.
        failure_message (str): The DEBUG log line that carries the traceback.

    Returns:
        Any: What the command returned, as ``fire.Fire`` gives it back (Fire
        has already printed it).

    Raises:
        SystemExit: With code 1 after any error the command raised; Fire also
            raises it for usage errors.
    """
    import fire  # For running the CLI class (fire.Fire)

    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return fire.Fire(cli, name=name, command=bind_bool_flags(args, bool_flags))
    except expected as exc:
        logger.debug(failure_message, exc_info=True)
        # A requests error quotes the URL, key included: mask it as the log does.
        message = _masked(str(exc), logger)
        print(f"{error_prefix}: {message}", file=sys.stderr)  # ruff: ignore[print]
        raise SystemExit(1) from exc
    except Exception as exc:
        logger.debug(failure_message, exc_info=True)
        # Unexpected, so the whole traceback, as Python would print it, but
        # masked: an httpx or urllib3 error deep in the chain quotes the URL.
        trace = "".join(traceback.format_exception(exc))
        print(_masked(trace, logger), end="", file=sys.stderr)  # ruff: ignore[print]
        raise SystemExit(1) from exc
