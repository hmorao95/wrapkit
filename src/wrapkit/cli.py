"""
This module holds helpers for the wrappers' python-fire command lines.

Fire turns a class's methods into subcommands with no hand-written parsing,
but a few of its habits need correcting in every wrapper:

* a bare boolean flag takes the next word as its value, so ``--no-cache
  browse`` swallows the subcommand (:func:`bind_bool_flags`);
* arguments that look like numbers arrive as numbers, so ``--start 2024`` is
  ``2024`` and the code ``01`` cannot be written bare (:func:`as_text`,
  :func:`literal_keeping_codes`, :func:`set_parse_fns`);
* a command runs before Fire looks at the options it does not know, so a
  misspelt filter is only reported once the unfiltered data are in the file
  (:func:`run`).

:func:`run` wraps the Fire call itself: expected errors print a short
``Error: ...`` line and exit 1, with the traceback sent to the log; any other
error prints its full traceback and exits 1. Both are masked by the logger's
:class:`~wrapkit.log.RedactFilter`, as the log is.
:func:`resolve_out` routes bare output file names into ``outputs/``.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import contextlib  # For what holds while a command runs, such as masked stderr
import inspect  # For finding the CLI's commands and their parameters
import math  # For spotting codes that overflow as numbers
import re  # For spotting bare file names and codes that look like numbers
import sys  # For the default argv and printing errors to stderr
import traceback  # For printing an unexpected error's full traceback
from pathlib import Path  # For the output path and the outputs folder
from typing import TYPE_CHECKING, Any  # For type hints

from wrapkit.log import RedactFilter  # For masking secrets in printed errors

if TYPE_CHECKING:
    import logging  # For the logger type hint
    from collections.abc import (  # For type hints
        Callable,
        Generator,
        Iterable,
        Iterator,
        Mapping,
    )
    from types import FunctionType  # For the commands' type hint
    from typing import TextIO  # For the output streams' type hint

    from fire.trace import FireTrace  # For Fire's record of a command line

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


#: The decimal numbers on the command line, each with its text as typed.
_TYPED: list[tuple[float, str]] = []


@contextlib.contextmanager
def _remembering_numbers() -> Generator[None]:
    """
    This function has Fire's parser note how a decimal number was typed, for :func:`as_text`.

    The parser is replaced while the command runs, rather than registered on
    each command: Fire would list a registered one in the command's help. A
    Fire without that function runs as it is, and no number is noted.

    Yields:
        None: While the numbers are noted.
    """
    from fire import parser  # For the parser that Fire uses for a value

    _TYPED.clear()
    parse = getattr(parser, "DefaultParseValue", None)
    if parse is None:
        yield
        return

    def noted(text: str) -> object:
        """
        This function parses a value as Fire does and notes a decimal number.

        Args:
            text (str): The value as typed.

        Returns:
            object: The parsed value.
        """
        value: object = parse(text)
        if isinstance(value, float):
            _TYPED.append((value, text.strip()))
        return value

    parser.DefaultParseValue = noted  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        parser.DefaultParseValue = parse


def as_text(value: object) -> str | None:
    """
    This function passes a CLI value through as text.

    Fire parses arguments that look like numbers, so ``--start 2024`` arrives
    as the int ``2024``. Turning it back into a string keeps a ``str | None``
    contract and gives the same query (and cache entry) as the library call.
    In a command run by :func:`run`, a decimal number comes back as it was
    typed, so ``--start 2024.10`` is ``"2024.10"`` (October) and not
    ``"2024.1"``.

    Args:
        value (object): The value Fire passed, or ``None``.

    Returns:
        str | None: ``None`` unchanged, a decimal number of the command line
        as typed, anything else as ``str(value)``.
    """
    # The number itself, not one equal to it: 2024.1 may be typed as well.
    typed = next((text for number, text in _TYPED if number is value), None)
    return None if value is None else typed or str(value)


def bind_bool_flags(argv: list[str], flags: Iterable[str]) -> list[str]:
    """
    This function pins bare boolean flags to ``True`` wherever they appear.

    ``--no-cache`` (or ``--no_cache``) becomes ``--no_cache=True``, so the flag
    works before or after the subcommand. A ``True`` or ``False`` right after
    the flag is its value: ``--no-cache False`` becomes ``--no_cache=False``.
    Arguments after a standalone ``--`` (Fire's own flags such as ``--help``)
    are left alone.

    Args:
        argv (list[str]): The arguments, without the program name.
        flags (Iterable[str]): Flag names with underscores, such as
            ``"no_cache"``.

    Returns:
        list[str]: A new argument list.
    """
    spellings: dict[str, str] = {}
    for flag in flags:
        spellings[f"--{flag}"] = f"--{flag}"
        spellings[f"--{flag.replace('_', '-')}"] = f"--{flag}"
    out: list[str] = []
    rest = list(argv)
    while rest and rest[0] != "--":
        arg = rest.pop(0)
        if arg in spellings:
            value = rest.pop(0) if rest and rest[0] in {"True", "False"} else "True"
            arg = f"{spellings[arg]}={value}"
        out.append(arg)
    return out + rest


#: A quoted string literal (group 1, left alone) or a bare word that may be a
#: code (group 2): one that starts with a zero followed by a digit, such as
#: ``01``, or digits, an ``E`` and three or more digits, such as ``16E0603``. A
#: word joined to a ``-``, ``/`` or ``:`` is part of a date or a time
#: (``2024-01-15``, ``06/2024``, ``08:30``) and is left alone.
_CODE_WORD = re.compile(
    r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"""
    r"""|(?<![\w./-])(0\d[\w.]*|\d+[eE]\d{3,})(?![\w./:-])"""
)


def _quoted_code(match: re.Match[str]) -> str:
    """
    This function quotes a code found by :data:`_CODE_WORD`.

    The brackets keep Python from joining two quoted words that stand side by
    side into one.

    Args:
        match (re.Match[str]): A quoted literal or a bare word.

    Returns:
        str: The bare word as ``('01')``; a quoted literal, and a number that
        Python can hold (``1e300``, but not the code ``07E10``), unchanged.
    """
    word = match[2]
    if match[1] or _is_number(word):
        return match[0]
    return f"({word!r})"


def _is_number(word: str) -> bool:
    """
    This function tells whether a word found by :data:`_CODE_WORD` is a number after all.

    Args:
        word (str): Digits, perhaps with an ``E`` or a point.

    Returns:
        bool: True for ``1e300``. False for a word that starts with a zero
        and a digit, and for one whose exponent has a zero in front
        (``16E0603``) or gives an infinite number.
    """
    if re.match(r"0\d", word) or not re.search(r"[eE][1-9]", word):
        return False
    return math.isfinite(float(word))


def literal_keeping_codes(value: str) -> object:
    """
    This function parses a Fire argument, keeping codes that look like numbers as text.

    Fire reads an argument as a Python literal with bare words allowed
    (``{stateid: CO}``), but ``{generatorid: 01}`` is not valid Python, so Fire
    passes the whole text on as a string, and ``00`` becomes the int ``0``.
    A code such as ``16E0603`` is read as a power of ten, here an infinite one.
    Such words are quoted first, so they arrive as ``"01"``, ``"00"`` and
    ``"16E0603"``. Quoted values and other numbers (``1e5`` included) parse as
    before, and text that is no literal (``Area 01``) comes back as typed.

    Args:
        value (str): The argument's raw command-line text.

    Returns:
        object: The parsed value.
    """
    from fire import parser  # For Fire's own literal parsing of an argument

    quoted = _CODE_WORD.sub(_quoted_code, value)
    parsed: object = parser.DefaultParseValue(quoted)
    # Fire returns what it cannot parse as it is, here with the added quotes.
    return parser.DefaultParseValue(value) if parsed == quoted else parsed


def _commands(cli: type) -> Iterator[FunctionType]:
    """
    This function lists the functions behind a CLI's commands.

    Args:
        cli (type): The CLI class.

    Yields:
        FunctionType: Each public method, class methods and static methods included.
    """
    for name in dir(cli):
        command = inspect.getattr_static(cli, name)
        if isinstance(command, (classmethod, staticmethod)):
            command = command.__func__
        if not name.startswith("_") and inspect.isfunction(command):
            yield command


def set_parse_fns(cli: type, parsers: Mapping[str, Callable[[str], object]]) -> None:
    """
    This function registers Fire parse functions on every command that takes those parameters.

    A parser for ``codes`` also applies to every value of ``*codes``. Fire
    stores the setting on the method itself, so calling this again is harmless.

    Args:
        cli (type): The CLI class.
        parsers (Mapping[str, Callable[[str], object]]): Parameter name to
            parse function.
    """
    from fire import decorators  # For SetParseFns, which registers the parsers

    for command in _commands(cli):
        params = inspect.signature(command).parameters
        if chosen := {k: fn for k, fn in parsers.items() if k in params}:
            decorators.SetParseFns(**chosen)(command)
        for name, parse in chosen.items():
            if params[name].kind is inspect.Parameter.VAR_POSITIONAL:
                # Fire looks the parser of these values up under no name.
                decorators.SetParseFn(parse, None)(command)


#: What a command returns when it returns data, by the name in its annotation.
_DATA_TYPES: dict[str, type] = {
    kind.__name__: kind for kind in (str, int, float, bool, bytes, dict, list, tuple)
} | {"None": type(None)}


def _data_types(command: Callable[..., object]) -> set[type]:
    """
    This function tells which types of plain data a command returns.

    Args:
        command (Callable[..., object]): The command.

    Returns:
        set[type]: The types of its return annotation, such as ``{str}`` for
        ``str`` and ``{dict, NoneType}`` for ``dict[str, int] | None``. Empty
        when that names any other type, or is missing.
    """
    returned = inspect.signature(command).return_annotation
    if returned is inspect.Signature.empty:
        return set()
    names = (
        returned if isinstance(returned, str) else inspect.formatannotation(returned)
    )
    while (outer := re.sub(r"\[[^][]*\]", "", names)) != names:
        names = outer
    kinds = [name.strip() for name in names.split("|")]
    if any(kind not in _DATA_TYPES for kind in kinds):
        return set()
    return {_DATA_TYPES[kind] for kind in kinds}


class _LeaveToFireError(Exception):
    """This class is raised where only calling the CLI can show what an argument does."""


def _after_call(component: Any, args: list[str], separator: str) -> list[str]:  # ruff: ignore[any-type] - a class or a command
    """
    This function splits off the arguments that a call takes, without calling anything.

    Args:
        component (Any): The class or the command.
        args (list[str]): The arguments.
        separator (str): The word that ends the arguments of a call, ``-``.

    Returns:
        list[str]: The arguments that Fire would keep for what the call returns.
    """
    from fire import core, decorators  # For Fire's own parsing of a call

    metadata = decorators.GetMetadata(component)
    end = args.index(separator) if separator in args else len(args)
    parse = core._MakeParseFn(component, metadata)  # ruff: ignore[private-member-access] - Fire has no public one
    _, _, rest, _ = parse(args[:end])
    return [*rest, *args[end:]] if rest else args[end + 1 :]


def _member(component: object, word: str) -> Any:  # ruff: ignore[any-type] - whatever the CLI has
    """
    This function finds the command or the command group that a word names, running no code of the CLI.

    Args:
        component (object): An instance of the CLI class or a command group.
        word (str): The word as typed, with dashes or underscores.

    Returns:
        Any: The member.

    Raises:
        _LeaveToFireError: If it is a property, or a value that is computed in
            another way.
    """
    name = word if word in dir(component) else word.replace("-", "_")
    found = inspect.getattr_static(component, name)
    if inspect.isroutine(found) or isinstance(found, (classmethod, staticmethod)):
        return getattr(component, name)
    if hasattr(type(found), "__get__"):
        raise _LeaveToFireError
    return found


def _left_over(cli: type, name: str, args: list[str]) -> FireTrace | None:
    """
    This function looks for an argument that neither the CLI class nor its command takes.

    It follows the command line as Fire does, and splits it with Fire's own
    functions, but calls nothing. Where Fire might still find a use for an
    argument it gives no answer: a command may return a function, or an object
    with commands of its own.

    Args:
        cli (type): The CLI class.
        name (str): The program name shown in the usage error.
        args (list[str]): The arguments.

    Returns:
        FireTrace | None: Fire's record of a command line with an argument
        that nothing takes; ``None`` when there is none.

    Raises:
        _LeaveToFireError: If only Fire can tell.
    """
    from fire import core, parser, trace  # For Fire's own parsing and its record

    args, fire_flags = parser.SeparateFlagArgs(args)
    if {"-h", "--help"} & {*args}:
        raise _LeaveToFireError
    separator = parser.CreateParser().parse_known_args(fire_flags)[0].separator
    path = trace.FireTrace(initial_component=cli, name=name, separator=separator)
    component: Any = cli
    while not inspect.isroutine(component):
        if inspect.isclass(component):
            args = _after_call(component, args, separator)
            if (component.__new__, type(component)) != (object.__new__, type):
                raise _LeaveToFireError
            component = object.__new__(component)
        if callable(component) or isinstance(component, (dict, list, tuple)):
            raise _LeaveToFireError
        word = args.pop(0)
        component = _member(component, word)
        path.AddAccessedProperty(component, word, [word], None, None)
    kinds = _data_types(component)
    args = _after_call(component, args, separator)
    while args and args[0] == separator:
        args = args[1:]
    if not args or not kinds:
        return None
    # Fire looks for a member of the result, such as ``upper``, or for a key or
    # a position in it.
    if any({args[0], args[0].replace("-", "_")} & {*dir(kind)} for kind in kinds) or (
        kinds & {dict, list, tuple} and not core._IsFlag(args[0])  # ruff: ignore[private-member-access] - Fire has no public one
    ):
        raise _LeaveToFireError
    path.AddError(core.FireError("Could not consume arg:", args[0]), [args[0]])
    return path


def _refuse_unknown_options(cli: type, name: str, args: list[str]) -> None:
    """
    This function ends the program before the command runs when Fire would refuse an argument after it.

    Fire's own message goes to stderr (``ERROR: Could not consume arg:
    --towns=Oeiras``), and ``FireExit``, a ``SystemExit`` with code 2, ends the
    program as Fire does.

    Args:
        cli (type): The CLI class.
        name (str): The program name.
        args (list[str]): The arguments.
    """
    # Fire itself reports whatever this check cannot follow, also when a later
    # version lacks a function used here. ``FireExit`` is not an ``Exception``.
    with contextlib.suppress(Exception):
        from fire import core  # For Fire's own error message and exit

        if path := _left_over(cli, name, args):
            refused = core.FireExit(2, path)
            core._DisplayError(path)  # ruff: ignore[private-member-access] - Fire has no public one
            raise refused


class _OutputEncodingError(Exception):
    """This class is raised when the result has a letter that the output cannot hold."""


@contextlib.contextmanager
def _clear_encoding_errors() -> Generator[None]:
    """
    This function explains the error of a letter that the output's encoding lacks.

    On Windows a file or a pipe gets the encoding of the system's language,
    which does not have every letter in the data (``Łódź`` in cp1252), and
    Python's own error does not say what to do about it.

    Yields:
        None: While the command runs and Fire prints its result.

    Raises:
        _OutputEncodingError: With the letter, the encoding and the setting
            that helps.
        UnicodeEncodeError: As it came, when the output is not its cause.
    """
    try:
        yield
    except UnicodeEncodeError as exc:
        letter = exc.object[exc.start]
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        errors = getattr(sys.stdout, "errors", None) or "strict"
        # Another encoder failed on the text of a request or of another file,
        # and what UTF-8 lacks is no letter.
        if (
            _encoder_that_fails(letter, encoding, errors) != exc.encoding
            or _encoder_that_fails(letter, "utf-8", "strict") is not None
        ):
            raise
        msg = (
            f"The output's encoding ({encoding}) does not have the letter {letter!r}. "
            f"Set the environment variable PYTHONUTF8=1 to write the output as UTF-8."
        )
        raise _OutputEncodingError(msg) from exc


def _encoder_that_fails(letter: str, encoding: str, errors: str) -> str | None:
    """
    This function tells whether an encoding fails on a letter.

    Args:
        letter (str): The letter.
        encoding (str): The encoding.
        errors (str): What a stream with it does with a letter it lacks.

    Returns:
        str | None: Its name as an error gives it (``charmap`` for cp1252);
        ``None`` when the encoding has the letter.
    """
    try:
        letter.encode(encoding, errors)
    except UnicodeEncodeError as exc:
        return exc.encoding
    return None


class _MaskedStream:
    """This class passes text on to another stream with its secrets masked."""

    def __init__(self, stream: TextIO, logger: logging.Logger) -> None:
        """
        This method keeps the stream and the logger.

        Args:
            stream (TextIO): Where the text goes.
            logger (logging.Logger): The logger whose filters mask it.
        """
        self._stream = stream
        self._logger = logger

    def write(self, text: str) -> int:
        """
        This method writes a text.

        Args:
            text (str): The text.

        Returns:
            int: Its length.
        """
        self._stream.write(_masked(text, self._logger))
        return len(text)

    def writelines(self, lines: Iterable[str]) -> None:
        """
        This method writes several texts.

        Args:
            lines (Iterable[str]): The texts.
        """
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:  # ruff: ignore[any-type] - whatever the stream has
        """
        This method hands everything else to the stream.

        Args:
            name (str): An attribute of the stream.

        Returns:
            Any: The stream's attribute.
        """
        return getattr(self._stream, name)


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
    is 1, as Python's would be. What Fire and the command write to stderr
    themselves is masked as well, such as a usage error, which repeats the
    command line with the key in it. Stdout, the command's result, is not.

    An option that neither the class nor the command takes, such as a misspelt
    one, ends the program with Fire's error and exit code 2 before the command
    runs. This covers the commands whose return annotation is a type of plain
    data (``str``, ``dict[str, Any]``, ``None``), so annotate them. After any
    other command Fire may still have a use for the option, and reports it
    once the command has run.

    A letter that the output's encoding lacks, as in a file or a pipe on
    Windows, ends the program with exit code 1 and a message that says how to
    write UTF-8. Nothing is written in another way than Fire writes it.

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
        SystemExit: With code 1 after any error the command raised, and with
            code 2 after a usage error, as Fire does.
    """
    import fire  # For running the CLI class (fire.Fire)

    args = bind_bool_flags(list(sys.argv[1:] if argv is None else argv), bool_flags)
    # Python has no stderr in a program without a console.
    stderr: Any = sys.stderr and _MaskedStream(sys.stderr, logger)
    shown: tuple[type[BaseException], ...] = (*expected, _OutputEncodingError)
    try:
        with (
            contextlib.redirect_stderr(stderr),
            _clear_encoding_errors(),
            _remembering_numbers(),
        ):
            _refuse_unknown_options(cli, name, args)
            return fire.Fire(cli, name=name, command=args)
    except shown as exc:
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
