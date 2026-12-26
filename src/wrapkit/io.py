r"""
This module writes a DataFrame to CSV, Excel, Parquet or JSON, chosen by file extension, and hashes a frame's content.

The wrappers' ``to_csv`` / ``to_excel`` / ``to_parquet`` / ``to_json`` methods
and their CLIs' ``--out`` flag all route through :func:`write_frame`, so every
wrapper writes the same way: no index, an Excel sheet named ``data`` with
timezone-naive datetimes (Excel has no time zones), and JSON as a list of
records with ISO dates.

JSON output holds numbers and times in full. A number reads back with
``json.loads`` as the float in the frame; a ``float32`` number has the digits
that read back as the same ``float32``, as in a CSV file. A time has three
digits after the seconds, or six or nine when it is finer than a millisecond or
a microsecond, and a time with a zone is written in UTC. JSON has no infinity:
like a missing value, it is written as ``null``.
``pandas.read_json`` changes the last digits of long numbers unless it is
called with ``precise_float=True``.

Excel has no dates before 1900 either. In a column or header that holds
earlier ones, those are written as text (``1850-12-31``, with the time of day
if any time in the column has one) and the others stay dates. Times of several
zones in one column are written as text that ends in their UTC offset, since
without it they could not be compared.

Text that starts with ``=`` is written to Excel as text, never as a formula:
the data comes from third-party APIs, and a formula such as ``=HYPERLINK(...)``
or ``=WEBSERVICE(...)`` in a cell could send the sheet's contents elsewhere
when the file is opened.

A CSV file holds the text as the API sent it, but a spreadsheet that opens
the file runs a cell starting with ``=``, ``+``, ``-``, ``@``, a tab or a
carriage return as a formula, and some run one whose sign is a full-width
character or comes after spaces, line breaks or a byte-order mark.
:func:`write_frame` logs a warning on the ``wrapkit.io`` logger naming the
columns that hold such text, in a cell or in the header. Numbers such as
``-1.5`` and ``-1,234``, and the dash and space of an indented list item, do
not count. With ``formula_guard=True`` it writes those cells with a
leading ``'``, which spreadsheets show as text; the file then no longer holds
the data exactly as sent, so keep the guard for files meant to be opened in a
spreadsheet, not for a dataset checked by its hash or read back by code.

The warning and the guard take the file as split at its commas. Where the
decimal sign is a comma, as in Portugal and Germany, Excel splits a CSV file
it opens at semicolons instead: the text ``foo;=1+1`` then gives a cell with
the formula ``=1+1``, which neither of them finds. There, write an ``.xlsx``
file, or import the CSV file with the comma as its separator.

The same frame written twice gives the same bytes, so a replication package
can check a dataset by its hash:

- CSV is UTF-8 with ``"\n"`` line endings on every operating system.
- JSON is UTF-8, non-ASCII text escaped, with ``"\n"`` line endings.
- A CSV or JSON name that ends in ``.gz``, ``.bz2``, ``.xz``, ``.zst``,
  ``.zip`` or ``.tar`` (also ``.tar.gz``, ``.tar.bz2`` and ``.tar.xz``) is
  compressed that way, without the time of writing: a gzip header holds a
  zero, and a zip member 1980-01-01 00:00:00.
- Excel gets fixed document times (created and modified at
  2000-01-01T00:00:00Z) and zip members stamped 1980-01-01 00:00:00, in
  sorted order. The bytes depend on the openpyxl version and on the zlib
  Python was built with, which does the compression.
- Parquet is byte-identical for one pyarrow version. The file records that
  version (``created_by``) and the pandas version (in its schema metadata),
  so a newer pyarrow or pandas can change the bytes but not the data. It
  also holds the frame's ``attrs``. Of the retrievals attached to a frame
  (:func:`~wrapkit.provenance.attach`) it leaves out the time and the source
  (network, cache or snapshot), which differ between two runs that get the
  same answers; the provenance record has both. So give the retrievals of
  that record, not those of the frame read from the Parquet file, to the
  record of a file made from it (see
  :func:`~wrapkit.provenance.write_record`).

Where the bytes can differ, :func:`frame_digest` compares content instead:
it hashes a canonical text form that is the same for a frame and its Parquet
round trip. It is the same for a CSV file once the few columns that
``pandas.read_csv`` changes are read as what they were;
:func:`frame_digest` lists them. For a JSON file it is the same once the
times, which JSON holds as text, are parsed again: this holds for text,
integers, ``float64`` numbers and times, not for ``float32`` numbers,
infinities or durations.

Every write is atomic: the file is written in a temporary folder next to the
destination and moved into place, so an interrupted run leaves the previous
file (or none), never a half-written one. Windows refuses to replace a file
that another program has open. The write then tries again for up to a second,
which is enough for a virus scanner; for a file open in Excel it raises a
``PermissionError`` that says so.

A new file has the access rights of any file made in its folder. On Linux and
macOS a file that is written again keeps its mode. On Windows it takes the
rights of its folder again: give rights to the folder, not to one file. A
provenance record can be read by those who can read its data file.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import contextlib  # For ignoring a temporary folder that cannot be removed
import datetime as dt  # For recognising timestamps in frame_digest and Excel output
import hashlib  # For the SHA-256 of frame_digest
import json  # For the lines of frame_digest and the check of a frame's attributes
import logging  # For the warning about formula-like text in a CSV
import math  # For the finite and integral float checks
import operator  # For comparing lists by the objects they hold
import os  # For telling Windows, where a private folder makes its files private
import re  # For fixing the times in the .xlsx core properties
import secrets  # For the name of the temporary folder and the mark around numbers in JSON
import shutil  # For the temporary folder and the access rights of an atomic write
import zipfile  # For rewriting the .xlsx archive with fixed timestamps
from decimal import Decimal  # For the decimal numbers pandas 2 writes as floats
from io import BytesIO  # For the in-memory .xlsx before it is rewritten
from pathlib import Path  # For the destination path and its suffix
from typing import TYPE_CHECKING, Any, Literal  # For the format and option types

import pandas as pd  # For the DataFrame, its writers and value checks

from wrapkit._files import (
    retry_while_in_use,  # For replacing a file another program has open
)
from wrapkit.provenance import (
    ATTR,  # For finding the records attached to a frame
    CANNOT_CREATE,  # For the message about a folder that refuses new files
    CANNOT_REPLACE,  # For the message about a file in use
    record_matches,  # For telling whether the record of an earlier write still holds
    record_path,  # For finding that record
    retrievals_of,  # For the records attached to a frame
    without_times,  # For the records in a Parquet file
    write_record,  # For the provenance record beside the file
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable  # For the type hints of the writers

    from wrapkit.provenance import Retrieval  # For the record option's type

__all__ = ["FrameFormat", "frame_digest", "frame_format", "write_frame"]

#: The formats :func:`write_frame` writes.
FrameFormat = Literal["csv", "excel", "parquet", "json"]

# The logger of the warning about formula-like text in a CSV file.
_LOGGER = logging.getLogger("wrapkit.io")
# Text a spreadsheet runs as a formula when it opens a CSV file: a leading
# =, +, -, @, tab or carriage return (OWASP's list for CSV injection), or the
# full-width form of a sign. The second part is for programs that skip blanks,
# line breaks or a byte-order mark; there, "- " is an indented list item.
_FORMULA_START = re.compile(
    r"[=+\-@\t\r\uff1d\uff0b\uff0d\uff20]"
    r"|[\s\u200b\ufeff]+(?:[=@\uff1d\uff20]|[+\-\uff0b\uff0d](?!\s))"
)
# Leading-sign text that is only a number, or only dashes (a common "no
# value" marker), which a spreadsheet does not run as a formula. A number may
# have separators and a percent sign, and be in full-width characters.
_HARMLESS = re.compile(
    r"[+\-\uff0b\uff0d]?[.,\uff0e\uff0c]*\d[\d.,\uff0e\uff0c]*(?:[eE][+-]?\d+)?%?"
    r"|[\-\uff0d]+"
)
# The blanks around such text that do not make it a formula.
_BLANKS = " \n\xa0\u202f\u3000\ufeff"

# The endings of a compressed file that pandas knows, in lower case.
_COMPRESSED = re.compile(r"(?:\.tar)?\.(?:gz|bz2|xz)$|\.(?:tar|zip|zst)$")
# Those of a compressed tar archive that pandas knows in lower case only.
_TAR_CAPITALS = re.compile(r"\.tar\.(?:bz2|xz)$", re.IGNORECASE)
# An array of more values than this is shortened by numpy's str().
_SHORTENED = 1000
# The first year Excel has dates for.
_EXCEL_START = 1900
# The first year with four digits.
_FULL_YEAR = 1000

# In JSON, pandas writes a number from 1e-15 to 1e16 with 10 decimals, and any
# other with 10 digits.
_TINY, _HUGE = 1e-15, 1e16
# The limits of _exact_floats' test for a whole array.
_SURE, _WIDE = 2**17, 2**19
# Whether pandas writes a Decimal in JSON as text (pandas 3) or as a float (2).
_DECIMAL_AS_TEXT = '"1"' in pd.Series([Decimal(1)]).to_json()
# numpy's array type; wrapkit depends on numpy only through pandas.
_NDARRAY: Any = type(pd.Index([]).to_numpy())
# The values in a cell that pandas writes as a list in JSON.
_LISTS = (list, tuple, set, frozenset, pd.Series, pd.Index, _NDARRAY)
# The object columns, by the name pandas infers for them, that hold nothing
# JSON output could shorten.
_NO_FRACTIONS = frozenset({"boolean", "empty", "integer", "string"})

# The created and modified times in an .xlsx core.xml, as openpyxl writes them.
_XLSX_TIMES = re.compile(rb"(<dcterms:(created|modified)\b[^>]*>)[^<]*(</dcterms:\2>)")
# What they are set to: the fixed instant 2000-01-01T00:00:00Z.
_XLSX_INSTANT = rb"\g<1>2000-01-01T00:00:00Z\g<3>"
# The .xlsx member that holds the document properties.
_XLSX_CORE = "docProps/core.xml"
# The zip timestamp of every .xlsx member; 1980 is the earliest zip allows.
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
# "Made by" Unix with rw------- permissions, as zipfile marks a member on Unix.
_ZIP_UNIX = 3
_ZIP_MODE = 0o600 << 16


def frame_format(path: str | Path) -> FrameFormat:
    """
    This function picks the output format from a file name.

    The ending of a compressed file, such as ``.gz`` or ``.zip``, is skipped:
    ``data.json.gz`` is JSON. Capitals do not matter.

    Args:
        path (str | Path): The destination.

    Returns:
        FrameFormat: ``excel`` for ``.xlsx``/``.xls``, ``parquet`` for
        ``.parquet``, ``json`` for ``.json``, otherwise ``csv``. A ``.xls``
        name and a compressed Excel or Parquet file are still refused when
        written (see :func:`write_frame`).
    """
    suffix = Path(_COMPRESSED.sub("", Path(path).name.lower())).suffix
    if suffix in {".xlsx", ".xls"}:
        return "excel"
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".json":
        return "json"
    return "csv"


def write_frame(
    frame: pd.DataFrame,
    path: str | Path,
    fmt: FrameFormat | None = None,
    *,
    record: bool | Iterable[Retrieval] = False,
    formula_guard: bool = False,
) -> Path:
    """
    This function writes ``frame`` to ``path``, atomically and with reproducible bytes.

    The same frame gives the same bytes on every run and operating system, as
    the module docstring sets out per format. Parquet bytes also depend on the
    pyarrow version, which the file records; :func:`frame_digest` compares
    content across versions and formats. The file is written in a temporary
    folder in ``path``'s folder and then moved over ``path``, so a failed
    write leaves an existing file unchanged and no temporary file behind.

    A provenance record that an earlier write left beside ``path`` is not
    changed without ``record``; when it does not describe the new file, a
    warning on the ``wrapkit.io`` logger says so.

    Args:
        frame (pd.DataFrame): The data.
        path (str | Path): The destination; its parent must exist.
        fmt (FrameFormat | None): The format, or ``None`` to choose by
            extension (see :func:`frame_format`).
        record (bool | Iterable[Retrieval]): Also write the provenance record
            ``<path>.provenance.json`` (:func:`~wrapkit.provenance.write_record`)
            with the file's SHA-256, :func:`frame_digest`, the row count, the
            column types and these retrievals: ``True`` takes the ones
            attached to the frame (:func:`~wrapkit.provenance.retrievals_of`),
            and an iterable gives them, such as
            ``session_recorder().since(mark)``. ``False`` writes the data
            file only. A frame read from a Parquet file has its retrievals
            without their times, and a warning says that the record lacks
            them: give ``read_record("data.parquet").retrievals`` rather than
            ``True``.
        formula_guard (bool): For CSV output, write text a spreadsheet would
            run as a formula (it starts with ``=``, ``+``, ``-``, ``@``, a tab
            or a carriage return, and is not a number; the module docstring
            has the details) with a leading ``'``, headers included. Without
            it such text is written as is and a warning names its columns.
            Neither covers a formula after a semicolon in the text, which
            matters where Excel splits CSV files at semicolons.
            Other formats are not affected. The provenance record's
            :func:`frame_digest` is that of ``frame``, not of the guarded
            file.

    Returns:
        Path: The path written.

    Raises:
        ValueError: For Excel output to a ``.xls`` name. The file would be
            written as ``.xlsx`` (the only Excel format openpyxl writes), and
            Excel warns about such a file when it is opened. For the name of a
            compressed Excel file, such as ``data.xlsx.gz``, and, without
            ``fmt``, for that of a compressed Parquet file: neither format is
            compressed again. With ``record``, also for a frame with duplicate
            column names (see :func:`frame_digest`). Nothing is written then.
        PermissionError: If ``path`` stays open in another program for about a
            second (on Windows), or may not be replaced, or if its folder
            refuses new files. With ``record`` also if this holds for the
            record; the new data file is then in place beside the old record.
        OSError: If ``path``'s folder does not exist, with the message pandas
            gives for it: ``Cannot save file into a non-existent directory:
            '<folder>'``.
    """
    path = Path(path)
    kind = fmt or frame_format(path)
    compressed = _COMPRESSED.search(path.name.lower()) is not None
    if kind == "excel" and (compressed or path.suffix.lower() == ".xls"):
        msg = (
            f"Cannot write {path.name}: Excel output is written in the .xlsx "
            "format; use a .xlsx file name."
        )
        raise ValueError(msg)
    if kind == "parquet" and compressed and fmt is None:
        msg = (
            f"Cannot write {path.name}: a Parquet file is compressed inside, not "
            "as a whole; use a .parquet file name."
        )
        raise ValueError(msg)
    # Worked out before the data file is written, so a frame the record
    # refuses leaves no file without its record.
    retrievals = (
        None
        if record is False
        else retrievals_of(frame)
        if record is True
        else tuple(record)
    )
    digest = None if retrievals is None else frame_digest(frame)
    writer = _WRITERS.get(kind, _write_csv)
    out = frame
    if writer is _write_csv:
        out = _guard_formulas(frame, path, guard=formula_guard)
    if not path.parent.is_dir():
        # The message pandas gave before writes went through a temporary
        # folder; wrappers show it to users and their tests expect it.
        msg = f"Cannot save file into a non-existent directory: '{path.parent}'"
        raise OSError(msg)
    folder = _temporary_folder(path)
    try:
        # The temporary file has the destination's own name, so pandas infers
        # the same compression and a gzip header names the same file. Only
        # .TAR.BZ2 and .TAR.XZ get small letters: pandas needs them to compress.
        target = folder / _TAR_CAPITALS.sub(lambda end: end[0].lower(), path.name)
        writer(out, target)
        if kind not in {"excel", "parquet"}:
            _drop_archive_time(target)
        if os.name != "nt" and path.exists():
            shutil.copymode(path, target)  # Windows takes the rights of the folder
        try:
            retry_while_in_use(target.replace, path)
        except PermissionError as exc:
            raise PermissionError(exc.errno, CANNOT_REPLACE, str(path)) from exc
    finally:
        with contextlib.suppress(OSError):
            retry_while_in_use(shutil.rmtree, folder)
    if retrievals is None:
        if record_path(path).exists() and not record_matches(path):
            _LOGGER.warning(
                "The provenance record %s does not describe %s as it is now."
                " To replace the record, write the file with record= or call"
                " write_record after this; or delete the record.",
                record_path(path).name,
                path.name,
            )
    else:
        write_record(
            path,
            retrievals,
            data_sha256=digest,
            rows=len(frame),
            columns={str(name): str(dtype) for name, dtype in frame.dtypes.items()},
        )
    return path


def _temporary_folder(path: Path) -> Path:
    """
    This function creates the folder in which a file is written before it is moved to its place.

    It is a folder, not a file as in ``write_atomic``, so that the file inside
    can have the destination's own name, which a gzip header holds, and the
    access rights of any new file, not those of a private one.

    ``tempfile.mkdtemp`` is not used: in a folder where Windows refuses new
    files it tries two billion names, one after the other. And from Python
    3.12.4 on it lets only the owner into the folder on Windows, which the
    file would keep after the move.

    Args:
        path (Path): The destination; its folder must exist.

    Returns:
        Path: The new folder, beside ``path``.

    Raises:
        PermissionError: If ``path``'s folder refuses new files.
    """
    folder = path.with_name(f".wrapkit-{secrets.token_urlsafe(6)}")
    try:
        folder.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    except PermissionError as exc:
        raise PermissionError(exc.errno, CANNOT_CREATE, str(path.parent)) from exc
    return folder


def _compression(path: Path) -> Literal["infer"] | dict[str, Any]:
    """
    This function returns pandas' compression option for ``path``: gzip with a zero timestamp for ``.gz``.

    pandas infers the compression from the extension, and its gzip header
    otherwise holds the time of writing, so the same data would give
    different bytes on every run.

    Args:
        path (Path): The destination.

    Returns:
        Literal["infer"] | dict[str, Any]: ``{"method": "gzip", "mtime": 0}``
        for a ``.gz`` name; a compressed tar archive, its member named after
        the file, for a ``.tar.gz`` name; otherwise ``"infer"``.
    """
    name = path.name.lower()
    if name.endswith(".tar.gz"):
        member = path.name.removesuffix(path.name[-len(".tar.gz") :])
        return {"method": "tar", "mode": "w:gz", "archive_name": member}
    if name.endswith(".gz"):
        return {"method": "gzip", "mtime": 0}
    return "infer"


def _drop_archive_time(path: Path) -> None:
    """
    This function takes the time of writing out of a ``.zip`` or ``.tar.gz`` file; other files are left alone.

    Args:
        path (Path): The file, as pandas wrote it.
    """
    name = path.name.lower()
    if name.endswith(".zip"):
        path.write_bytes(_fix_zip(path.read_bytes()))
    elif name.endswith(".tar.gz"):
        with path.open("r+b") as stream:
            stream.seek(4)  # the MTIME field of the gzip header
            stream.write(bytes(4))


def _is_formula(value: object) -> bool:
    """
    This function tells whether a cell is text a spreadsheet would run as a formula.

    Args:
        value (object): The cell.

    Returns:
        bool: ``True`` for a string that starts as ``_FORMULA_START`` says and
        is neither a number nor only dashes.
    """
    return (
        isinstance(value, str)
        and _FORMULA_START.match(value) is not None
        and _HARMLESS.fullmatch(value.strip(_BLANKS)) is None
    )


def _guard_formulas(frame: pd.DataFrame, path: Path, *, guard: bool) -> pd.DataFrame:
    """
    This function finds formula-like text in a frame bound for CSV, and guards it or warns.

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination, for the warning.
        guard (bool): Prefix ``'`` to each such cell and header, rather
            than warn.

    Returns:
        pd.DataFrame: ``frame`` itself when nothing is changed, else a guarded
        copy.
    """
    levels = frame.columns.nlevels
    headers = [label if levels > 1 else (label,) for label in frame.columns]
    # Any type but numbers, booleans and times may hold text: objects, the
    # string types and categories.
    texts = {
        i
        for i, dtype in enumerate(frame.dtypes)
        if dtype.kind not in "biufcmM" and any(map(_is_formula, frame.iloc[:, i]))
    }
    flagged = [
        str(label)
        for i, label in enumerate(frame.columns)
        if i in texts or any(map(_is_formula, headers[i]))
    ]
    if not flagged:
        return frame
    if not guard:
        _LOGGER.warning(
            "Columns %s of %s hold text a spreadsheet would run as a formula"
            " (it starts with =, +, -, @, a tab or a carriage return); it is"
            " written as is. Pass formula_guard=True to write_frame to prefix"
            " it with ' for a file meant to be opened in a spreadsheet.",
            ", ".join(flagged),
            path.name,
        )
        return frame
    out = frame.copy(deep=False)
    for i in texts:
        cells = [f"'{v}" if _is_formula(v) else v for v in frame.iloc[:, i]]
        column: Any = pd.Series(cells, index=frame.index, dtype=object)
        out.isetitem(i, column)
    labels = [
        tuple(f"'{part}" if _is_formula(part) else part for part in header)
        for header in headers
    ]
    if labels != headers:
        out.columns = (
            pd.MultiIndex.from_tuples(labels)
            if levels > 1
            else pd.Index([label for (label,) in labels])
        )
    return out


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    r"""
    This function writes ``frame`` as UTF-8 CSV with ``"\n"`` line endings, without its index.

    pandas would otherwise end lines with the operating system's separator,
    ``"\r\n"`` on Windows. Dates before the year 1000 have four digits for the
    year (:func:`_with_full_years`).

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    _with_full_years(frame).to_csv(
        path,
        index=False,
        lineterminator="\n",
        encoding="utf-8",
        compression=_compression(path),
    )


def _with_full_years(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function gives the dates before the year 1000 that pandas 2 writes to CSV as ``1-01-01`` their four digits.

    ISO 8601 needs them, and no parser reads such a date without them.
    pandas 3 writes them itself.

    Args:
        frame (pd.DataFrame): The data.

    Returns:
        pd.DataFrame: ``frame`` itself when it has no such dates, else a copy
        with their columns, or the column labels, as text.
    """
    columns: dict[int, Any] = {
        i: texts
        for i in range(frame.shape[1])
        if (texts := _full_years(frame.iloc[:, i])) is not None
    }
    names = frame.columns
    labels = (
        _full_years(names.to_series()) if isinstance(names, pd.DatetimeIndex) else None
    )
    if not columns and labels is None:
        return frame
    out = frame.copy(deep=False)
    for i, column in columns.items():
        out.isetitem(i, column)
    if labels is not None:
        out.columns = pd.Index(labels, dtype=object)
    return out


def _full_years(column: pd.Series[Any]) -> pd.Series[Any] | None:
    """
    This function does the work of :func:`_with_full_years` for one column.

    Args:
        column (pd.Series[Any]): The column.

    Returns:
        pd.Series[Any] | None: The text of the dates, or ``None`` when pandas
        writes the column right.
    """
    dtype: Any = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    if dtype.kind != "M":
        return None
    dates: Any = column.astype(dtype)
    if not (dates.dt.year < _FULL_YEAR).any():
        return None
    # The text pandas writes to CSV: without the time if every one is midnight.
    texts = dates.astype(str)
    full = texts.str.replace(
        r"^\d{1,3}(?=-)", lambda year: year[0].zfill(4), regex=True
    )
    return None if full.equals(texts) else full.astype(object).where(dates.notna())


def _write_json(frame: pd.DataFrame, path: Path) -> None:
    r"""
    This function writes ``frame`` as a JSON list of records with ISO dates.

    pandas writes JSON as UTF-8 (non-ASCII text escaped) with ``"\n"`` line
    endings on every operating system. On its own it rounds numbers to 10
    decimals and cuts times to milliseconds, so the cells that would lose
    digits are given to it as text (:func:`_exact_frame`). The text of a
    number is enclosed in a mark, which is then taken out of the JSON together
    with the quotes.

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    # The function DataFrame.to_json itself opens a path with. It is not part of
    # pandas' documented interface, so nothing but JSON output depends on it.
    from pandas.io.common import get_handle  # ty: ignore[import-not-found]

    # Random, so that no text in the data starts or ends with it.
    mark = secrets.token_hex(8)
    text = _exact_frame(frame, mark).to_json(
        orient="records", date_format="iso", indent=2
    )
    text = text.replace(f'"{mark}', "").replace(f'{mark}"', "")
    with get_handle(path, "w", compression=_compression(path)) as handles:
        handles.handle.write(text)


def _exact_frame(frame: pd.DataFrame, mark: str) -> pd.DataFrame:
    """
    This function replaces the numbers and times pandas would shorten in JSON with text that holds them exactly.

    Args:
        frame (pd.DataFrame): The data.
        mark (str): Put before and after the text of a number.

    Returns:
        pd.DataFrame: ``frame`` itself when pandas writes all of it exactly,
        else a changed copy.
    """
    columns = {
        i: cells
        for i in range(frame.shape[1])
        if (cells := _exact_column(frame.iloc[:, i], mark)) is not None
    }
    # pandas writes labels as text: only those that are times lose digits.
    old = list(frame.columns)
    labels = [_exact_time(label) for label in old]
    if not columns and _same(old, labels):
        return frame
    out = frame.copy(deep=False)
    for i, cells in columns.items():
        column: Any = pd.Series(cells, index=frame.index, dtype=object)
        out.isetitem(i, column)
    if not _same(old, labels):
        out.columns = pd.Index(labels, dtype=object)
    return out


def _exact_column(column: pd.Series[Any], mark: str) -> list[object] | None:
    """
    This function does the work of :func:`_exact_frame` for the cells of one column.

    Args:
        column (pd.Series[Any]): The column.
        mark (str): Put before and after the text of a number.

    Returns:
        list[object] | None: The cells to write instead, or ``None`` when
        pandas writes the column exactly.
    """
    dtype: Any = column.dtype
    if pd.api.types.is_integer_dtype(dtype):
        # Not read below: an array of nullable integers can turn into floats.
        return None
    values: Any
    if isinstance(dtype, pd.DatetimeTZDtype):
        values = column.to_numpy(f"M8[{dtype.unit}]")
    elif pd.api.types.is_float_dtype(dtype) and hasattr(dtype, "numpy_dtype"):
        # A nullable or Arrow column. A missing value becomes NaN, and pandas
        # writes both as null.
        values = column.astype(dtype.numpy_dtype).to_numpy()
    else:
        values = column.to_numpy()
    if values.dtype.kind == "f":
        floats: Any = _exact_floats(values, mark)
        return None if floats is values else list(floats)
    if values.dtype.kind == "M":
        if (pd.isna(values) | (values == values.astype("M8[ms]"))).all():
            return None
        values = column.astype(object)
    elif values.dtype.kind == "m":
        if values.dtype == "m8[ns]":
            return None
        values = column.astype(object)
    elif (
        values.dtype.kind not in "Oc"
        or pd.api.types.infer_dtype(values) in _NO_FRACTIONS
    ):
        return None
    cells = values.tolist()
    exact = [_exact_value(cell, mark) for cell in cells]
    return None if _same(cells, exact) else exact


def _exact_floats(numbers: object, mark: str) -> object:
    """
    This function turns the numbers of a float array that pandas would round in JSON into marked text.

    Args:
        numbers (object): A numpy array of floats.
        mark (str): Put before and after the text of a number.

    Returns:
        object: ``numbers`` itself when pandas writes all of it exactly, else
        an array of objects.
    """
    values: Any = numbers
    size = abs(values.astype("float64"))
    # From _WIDE on, neighbouring floats are more than 1e-10 apart, so 10
    # decimals always tell them apart. A smaller number is written exactly if
    # numpy's rounding to 10 decimals leaves it as it is. If not, it can still
    # be written exactly when it is below _TINY, where pandas counts digits
    # instead of decimals, or from _SURE on, where that rounding is not exact.
    small = size.copy()
    small[~(size < _WIDE)] = 0
    rounded = small.round(10).astype(values.dtype) != small.astype(values.dtype)
    rounded |= size >= _HUGE
    unsure = rounded & ((size < _TINY) | (size >= _SURE))
    rounded[unsure] = [_is_rounded(number) for number in values[unsure]]
    if not rounded.any():
        return numbers
    exact = values.astype(object)
    texts = values[rounded].astype(str).tolist()
    exact[rounded] = [f"{mark}{text}{mark}" for text in texts]
    return exact


def _exact_value(value: object, mark: str) -> object:
    """
    This function replaces the numbers and times in a cell that pandas would shorten in JSON.

    Args:
        value (object): The cell, or a value in a list, array or mapping in
            it.
        mark (str): Put before and after the text of a number.

    Returns:
        object: ``value`` itself when pandas writes it exactly; else the
        marked text of a number, the text of a time, or a list or dict that
        holds them.
    """
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, Decimal) or pd.api.types.is_float(value):
        # A subclass of float, such as an Enum, can print itself as anything.
        number = float(value) if isinstance(value, float) else value
        return f"{mark}{number!s}{mark}" if _is_rounded(number) else value
    parts: dict[object, object] | list[object]
    if isinstance(value, dict):
        parts = value
    elif type(value) is complex or isinstance(value, pd.Interval):
        # pandas writes these as a mapping of their public attributes.
        names = [name for name in dir(value) if not name.startswith("_")]
        fields = {name: getattr(value, name) for name in names}
        parts = {name: field for name, field in fields.items() if not callable(field)}
    elif isinstance(value, _LISTS) and pd.api.types.is_list_like(value):
        if isinstance(value, _NDARRAY) and value.dtype.kind == "f":
            return _exact_floats(value, mark)
        parts = list(value)
        if isinstance(value, _NDARRAY) and value.dtype.kind == "m" and value.ndim == 1:
            # numpy's own durations are not the ones pandas writes right.
            parts = list(pd.Series(value))
    else:
        return _exact_time(value)
    old = list(parts.values()) if isinstance(parts, dict) else parts
    new = [_exact_value(part, mark) for part in old]
    if _same(old, new):
        return value
    return dict(zip(parts, new, strict=True)) if isinstance(parts, dict) else new


def _exact_time(value: object) -> object:
    """
    This function turns a time finer than a millisecond into ISO text, in the form pandas gives times in JSON, and corrects durations.

    Args:
        value (object): A cell or a column label.

    Returns:
        object: The text, with six digits after the seconds, or nine when the
        time has nanoseconds; a time with a zone is in UTC and ends in ``Z``.
        For a duration what :func:`_exact_duration` returns. ``value`` itself
        when it is neither.
    """
    if isinstance(value, dt.timedelta):
        return _exact_duration(value)
    time: Any = value
    if getattr(getattr(value, "dtype", None), "kind", "") == "M":
        # A numpy time. Those pandas writes exactly may be out of the range
        # of its Timestamp.
        if pd.isna(time) or time == time.astype("M8[ms]"):
            return value
    elif value is pd.NaT or not isinstance(value, dt.datetime):
        return value
    stamp = pd.Timestamp(time)
    if stamp.microsecond % 1000 == 0 and stamp.nanosecond == 0:
        return value
    if stamp.tzinfo is None:
        return stamp.isoformat()
    return f"{stamp.tz_convert(None).isoformat()}Z"


def _exact_duration(value: dt.timedelta) -> object:
    """
    This function replaces a duration that pandas would write as another one in JSON.

    pandas writes a duration from its number of nanoseconds. One too long to
    have such a number, from 292 years on, comes out as another duration or as
    ``null``; and pandas 2 takes the numbers of a column held in seconds,
    milliseconds or microseconds for nanoseconds.

    Args:
        value (dt.timedelta): The duration, pandas' or Python's own.

    Returns:
        object: The duration in nanoseconds (``value`` itself when it already
        is, or is Python's own), or its ISO text, in pandas' form, when it is
        too long for them.
    """
    try:
        exact = pd.Timedelta(value).as_unit("ns")
    except pd.errors.OutOfBoundsTimedelta:
        minutes, seconds = divmod(value.seconds, 60)
        hours, minutes = divmod(minutes, 60)
        # Three digits after the seconds, or six, or none.
        digits = f".{value.microseconds:06}".removesuffix("000").removesuffix(".000")
        return f"P{value.days}DT{hours}H{minutes}M{seconds}{digits}S"
    return value if getattr(value, "unit", "ns") == "ns" else exact


def _is_rounded(number: object) -> bool:
    """
    This function tells whether a number loses digits when pandas writes it in JSON.

    pandas writes 10 decimals, or 10 digits for a number below 1e-15 or above
    1e16. That is enough for a ``float32`` when the text reads back as the same
    ``float32``, as it is in a CSV file.

    Args:
        number (object): A Python or numpy float, or a ``Decimal``, which
            pandas 2 writes as a float and pandas 3 as text.

    Returns:
        bool: ``True`` when the text pandas writes reads back as another
        number.
    """
    if isinstance(number, Decimal) and _DECIMAL_AS_TEXT:
        return False
    exact: Any = number
    value: Any = float(exact) if isinstance(exact, Decimal) else exact
    size = abs(float(value))
    text = f"{value:.10f}" if _TINY <= size < _HUGE else f"{value:.10g}"
    return math.isfinite(value) and type(exact)(text) != exact


def _same(old: list[Any], new: list[Any]) -> bool:
    """
    This function tells whether two lists of the same length hold the same objects.

    Args:
        old (list[Any]): The first list.
        new (list[Any]): The second list.

    Returns:
        bool: ``True`` when every object is the same one, not just equal.
    """
    return not any(map(operator.is_not, old, new))


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """
    This function writes ``frame`` as Parquet, without its index.

    pandas stores the frame's ``attrs`` in the file, as JSON. The retrievals
    among them go there without their times and sources
    (:func:`~wrapkit.provenance.without_times`), so the same data give the same
    bytes, and an attribute that JSON cannot hold, which would stop the write,
    is left out with a warning.

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    kept: dict[Any, Any] = {}
    lost: list[str] = []
    for name, value in frame.attrs.items():
        entry = {name: without_times(value) if name == ATTR else value}
        try:
            json.dumps(entry)
        except (TypeError, ValueError):
            lost.append(str(name))
        else:
            kept |= entry
    if lost:
        _LOGGER.warning(
            "The attributes %s of the data are not in %s: JSON cannot hold them.",
            ", ".join(lost),
            path.name,
        )
    out = frame.copy(deep=False)
    out.attrs = kept
    out.to_parquet(path, index=False)


def _write_excel(frame: pd.DataFrame, path: Path) -> None:
    """
    This function writes ``frame`` to an ``.xlsx`` sheet named ``data``, formulas kept as text.

    Times Excel cannot hold are replaced first (:func:`_excel_cells`);
    ``frame`` itself is not changed.

    openpyxl stores any string that starts with ``=`` as a formula, and so
    does xlsxwriter, which pandas would pick instead when it is installed. The
    engine is fixed to openpyxl, a dependency, and every cell it marked as a
    formula, header included, is turned back into the text it came from. The
    workbook is then rewritten with fixed timestamps (see
    :func:`_fix_zip`).

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    out = frame.copy(deep=False)
    # By position: two columns may have one name.
    for i, dtype in enumerate(frame.dtypes):
        cells = frame.iloc[:, i].tolist() if dtype.kind in "MO" else []
        fixed = _excel_cells(cells)
        if not _same(cells, fixed):
            column: Any = pd.Series(fixed, index=frame.index, dtype=object)
            out.isetitem(i, column)
    old: list[object] = list(frame.columns)
    labels = _excel_cells(old)
    if not _same(old, labels):
        out.columns = pd.Index(labels, dtype=object)
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        out.to_excel(writer, index=False, sheet_name="data")
        for row in writer.sheets["data"].iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"
    path.write_bytes(_fix_zip(buffer.getvalue()))


def _excel_cells(cells: list[object]) -> list[object]:
    """
    This function replaces the times that Excel cannot hold, in the cells of one column or in the header.

    Excel has no time zones. When all the times are of one zone they keep
    their local wall-clock time without it. When there are several zones,
    those with one become text that ends in the UTC offset. Excel has no
    dates before 1900 either: they become text, as :func:`frame_digest`
    writes them.

    Args:
        cells (list[object]): The cells.

    Returns:
        list[object]: The cells to write; one that Excel can hold is the same
        object.
    """
    zones = {
        str(cell.tzinfo)
        for cell in cells
        if isinstance(cell, dt.datetime) and not _is_missing(cell)
    }
    fixed = [
        cell
        if not isinstance(cell, dt.datetime) or cell.tzinfo is None
        else str(pd.Timestamp(cell))
        if len(zones) > 1
        else cell.replace(tzinfo=None)
        for cell in cells
    ]
    early = [isinstance(cell, dt.date) and cell.year < _EXCEL_START for cell in fixed]
    if any(early):
        texts = _column_text(fixed)
        fixed = [
            text if is_early else cell
            for cell, text, is_early in zip(fixed, texts, early, strict=True)
        ]
    return fixed


def _fix_zip(data: bytes) -> bytes:
    """
    This function rewrites a zip archive, such as an ``.xlsx`` file, so its bytes depend only on its content.

    openpyxl stamps a workbook's created and modified times with the clock
    when it saves, and zipfile stamps each member with the local time. Here
    both document times are set to 2000-01-01T00:00:00Z, and the members are
    written in sorted order (which puts ``[Content_Types].xml`` first),
    deflated, with a 1980-01-01 00:00:00 timestamp and the same attributes on
    every operating system.

    Args:
        data (bytes): The archive as openpyxl or pandas saved it.

    Returns:
        bytes: The rewritten archive.
    """
    out = BytesIO()
    with (
        zipfile.ZipFile(BytesIO(data)) as source,
        zipfile.ZipFile(out, "w") as target,
    ):
        for name in sorted(source.namelist()):
            content = source.read(name)
            if name == _XLSX_CORE:
                content = _XLSX_TIMES.sub(_XLSX_INSTANT, content)
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = _ZIP_UNIX
            info.external_attr = _ZIP_MODE
            target.writestr(info, content)
    return out.getvalue()


# The writer of each format; anything else is written as CSV.
_WRITERS: dict[str, Callable[[pd.DataFrame, Path], None]] = {
    "csv": _write_csv,
    "excel": _write_excel,
    "parquet": _write_parquet,
    "json": _write_json,
}


def frame_digest(frame: pd.DataFrame) -> str:
    r"""
    This function returns a SHA-256 hex digest of a frame's content, whatever its format, order and dtypes.

    Two builds of a dataset can be compared even when one was read back from
    CSV and the other from Parquet, or written by another pyarrow version: the
    digest ignores row order, column order and a dtype change that keeps the
    values (an integer column with a gap turns float, a date turns text, a
    column that is all missing loses its type). The index is ignored; call
    ``reset_index()`` first if it holds data.

    ``pandas.read_csv`` changes the values of some columns, and the digest
    with them. Read them back like this to get the digest of the frame that
    was written:

    - text that looks like a number or a boolean (``"01"``, ``"True"``): with
      ``dtype={"code": str}``, for a column named ``code``;
    - text that looks like a missing value (``"NA"``): also with
      ``keep_default_na=False, na_values=[""]``;
    - ``float32`` numbers, which the CSV holds in their short form (``0.1``,
      while the number is 0.10000000149011612): with the dtype ``"float32"``;
    - numbers with 16 or 17 digits, before pandas 3.1: with
      ``float_precision="round_trip"``;
    - integers above 2**53 in a column with gaps: with the dtype ``"Int64"``;
    - times in a zone, which the CSV holds with their UTC offset: through
      ``pandas.to_datetime(column, utc=True, format="ISO8601")``;
    - times without a zone that have a fraction of a second, and dates in a
      column of Python objects or Arrow timestamps, which the CSV holds as
      midnights: through ``pandas.to_datetime(column, format="ISO8601")``.

    ``Decimal`` numbers with trailing zeros and whole-day durations do not get
    their digest back from a CSV, nor lists of up to 1,000 values and mappings
    from a Parquet file. To check that a file itself is unchanged, compare its
    SHA-256 with the ``file_sha256`` of its record instead.

    The canonical form below is a stable contract; any change to it is a
    breaking change.

    1. Columns are sorted by name (``str()`` of each label).
    2. Each cell becomes text:

       - a missing value (``None``, ``NaN``, ``NaT``, ``pd.NA``) is ``""``;
       - a bool is ``"true"`` or ``"false"``;
       - an integer, or a float with an integral value, is written as an
         integer, exactly: ``110`` and ``110.0`` give ``"110"``, ``1e20``
         gives ``"100000000000000000000"`` and ``-0.0`` gives ``"0"``;
       - any other float is ``repr()`` of the Python float, its shortest
         round-trip form (``"0.1"``, ``"inf"``);
       - a timestamp with a time zone is converted to UTC and written as
         ``YYYY-MM-DD HH:MM:SS+00:00``;
       - a timestamp without a time zone is written as ``YYYY-MM-DD`` when
         every timestamp without a time zone in its column falls at
         midnight, and as ``YYYY-MM-DD HH:MM:SS`` otherwise;
       - a timestamp with a fraction of a second has it after the seconds,
         as six digits (``.ffffff``), or nine when it has nanoseconds;
       - an array of more than 1,000 values, whose ``str()`` leaves most of
         them out, is written as the list of its values, and so is any array
         in the same cell;
       - anything else, text included, is ``str()`` of the value. For a
         shorter array of numbers that has at most 8 decimals.

       The timestamp forms are those pandas' CSV writer uses for a datetime
       column, so the text read back from the CSV file gives the same digest.
    3. The header (the sorted column names) and each row are encoded as a
       JSON array of strings, ``json.dumps(cells, separators=(",", ":"))``
       (non-ASCII characters escaped), so commas, quotes or newlines inside a
       value cannot run two cells together.
    4. The rows are sorted as strings, the header line is put first, and the
       lines are joined with ``"\n"`` and hashed as UTF-8.

    A missing value and an empty string give the same text, as they do in a
    CSV file.

    Args:
        frame (pd.DataFrame): The data.

    Returns:
        str: The 64-character hex digest.

    Raises:
        ValueError: When two columns have the same name, which would make the
            column order matter.
    """
    names = [str(label) for label in frame.columns]
    if len(set(names)) != len(names):
        msg = "frame_digest needs unique column names."
        raise ValueError(msg)
    order = sorted(range(len(names)), key=names.__getitem__)
    columns = [_column_text(frame.iloc[:, i].tolist()) for i in order]
    header = _json_line([names[i] for i in order])
    rows = sorted(_json_line(list(cells)) for cells in zip(*columns, strict=True))
    text = "\n".join([header, *rows])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_line(cells: list[str]) -> str:
    """
    This function encodes one line of :func:`frame_digest`'s canonical form.

    Args:
        cells (list[str]): The cells as text.

    Returns:
        str: A compact JSON array, non-ASCII characters escaped.
    """
    return json.dumps(cells, separators=(",", ":"))


def _column_text(values: list[object]) -> list[str]:
    """
    This function renders one column's values as :func:`frame_digest`'s canonical text.

    Args:
        values (list[object]): The column's values, as ``Series.tolist()``
            gives them.

    Returns:
        list[str]: One string per value.
    """
    naive = [
        pd.Timestamp(value)
        for value in values
        if isinstance(value, dt.datetime)
        and not _is_missing(value)
        and value.tzinfo is None
    ]
    dates_only = all(stamp == stamp.normalize() for stamp in naive)
    return [_cell_text(value, dates_only=dates_only) for value in values]


def _is_missing(value: object) -> bool:
    """
    This function tells whether a value is missing (``None``, ``NaN``, ``NaT`` or ``pd.NA``).

    Args:
        value (object): A cell.

    Returns:
        bool: ``True`` for a missing scalar; a list or other container is not
        missing.
    """
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _cell_text(value: object, *, dates_only: bool) -> str:
    """
    This function renders one cell as :func:`frame_digest`'s canonical text.

    Args:
        value (object): The cell.
        dates_only (bool): Whether the column's timezone-naive timestamps all
            fall at midnight, so they are written as dates.

    Returns:
        str: The cell's text.
    """
    if _is_missing(value):
        text = ""
    elif pd.api.types.is_bool(value):
        text = "true" if value else "false"
    elif pd.api.types.is_integer(value):
        text = str(int(value))
    elif pd.api.types.is_float(value):
        number = float(value)
        integral = math.isfinite(number) and number.is_integer()
        text = str(int(number)) if integral else repr(number)
    elif isinstance(value, dt.datetime):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            text = str(stamp.tz_convert("UTC"))
        elif dates_only:
            text = stamp.date().isoformat()
        else:
            text = str(stamp)
    else:
        text = str(_as_lists(value) if _has_long_array(value) else value)
    return text


def _has_long_array(value: object) -> bool:
    """
    This function tells whether a cell is, or holds, an array whose text numpy shortens.

    Args:
        value (object): The cell.

    Returns:
        bool: ``True`` for an array of more than 1,000 values, also inside a
        list, tuple, mapping or other array.
    """
    if isinstance(value, dict):
        return any(map(_has_long_array, value.values()))
    if isinstance(value, _NDARRAY):
        if value.size > _SHORTENED:
            return True
        return value.dtype == object and any(map(_has_long_array, value.flat))
    return isinstance(value, (list, tuple)) and any(map(_has_long_array, value))


def _as_lists(value: object) -> object:
    """
    This function turns the arrays in a cell into lists.

    Args:
        value (object): The cell.

    Returns:
        object: ``value`` with a list for each array, also inside a list,
        tuple or mapping.
    """
    if isinstance(value, dict):
        return {key: _as_lists(part) for key, part in value.items()}
    if isinstance(value, _NDARRAY):
        return _as_lists(value.tolist())
    if isinstance(value, (list, tuple)):
        parts = map(_as_lists, value)
        return tuple(parts) if isinstance(value, tuple) else list(parts)
    return value
