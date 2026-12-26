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

Text that starts with ``=`` is written to Excel as text, never as a formula:
the data comes from third-party APIs, and a formula such as ``=HYPERLINK(...)``
or ``=WEBSERVICE(...)`` in a cell could send the sheet's contents elsewhere
when the file is opened.

A CSV file holds the text as the API sent it, but a spreadsheet that opens
the file runs a cell starting with ``=``, ``+``, ``-``, ``@``, a tab or a
carriage return as a formula. :func:`write_frame` logs a warning on the
``wrapkit.io`` logger naming the columns that hold such text (numbers such as
``-1.5`` aside). With ``formula_guard=True`` it writes those cells with a
leading ``'``, which spreadsheets show as text; the file then no longer holds
the data exactly as sent, so keep the guard for files meant to be opened in a
spreadsheet, not for a dataset checked by its hash or read back by code.

The same frame written twice gives the same bytes, so a replication package
can check a dataset by its hash:

- CSV is UTF-8 with ``"\n"`` line endings on every operating system. A
  ``.gz`` name is gzip-compressed with a zero timestamp in the gzip header.
- JSON is UTF-8, non-ASCII text escaped, with ``"\n"`` line endings.
- Excel gets fixed document times (created and modified at
  2000-01-01T00:00:00Z) and zip members stamped 1980-01-01 00:00:00, in
  sorted order. The bytes depend on the openpyxl version and on the zlib
  Python was built with, which does the compression.
- Parquet is byte-identical for one pyarrow version. The file records that
  version (``created_by``) and the pandas version (in its schema metadata),
  so a newer pyarrow or pandas can change the bytes but not the data.

Where the bytes can differ, :func:`frame_digest` compares content instead:
it hashes a canonical text form that is the same for a frame and its CSV or
Parquet round trip. After a JSON round trip of text, integers, ``float64``
numbers and times it is the same once the times, which JSON holds as text, are
parsed again.

Every write is atomic: the file is written in a temporary folder next to the
destination and moved into place, so an interrupted run leaves the previous
file (or none), never a half-written one.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For recognising timestamps in frame_digest
import hashlib  # For the SHA-256 of frame_digest
import json  # For encoding each line of frame_digest's canonical form
import logging  # For the warning about formula-like text in a CSV
import math  # For the finite and integral float checks
import operator  # For comparing lists by the objects they hold
import re  # For fixing the times in the .xlsx core properties
import secrets  # For the mark around numbers in JSON that need all their digits
import shutil  # For removing the temporary folder of an atomic write
import tempfile  # For the temporary folder next to the destination
import zipfile  # For rewriting the .xlsx archive with fixed timestamps
from decimal import Decimal  # For the decimal numbers pandas 2 writes as floats
from io import BytesIO  # For the in-memory .xlsx before it is rewritten
from pathlib import Path  # For the destination path and its suffix
from typing import TYPE_CHECKING, Any, Literal  # For the format and option types

import pandas as pd  # For the DataFrame, its writers and value checks

from wrapkit.provenance import (
    retrievals_of,  # For the records attached to a frame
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
# =, +, -, @, tab or carriage return (OWASP's list for CSV injection).
_FORMULA_START = re.compile(r"[=+\-@\t\r]")
# Leading-sign text that is only a number, or only dashes (a common "no
# value" marker), which a spreadsheet does not run as a formula.
_HARMLESS = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|-+")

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

    Args:
        path (str | Path): The destination.

    Returns:
        FrameFormat: ``excel`` for ``.xlsx``/``.xls``, ``parquet`` for
        ``.parquet``, ``json`` for ``.json``, otherwise ``csv``. A ``.xls``
        name is still refused when written (see :func:`write_frame`).
    """
    suffix = Path(path).suffix.lower()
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
            file only.
        formula_guard (bool): For CSV output, write text a spreadsheet would
            run as a formula (it starts with ``=``, ``+``, ``-``, ``@``, a tab
            or a carriage return, and is not a number) with a leading ``'``,
            headers included. Without it such text is written as is and a
            warning names its columns. Other formats are not affected. The
            provenance record's :func:`frame_digest` is that of ``frame``,
            not of the guarded file.

    Returns:
        Path: The path written.

    Raises:
        ValueError: For Excel output to a ``.xls`` name. The file would be
            written as ``.xlsx`` (the only Excel format openpyxl writes), and
            Excel warns about such a file when it is opened. With ``record``,
            also for a frame with duplicate column names (see
            :func:`frame_digest`); nothing is written then.
        OSError: If ``path``'s folder does not exist, with the message pandas
            gives for it: ``Cannot save file into a non-existent directory:
            '<folder>'``.
    """
    path = Path(path)
    kind = fmt or frame_format(path)
    if kind == "excel" and path.suffix.lower() == ".xls":
        msg = (
            f"Cannot write {path.name}: Excel output is written in the .xlsx "
            "format; use a .xlsx file name."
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
    folder = Path(tempfile.mkdtemp(prefix=".wrapkit-", dir=path.parent))
    try:
        # The temporary file has the destination's own name, so pandas infers
        # the same compression and a gzip header names the same file.
        target = folder / path.name
        writer(out, target)
        target.replace(path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if retrievals is not None:
        write_record(
            path,
            retrievals,
            data_sha256=digest,
            rows=len(frame),
            columns={str(name): str(dtype) for name, dtype in frame.dtypes.items()},
        )
    return path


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
        for a ``.gz`` name, otherwise ``"infer"``.
    """
    if path.suffix.lower() == ".gz":
        return {"method": "gzip", "mtime": 0}
    return "infer"


def _is_formula(value: object) -> bool:
    """
    This function tells whether a cell is text a spreadsheet would run as a formula.

    Args:
        value (object): The cell.

    Returns:
        bool: ``True`` for a string that starts with ``=``, ``+``, ``-``,
        ``@``, a tab or a carriage return and is neither a number nor only
        dashes.
    """
    return (
        isinstance(value, str)
        and _FORMULA_START.match(value) is not None
        and _HARMLESS.fullmatch(value) is None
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
    texts = [
        i
        for i, dtype in enumerate(frame.dtypes)
        if pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.StringDtype)
    ]
    flagged = [
        str(col)
        for i, col in enumerate(frame.columns)
        # any() over the cells: Series.any() refuses the text column that map()
        # returns for a column without rows.
        if _is_formula(col)
        or (i in texts and any(_is_formula(cell) for cell in frame.iloc[:, i]))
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
    out = frame.copy()
    for i in texts:
        out.iloc[:, i] = out.iloc[:, i].map(lambda v: f"'{v}" if _is_formula(v) else v)
    out.columns = [f"'{c}" if _is_formula(c) else c for c in out.columns]
    return out


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    r"""
    This function writes ``frame`` as UTF-8 CSV with ``"\n"`` line endings, without its index.

    pandas would otherwise end lines with the operating system's separator,
    ``"\r\n"`` on Windows.

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    frame.to_csv(
        path,
        index=False,
        lineterminator="\n",
        encoding="utf-8",
        compression=_compression(path),
    )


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
    else:
        return _exact_time(value)
    old = list(parts.values()) if isinstance(parts, dict) else parts
    new = [_exact_value(part, mark) for part in old]
    if _same(old, new):
        return value
    return dict(zip(parts, new, strict=True)) if isinstance(parts, dict) else new


def _exact_time(value: object) -> object:
    """
    This function turns a time finer than a millisecond into ISO text, in the form pandas gives times in JSON.

    Args:
        value (object): A cell or a column label.

    Returns:
        object: The text, with six digits after the seconds, or nine when the
        time has nanoseconds; a time with a zone is in UTC and ends in ``Z``.
        ``value`` itself when it is not such a time.
    """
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

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    frame.to_parquet(path, index=False)


def _write_excel(frame: pd.DataFrame, path: Path) -> None:
    """
    This function writes ``frame`` to an ``.xlsx`` sheet named ``data``, formulas kept as text.

    Time zones are dropped first (each column keeps its local wall-clock
    time), as Excel has none; ``frame`` itself is not changed.

    openpyxl stores any string that starts with ``=`` as a formula, and so
    does xlsxwriter, which pandas would pick instead when it is installed. The
    engine is fixed to openpyxl, a dependency, and every cell it marked as a
    formula, header included, is turned back into the text it came from. The
    workbook is then rewritten with fixed timestamps (see
    :func:`_fix_xlsx_timestamps`).

    Args:
        frame (pd.DataFrame): The data.
        path (Path): The destination.
    """
    out = frame.copy()
    for col in out.columns:
        if getattr(out[col].dtype, "tz", None) is not None:
            out[col] = out[col].dt.tz_localize(None)
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        out.to_excel(writer, index=False, sheet_name="data")
        for row in writer.sheets["data"].iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"
    path.write_bytes(_fix_xlsx_timestamps(buffer.getvalue()))


def _fix_xlsx_timestamps(data: bytes) -> bytes:
    """
    This function rewrites an ``.xlsx`` archive so its bytes depend only on its content.

    openpyxl stamps the document's created and modified times with the clock
    when it saves, and zipfile stamps each member with the local time. Here
    both document times are set to 2000-01-01T00:00:00Z, and the members are
    written in sorted order (which puts ``[Content_Types].xml`` first),
    deflated, with a 1980-01-01 00:00:00 timestamp and the same attributes on
    every operating system.

    Args:
        data (bytes): The workbook as openpyxl saved it.

    Returns:
        bytes: The rewritten workbook.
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
    digest ignores row order, column order and the dtype changes a CSV round
    trip causes (an integer column with a gap turns float, a date turns
    text). The index is ignored; call ``reset_index()`` first if it holds
    data.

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
       - anything else, text included, is ``str()`` of the value.

       The timestamp forms are those pandas' CSV writer uses for a datetime
       column, so the text read back from the CSV file gives the same
       digest; fractions of a second are the exception, as pandas pads them
       to one width across a column.
    3. The header (the sorted column names) and each row are encoded as a
       JSON array of strings, ``json.dumps(cells, separators=(",", ":"))``
       (non-ASCII characters escaped), so commas, quotes or newlines inside a
       value cannot run two cells together.
    4. The rows are sorted as strings, the header line is put first, and the
       lines are joined with ``"\n"`` and hashed as UTF-8.

    A missing value and an empty string give the same text, as they do in a
    CSV file. Text codes that look like numbers (``"01"``) are read back from
    a CSV file as numbers unless the reader keeps them as text
    (``dtype=str``), and then give a different digest.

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
        text = str(value)
    return text
