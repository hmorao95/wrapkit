"""
This module handles incremental updates of a long extract: it finds new or revised rows and upserts them.

Each wrapper's ``new_observations`` and ``update_csv`` reduce to three steps:
read what is already stored (:func:`read_existing`), pick the fresh rows that
are new or revised (:func:`select_new`), and merge them in
(:func:`upsert`).

A CSV changes how a value is spelled, so all of them decide in one way
whether a stored and a fetched value are the same:

- Missing: ``None``, ``NaN``, ``NaT``, ``<NA>`` and empty text are one value.
- Dates: in a column named in ``date_cols``, or one that either table holds as
  datetimes while the other can be read as such, two values are the same when
  they are the same instant. Times without a zone count as UTC.
- Numbers: in a column where either table holds a number, ``110``, ``110.0``
  and their text are the same. Whole numbers are compared digit by digit, and
  as floats when either table holds them as floats, which cannot tell every
  whole number above 2**53 apart. ``float32`` values are compared as
  ``float32``. Text that is no number (``":"``, ``"01"``) is itself; in the
  ``number_cols`` of :func:`update_frame`, ``"01"`` is a number too.
- True and false are the same as their text, and not as ``1`` and ``0``.
- Text: in a column where neither table holds a number, two values are the
  same when they are spelled the same: a stored ``"12"`` and a new ``"12.0"``
  are two codes. A stored ``"12.0"`` or ``"2.5"`` is also the same as a new
  ``"12"`` or ``"2.50"``: pandas writes a number that way, and a column of
  numbers is often fetched as text once one cell holds a marker.

Key columns follow the same rule, but whole numbers are never compared as
floats there, so two long ids stay two keys, and text such as ``"1.10"`` or
``"1e5"`` is a code even next to numbers.

By default a revised value replaces the stored one. For research that needs
the data as it was known at the time (real-time or vintage datasets: GDP,
trade or price series that statistics offices revise after publication),
``upsert(..., revisions="keep")`` keeps every value ever fetched, each row
stamped with the ``vintage`` (the time it was fetched) at which it first
appeared. Successive updates of one CSV then build a vintage dataset even for
a source that publishes none. :func:`as_of` rebuilds the data as known at a
given time, and :func:`revision_report` lists each revision with its previous
value and the change. It has stored rows only, so two spellings of one number
are the same to it in every column, also ``"12"`` and ``"12.0"`` in one of
text. Vintages a provider publishes (ALFRED's real-time periods, an SDMX
query's history) are merged in with :func:`import_vintages`.

:func:`update_frame` is the whole update of a CSV that every wrapper's
``update_csv`` performs: read, check the columns, merge, write with
reproducible bytes, and log the run. :func:`lookback_start` and
:func:`last_date` give the date to re-fetch from.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For telling a date vintage from a time
import difflib  # For finding the column a misspelt name stands for
import hashlib  # For the file hash in the run log
import json  # For the run log's lines
import logging  # For warnings about the provenance record and the run log
import os  # For the last byte of the run log
import re  # For the text of dates, vintages and look-back windows
from bisect import bisect_left  # For the start of a day that has no midnight
from dataclasses import dataclass  # For UpdateResult
from decimal import Decimal  # For writing out numbers with an exponent
from pathlib import Path  # For the CSV path of a prior extract
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
)  # For the type-only imports, the revisions mode and loose values
from zoneinfo import ZoneInfo  # For the days of a time zone

import pandas as pd  # For the frames, the CSV reader and date parsing

from wrapkit.io import (
    frame_digest,
    frame_format,
    write_frame,
)  # For writing the updated file and describing it in its record
from wrapkit.provenance import (
    read_record,
    record_matches,
    retrievals_of,
    write_record,
)  # For the requests behind the stored rows

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence  # For type hints of column lists

    from wrapkit.provenance import Retrieval  # For the record option's type

__all__ = [
    "VINTAGE",
    "SchemaChangeError",
    "UpdateResult",
    "Vintage",
    "as_of",
    "import_vintages",
    "key_strings",
    "last_date",
    "lookback_start",
    "read_existing",
    "read_update_log",
    "revision_report",
    "select_new",
    "update_frame",
    "upsert",
]

_LOGGER = logging.getLogger("wrapkit.incremental")

#: The default name of the column that stamps each kept row with its vintage.
VINTAGE = "vintage"

#: A vintage or cut-off: a time, or a date (``datetime.date`` or
#: ``"YYYY-MM-DD"``) for a whole day. A number, a year or a month is refused.
type Vintage = str | dt.date | pd.Timestamp

# How a vintage time is written: ISO 8601 in UTC, to the second.
_VINTAGE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# Text that names a day: "2024-05-31", "20240531", "31 May 2024" or
# "May 31, 2024", after a weekday or not (HTTP dates have one). A year, a month
# or "05/06/2024" does not.
_DAY = (
    r"(?:\d{4}([-/.])\d{1,2}\1\d{1,2}|\d{8}|(?:[a-z]{3,9},? )?"
    r"(?:\d{1,2}[ -][a-z]{3,9}|[a-z]{3,9} \d{1,2},?)[ -]\d{4})"
)
_DATE_ONLY = re.compile(_DAY, re.IGNORECASE)

# Such a day followed by a time, with its offset from UTC or without.
_DAY_AND_TIME = re.compile(
    _DAY
    + r"[T ]\d[\d:.]*(?: ?[ap]m)?(?: ?(?:Z|UTC|GMT|[+-]\d{2}(?::?\d{2})?))?|\d{14}",
    re.IGNORECASE,
)

# The offset a time ends with: "Z", "+01", "+0100", "+01:00" or, for a local
# time from before standard time, "+00:09:21".
_OFFSET = r"\d[T ]\d.*?(Z|[+-]\d{2}(?::?\d{2}){0,2})$"

# A date in a year before 1000 as pandas 2 writes it: "900-01-01".
_SHORT_YEAR = re.compile(r"^\d{3}(?=-\d{2}-\d{2})")

# A time's fraction past the microseconds.
_PAST_MICROSECONDS = re.compile(r"(\.\d{6})\d+")

# The column next to the vintage saying how it was obtained.
_KIND_SUFFIX = "_kind"
_KINDS = ("backfilled", "fetched", "published")

# The run log next to a data file, and its columns.
_LOG_SUFFIX = ".updates.jsonl"
_LOG_COLUMNS = (
    "time",
    "file",
    "revisions",
    "vintage",
    "created",
    "written",
    "new",
    "revised",
    "rows",
    "sha256",
)

# A look-back window: a count and an optional unit (days by default).
_LOOKBACK = re.compile(r"(\d+)\s*([dDwWmMqQyY])?")

# A whole number spelled as a decimal ("110.0", "-3.00"); group 1 is "110".
# The sign of "-0.0" is left out: it equals 0.
_WHOLE_DECIMAL = r"^(?:-(?=0\.))?([+-]?\d+)\.0+$"

# A whole number of 10**16 or more as pandas spells a float ("2.0892376e+16").
_LARGE_FLOAT = r"-?\d(?:\.\d+)?e\+\d{2,}"

# Text that reads as a number. A leading zero or plus sign makes it a code.
_NUMBER = r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:e[+-]?\d+)?"

# Every whole number up to this one has a float of its own.
_FLOAT_EXACT = 2**53

# The largest float32.
_FLOAT32_MAX = 3.4028234663852886e38


def key_strings(
    frame: pd.DataFrame,
    key_cols: Sequence[str],
    *,
    date_cols: Iterable[str] = ("date",),
    text_cols: Iterable[str] = (),
) -> pd.DataFrame:
    """
    This function renders a frame's key columns as comparable strings.

    Date columns are normalised to one ISO format first, in UTC when they carry
    a time zone (so the two 02:00 hours of a DST change stay apart) and with
    any fraction of a second kept; missing values become ``""``. A whole
    number spelled as a decimal (``"110.0"``, ``"2.2e+16"``) is written as an
    integer (``"110"``, ``"22000000000000000"``): pandas spells a number by its
    column's dtype, and a key column turns float when a fetch has a gap in it,
    so the same key would otherwise read ``110`` in one run and ``110.0`` in
    the next (or in the stored CSV). Codes that pandas does not write for a
    number, such as ``"01"`` or ``"1e5"``, are kept.

    In a classification whose codes have decimals, ``"12"`` and ``"12.0"`` are
    two codes. Name such columns in ``text_cols``. The other functions of this
    module find them by themselves: a key column is text when neither the
    fresh nor the stored rows hold a number in it.

    Args:
        frame (pd.DataFrame): A fetched or stored frame.
        key_cols (Sequence[str]): The identifying columns.
        date_cols (Iterable[str]): Key columns holding dates.
        text_cols (Iterable[str]): Key columns of text codes, kept exactly as
            they are spelled.

    Returns:
        pd.DataFrame: The key columns as plain strings, same index as ``frame``.
    """
    dates = set(date_cols)
    exact = dates.union(text_cols)
    columns: dict[str, pd.Series] = {}
    for col in key_cols:
        series = frame[col]
        if col in dates:
            series = _date_text(series)
        text = series.astype("string").fillna("")
        if col not in exact:
            text = text.str.replace(_WHOLE_DECIMAL, r"\1", regex=True)
            large = text.str.fullmatch(_LARGE_FLOAT)
            if large.any():
                digits = [
                    format(Decimal(key), "f") if is_large else key
                    for key, is_large in zip(text, large, strict=True)
                ]
                text = pd.Series(digits, index=text.index, dtype="string")
        columns[col] = text.astype(str)
    # Built in one go: adding many columns one by one fragments the frame.
    return pd.DataFrame(columns, index=frame.index)


def _holds_numbers(series: pd.Series) -> bool:
    """
    This function tells whether a column holds a number, alone or among text.

    Args:
        series (pd.Series): A column.

    Returns:
        bool: False when every value is text or missing.
    """
    values = series.dropna()
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.cat.remove_unused_categories().cat.categories.to_series()
    return not values.empty and pd.api.types.infer_dtype(values) != "string"


def _text_keys(key_cols: Iterable[str], *frames: pd.DataFrame) -> list[str]:
    """
    This function lists the key columns that hold text codes, to be compared as spelled.

    A number read back from a CSV is text too, so all the frames compared
    must be given: the column is one of numbers if any of them says so.

    Args:
        key_cols (Iterable[str]): The identifying columns.
        *frames (pd.DataFrame): The frames whose keys are compared.

    Returns:
        list[str]: The columns in which no frame holds a number.
    """
    return [
        col
        for col in key_cols
        if not any(col in frame and _holds_numbers(frame[col]) for frame in frames)
    ]


def _date_cols(
    date_cols: Iterable[str],
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    vintage_col: str | None = None,
) -> tuple[str, ...]:
    """
    This function lists the columns that hold dates: the ones named and the ones found.

    pandas writes a datetime column as ``2024-03-10`` or as ``2024-03-10
    00:00:00``, depending on the other rows, so a date compared as text would
    differ from itself. A column is found when one frame holds it as
    datetimes and the other as dates too, or as text that reads as dates; both
    must have a time zone or both have none.

    Args:
        date_cols (Iterable[str]): The columns the caller named.
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The fresh rows.
        vintage_col (str | None): The column of kept vintages, which holds
            text and is not looked at; ``None`` when no vintages are kept.

    Returns:
        tuple[str, ...]: The columns named, then the ones found.
    """
    dates = dict.fromkeys(date_cols)
    kept = _vintage_cols(vintage_col)
    if not (stored.columns.is_unique and fresh.columns.is_unique):
        return tuple(dates)
    for frame, other in ((fresh, stored), (stored, fresh)):
        for col, dtype in frame.dtypes.items():
            name = cast("str", col)
            if (
                name in kept
                or name in dates
                or not pd.api.types.is_datetime64_any_dtype(dtype)
            ):
                continue
            if name not in other.columns or _reads_as_dates(
                other[name], zoned=isinstance(dtype, pd.DatetimeTZDtype)
            ):
                dates[name] = None
    return tuple(dates)


def _reads_as_dates(values: pd.Series, *, zoned: bool) -> bool:
    """
    This function tells whether every value of a column is a date, or ISO text of one.

    Args:
        values (pd.Series): The column; one without values counts as dates.
        zoned (bool): Whether the dates must have a time zone, or have none.

    Returns:
        bool: False when a value is neither, or its time zone is not as asked.
    """
    held = values.dropna()
    if pd.api.types.is_datetime64_any_dtype(held.dtype):
        return isinstance(held.dtype, pd.DatetimeTZDtype) == zoned
    if not all(isinstance(value, str | dt.date) for value in held):
        return False
    offsets = held.astype("string").str.extract(_OFFSET, expand=False)
    if (offsets.notna() != zoned).any():
        return False
    try:
        _read_dates(held, utc=True)
    except (ValueError, TypeError, OverflowError):
        return False
    return True


def _is_float32(values: pd.Series) -> bool:
    """
    This function tells whether a column holds ``float32`` numbers (numpy's or pandas' own type).

    Args:
        values (pd.Series): The column.

    Returns:
        bool: True for a ``float32`` or ``Float32`` column.
    """
    return str(values.dtype).lower() == "float32"


def _to_float32(numbers: pd.Series) -> pd.Series:
    """
    This function rounds numbers to ``float32``.

    Args:
        numbers (pd.Series): A ``float64`` column.

    Returns:
        pd.Series: The ``float32`` column, missing where a number is too large.
    """
    return numbers.where(numbers.abs() <= _FLOAT32_MAX).astype("float32")


def _shared_keys(
    key_cols: Sequence[str], dates: tuple[str, ...], *frames: pd.DataFrame
) -> list[pd.DataFrame]:
    """
    This function renders the keys of several frames so that one key reads the same in all of them.

    Args:
        key_cols (Sequence[str]): The identifying columns.
        dates (tuple[str, ...]): Columns holding dates.
        *frames (pd.DataFrame): The frames whose keys are compared.

    Returns:
        list[pd.DataFrame]: Each frame's keys as strings (:func:`key_strings`),
        with its index.
    """
    exact = _text_keys(key_cols, *frames)
    spelled = [
        key_strings(frame, key_cols, date_cols=dates, text_cols=exact)
        for frame in frames
    ]
    for col in key_cols:
        if any(_is_float32(frame[col]) for frame in frames):
            for keys in spelled:
                keys[col] = _as_float32_text(keys[col])
    return spelled


def _as_float32_text(text: pd.Series) -> pd.Series:
    """
    This function spells numbers the way a ``float32`` column spells them.

    A ``float32`` 0.3 stored as ``float64`` reads ``0.30000001192092896``.

    Args:
        text (pd.Series): Keys as :func:`key_strings` gives them.

    Returns:
        pd.Series: The same text, but ``"0.3"`` for ``"0.30000001192092896"``.
        A number ``float32`` cannot hold exactly is kept, so no two keys of
        one ``float64`` column are joined unless they are the same ``float32``.
    """
    numbers = text.where(text.str.fullmatch(_NUMBER)).astype("float64")
    rounded = _to_float32(numbers)
    short = key_strings(rounded.to_frame("key"), ["key"], date_cols=())["key"]
    return text.mask(rounded.astype("float64") == numbers, short)


def _same_values(
    now: pd.Series, then: pd.Series, *, is_date: bool, is_text: bool
) -> pd.Series:
    """
    This function compares fetched values with stored ones by the rule in the module docstring.

    Args:
        now (pd.Series): The fetched values.
        then (pd.Series): The stored values, one for each of ``now`` and with
            the same index.
        is_date (bool): Whether the column holds dates.
        is_text (bool): Whether the column holds text and no number.

    Returns:
        pd.Series: True where the two are the same.
    """
    single = _is_float32(now) or _is_float32(then)
    if all(
        pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s)
        for s in (now, then)
    ):
        # pandas compares whole numbers with floats as floats.
        equal = (now == then).astype("boolean").fillna(value=False).astype(bool)
        if single:
            one, two = (_to_float32(s.astype("float64")) for s in (now, then))
            equal |= one == two
        return equal | (now.isna() & then.isna())
    dates = ["v"] if is_date else []
    exact = ["v"] if is_text else []
    one, two = (
        key_strings(s.to_frame("v"), ["v"], date_cols=dates, text_cols=exact)["v"]
        for s in (now, then)
    )
    same = one == two
    if is_date or same.all():
        return same
    # What is left may be one number spelled in two ways, such as "2.50" and 2.5.
    rest = ~same & one.str.fullmatch(_NUMBER) & two.str.fullmatch(_NUMBER)
    one, two = one[rest], two[rest]
    if is_text:
        written = one.astype("float64").map(repr)  # as pandas writes the number
        return same | (written == two).reindex(same.index, fill_value=False)
    whole = one.str.fullmatch(r"-?\d+") & two.str.fullmatch(r"-?\d+")
    rounded = _float_cells(now[rest]) | _float_cells(then[rest])
    one, two = one.astype("float64"), two.astype("float64")
    close = one == two
    if single:
        close |= _to_float32(one) == _to_float32(two)
    close &= rounded | ~whole
    return same | close.reindex(same.index, fill_value=False)


def _float_cells(values: pd.Series) -> pd.Series:
    """
    This function marks the cells of a column that are held as floats.

    Args:
        values (pd.Series): The column.

    Returns:
        pd.Series: A boolean mask, same index.
    """
    if pd.api.types.is_float_dtype(values.dtype):
        return pd.Series(data=True, index=values.index)
    cells = [isinstance(value, float) for value in values]
    return pd.Series(cells, index=values.index, dtype=bool)


def _check_value_cols(
    value_cols: Sequence[str], key_cols: Sequence[str], *frames: pd.DataFrame
) -> None:
    """
    This function refuses ``value_cols`` that would leave revisions unseen because a name is misspelt.

    A name that no frame has is accepted when it may be an optional column,
    such as a flag that a source sends only when some value has one.

    Args:
        value_cols (Sequence[str]): The columns whose change makes a revision.
        key_cols (Sequence[str]): The identifying columns.
        *frames (pd.DataFrame): The stored and the fresh rows.

    Raises:
        ValueError: If no frame has any of the columns, or if a missing name is
            close to a column that is neither a key nor among ``value_cols``.
    """
    columns = list(dict.fromkeys(col for frame in frames for col in frame.columns))
    unknown = [col for col in value_cols if col not in columns]
    others = [
        str(col).casefold()
        for col in columns
        if col not in value_cols and col not in key_cols
    ]
    if unknown and (
        len(unknown) == len(value_cols)
        or any(
            difflib.get_close_matches(str(col).casefold(), others, n=1, cutoff=0.8)
            for col in unknown
        )
    ):
        msg = (
            f"value_cols names {unknown}, but the table has the columns "
            f"{columns}: a change there would never be seen. Correct the name, "
            "or leave it out while the source does not send that column."
        )
        raise ValueError(msg)


def _with_columns(
    frame: pd.DataFrame, columns: Iterable[str], other: pd.DataFrame
) -> pd.DataFrame:
    """
    This function adds the ``columns`` that only the other frame has, without values.

    Args:
        frame (pd.DataFrame): Stored or fresh rows.
        columns (Iterable[str]): The columns needed.
        other (pd.DataFrame): The rows ``frame`` is compared with.

    Returns:
        pd.DataFrame: ``frame`` itself when it lacks none of them. A column
        neither frame has is not added.
    """
    lacking = [c for c in columns if c not in frame.columns and c in other.columns]
    return frame.reindex(columns=[*frame.columns, *lacking]) if lacking else frame


def _stacked(stored: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    """
    This function puts rows below the stored ones without changing a value.

    ``pd.concat`` alone gives a column one dtype for both: a ``float32`` 0.3
    turns into 0.30000001192092896, and whole numbers above 2**53 are rounded
    when the other rows hold floats or a gap. pandas 2 also warns about a
    column without values.

    Args:
        stored (pd.DataFrame): The stored rows.
        added (pd.DataFrame): The rows to add.

    Returns:
        pd.DataFrame: All the rows with a fresh index, with ``stored``'s
        columns first.
    """
    if stored.empty or added.empty:
        rows, other = (added, stored) if stored.empty else (stored, added)
        rows = rows.reset_index(drop=True)
        if rows.columns.equals(other.columns):
            return rows
        return rows.reindex(columns=list(dict.fromkeys([*stored, *added])))
    if stored.columns.is_unique and added.columns.is_unique:
        stored, added = stored.copy(deep=False), added.copy(deep=False)
        for col in stored.columns.intersection(added.columns):
            if stored[col].dtype != added[col].dtype:
                stored[col], added[col] = _alike(stored[col], added[col])
        for frame, other in ((stored, added), (added, stored)):
            for col in frame.columns.difference(other.columns, sort=False):
                if _exceeds_floats(frame[col]):
                    frame[col] = frame[col].astype(object)
    return pd.concat([stored, added], ignore_index=True)


def _alike(one: pd.Series, two: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    This function converts two parts of a column so that joining them changes no value.

    Args:
        one (pd.Series): The stored part.
        two (pd.Series): The added part, of another dtype.

    Returns:
        tuple[pd.Series, pd.Series]: Both parts.
    """
    if one.isna().all():
        one = _blank_as(one, two)
    elif two.isna().all():
        two = _blank_as(two, one)
    if one.dtype == two.dtype:
        return one, two
    if all(pd.api.types.is_datetime64_any_dtype(s.dtype) for s in (one, two)):
        # pandas joins two units in the finer one, and nanoseconds hold no day
        # before 1677 or after 2262.
        try:
            pd.concat([one, two])
        except pd.errors.OutOfBoundsDatetime:
            return one.dt.as_unit("us"), two.dt.as_unit("us")
        return one, two
    # Through its text, float32 0.3 is 0.3: what the source and the file say.
    one, two = (
        s.astype("string").astype("float64") if _is_float32(s) else s
        for s in (one, two)
    )
    if _exceeds_floats(one) or _exceeds_floats(two):
        return one.astype(object), two.astype(object)
    return one, two


def _blank_as(blank: pd.Series, other: pd.Series) -> pd.Series:
    """
    This function gives a column without values the dtype of the rows it joins.

    Args:
        blank (pd.Series): A column in which every value is missing.
        other (pd.Series): The same column of those rows.

    Returns:
        pd.Series: The converted column; ``blank`` when the dtype has no
        missing value.
    """
    try:
        converted = blank.astype(other.dtype)
    except (TypeError, ValueError):
        return blank
    return converted if converted.isna().all() else blank


def _exceeds_floats(values: pd.Series) -> bool:
    """
    This function tells whether a column of whole numbers holds one that a float may not.

    Args:
        values (pd.Series): The column.

    Returns:
        bool: True for an integer column with a number beyond 2**53.
    """
    if not pd.api.types.is_integer_dtype(values.dtype):
        return False
    held = values.dropna()
    return bool(((held > _FLOAT_EXACT) | (held < -_FLOAT_EXACT)).any())


def _one_spelling(
    combined: pd.DataFrame, key_cols: Sequence[str], dates: tuple[str, ...]
) -> pd.DataFrame:
    """
    This function spells a number key one way where stored text and fresh numbers meet.

    Kept vintages are later read from the CSV alone, where nothing says that
    ``"110"`` and ``"110.0"`` were numbers.

    Args:
        combined (pd.DataFrame): Stored and added rows; changed in place.
        key_cols (Sequence[str]): The identifying columns.
        dates (tuple[str, ...]): Columns holding dates, left as they are.

    Returns:
        pd.DataFrame: ``combined``.
    """
    for col in key_cols:
        values = combined[col]
        if col in dates or not pd.api.types.is_object_dtype(values):
            continue
        if _holds_numbers(values):
            text = key_strings(combined, [col], date_cols=())[col]
            combined[col] = text.astype(object).where(values.notna(), None)
    return combined


def _stamp(value: object) -> pd.Timestamp:
    """
    This function parses one date that :func:`pandas.to_datetime` could not read in its column.

    Args:
        value (object): A day nanoseconds cannot hold, a local time whose
            offset has seconds, or something that is no date.

    Returns:
        pd.Timestamp: The date in UTC, to the microsecond; a time without an
        offset counts as UTC.

    Raises:
        ValueError: If ``value`` is not an ISO 8601 date.
    """
    text = _SHORT_YEAR.sub(lambda year: year[0].zfill(4), str(value))
    offset = re.search(_OFFSET, text)
    try:
        if offset and len(offset[1]) > len("+01:00"):
            local = dt.datetime.fromisoformat(text)
            ahead = cast("dt.timedelta", local.utcoffset())
            text = str(pd.Timestamp(local.replace(tzinfo=None)) - ahead)
        # This refuses what is not ISO 8601; ``pd.Timestamp`` would guess.
        stamp = pd.to_datetime(text, format="ISO8601")
    except pd.errors.OutOfBoundsDatetime:
        stamp = pd.Timestamp(_PAST_MICROSECONDS.sub(r"\1", text))
    except ValueError as exc:
        msg = f"Time data {value} is not ISO8601 format."
        raise ValueError(msg) from exc
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _leaves_calendar(time: dt.datetime) -> bool:
    """
    This function tells whether a time is in the year 0 or 10000 once it is put in UTC.

    Args:
        time (dt.datetime): The time.

    Returns:
        bool: True for a time such as ``0001-01-01T00:00:00+01:00``.
    """
    if time.tzinfo is None or time.year not in {dt.MINYEAR, dt.MAXYEAR}:
        return False
    year = pd.Timestamp(time).tz_convert("UTC").year
    return not dt.MINYEAR <= year <= dt.MAXYEAR


def _read_dates(series: pd.Series, *, utc: bool = False) -> pd.Series:
    """
    This function parses a column of dates, including those pandas cannot read together.

    Nanosecond timestamps span 1677 to 2262. pandas 2 reads every text date
    that way, and so does pandas 3 when the column also holds nanosecond
    timestamps, so an earlier or later day fails the whole column. Such a
    column is read in microseconds; any other keeps the unit pandas gives it.

    Args:
        series (pd.Series): Dates, as timestamps or ISO text.
        utc (bool): Whether to return times in UTC; naive ones count as UTC.

    Returns:
        pd.Series: The dates, missing where the date is. Without ``utc``, a
        column whose times have different offsets (local times on both sides
        of a clock change), or an offset in some rows only, is an object
        column that holds each time as it was written.
    """
    values = series.reset_index(drop=True)
    kind = pd.api.types.infer_dtype(series)
    # The timestamps of an object column; a ``datetime64`` one needs no care.
    held = list(values.dropna()) if kind == "datetime" else []
    if any(_leaves_calendar(time) for time in held):
        # pandas 2 would put such a time in 1972. Its text is read instead.
        values = values.astype("string")
    elif kind in {"datetime", "datetime64"}:
        try:
            return pd.to_datetime(series, format="ISO8601", utc=utc)
        except ValueError:
            pass  # Days nanoseconds cannot hold, or times of several zones.
    text = values.astype("string")
    offsets = text.str.extract(_OFFSET, expand=False)
    plain = offsets.isna() & text.notna()
    readable = values
    if offsets.notna().any() and plain.any():
        # pandas 2 gives a time without an offset the offset of the one before.
        timed = plain & text.str.contains(r"\d[T ]\d").fillna(value=False).astype(bool)
        readable = values.astype(object).mask(timed, text + "+00:00")
    try:
        stamps = pd.to_datetime(readable, format="ISO8601", utc=True)
    except ValueError:
        stamps = pd.to_datetime(readable, format="ISO8601", utc=True, errors="coerce")
        # A copy: pandas 2 warns about assigning to what ``.dt`` returns.
        stamps = stamps.dt.as_unit("us").copy()
        left = stamps.isna() & values.notna()
        # From ``datetime64`` values, for the same reason as above.
        read = {
            value: _stamp(value).tz_localize(None).as_unit("us").asm8
            for value in values[left].unique()
        }
        found = pd.Series([read[v] for v in values[left]], dtype="datetime64[us]")
        stamps[left] = found.dt.tz_localize("UTC").array
    zones = {str(time.tzinfo): time.tzinfo for time in held}
    if len(zones) == 1 and not utc:
        # Timestamps of one zone stay in it, in summer and in winter.
        stamps = stamps.dt.tz_convert(next(iter(zones.values())))
    elif not utc:
        stamps = _as_written(
            stamps, offsets, naive=bool((plain & stamps.notna()).any())
        )
    return stamps.set_axis(series.index)


def _as_written(stamps: pd.Series, offsets: pd.Series, *, naive: bool) -> pd.Series:
    """
    This function puts times read in UTC back at the offsets they were written with.

    Args:
        stamps (pd.Series): The times in UTC.
        offsets (pd.Series): The offset of each, as text; missing for a time
            without one. Same index.
        naive (bool): Whether any time was written without an offset.

    Returns:
        pd.Series: The times: naive when none has an offset, in that offset
        when all have the same, else an object column.
    """
    zones = {
        offset: dt.datetime.fromisoformat(f"2000-01-01T00:00{offset}").tzinfo
        for offset in offsets.dropna().unique()
    }
    zone = next(iter(zones.values()), None)
    # A naive time was read as UTC, so in UTC its clock time is as written.
    written: pd.Series = stamps.dt.tz_convert(None if naive else zone)
    if len({*zones.values()} | ({None} if naive else set())) <= 1:
        return written
    written = written.astype(object)
    for offset, zone in zones.items():
        rows = (offsets == offset).fillna(value=False).astype(bool)
        written[rows] = stamps[rows].dt.tz_convert(zone).astype(object)
    return written


def _date_text(series: pd.Series) -> pd.Series:
    """
    This function spells dates as ``YYYY-MM-DDTHH:MM:SS``, plus a fraction when there is one.

    Times with a zone (or an offset) are written in UTC: two stamps that share
    a local wall-clock time, such as the repeated hour when DST ends, are
    different instants. Naive times are written as they are.

    Args:
        series (pd.Series): Dates, as timestamps or ISO text.

    Returns:
        pd.Series: The text, missing where the date is.
    """
    stamps = _read_dates(series, utc=True)
    # Not strftime: some systems leave out the zeros of an early year, and
    # pandas 2 refuses a time that is outside the years 1 to 9999 in UTC.
    seconds = stamps.dt.tz_convert(None).to_numpy().astype("datetime64[s]").astype(str)
    text: pd.Series = pd.Series(seconds, index=stamps.index).where(stamps.notna())
    nanos = (stamps.dt.microsecond * 1000 + stamps.dt.nanosecond).fillna(0)
    if (nanos != 0).any():
        fractions = [f".{int(n):09d}".rstrip(".0") for n in nanos]  # "" for none
        text += pd.Series(fractions, index=text.index)
    return text


def select_new(
    fresh: pd.DataFrame,
    existing: pd.DataFrame,
    key_cols: list[str],
    value_cols: list[str],
    *,
    include_revisions: bool = True,
    date_cols: Iterable[str] = ("date",),
) -> pd.DataFrame:
    """
    This function returns the rows of ``fresh`` that are new (or revised) versus ``existing``.

    A fresh row is selected when its key is absent from ``existing``. With
    ``include_revisions``, rows whose key exists but whose value columns differ
    are selected too, by the rule in the module docstring, which is the one
    :func:`update_frame` uses: a CSV round trip is no revision.

    Args:
        fresh (pd.DataFrame): A freshly fetched long frame.
        existing (pd.DataFrame): The previously stored long frame.
        key_cols (list[str]): The identifying columns.
        value_cols (list[str]): The value columns compared for revisions. One
            that ``existing`` lacks is not compared.
        include_revisions (bool): Also select rows whose stored value changed.
        date_cols (Iterable[str]): Columns holding dates. Datetime columns are
            found by themselves.

    Returns:
        pd.DataFrame: The subset of ``fresh`` to add or upsert, with ``fresh``'s
        columns and a fresh index; ``fresh`` itself when nothing is stored.

    Raises:
        ValueError: If ``value_cols`` seem to be misspelt: neither frame has
            any of them, or one that is missing is close to another column's
            name. Also if a text key column of ``existing`` has codes such as
            ``110.0`` that ``fresh`` writes ``110``, as :func:`update_frame`.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by the checks below
    if existing.empty:
        return fresh
    dates = _date_cols(date_cols, existing, fresh)
    _refuse_respelled_keys(None, existing, fresh, key_cols, dates, VINTAGE)
    keys, stored_keys = _shared_keys(key_cols, dates, fresh, existing)
    last = ~stored_keys.duplicated(keep="last").to_numpy()
    rows = _matching_rows(keys, stored_keys[last])
    selected = rows < 0
    if include_revisions:
        _check_value_cols(value_cols, key_cols, fresh, existing)
        compared = [
            c for c in value_cols if c in existing.columns and c not in key_cols
        ]
        selected |= _revised(fresh, existing[last], rows, compared, dates)
    return fresh[selected.to_numpy()].reset_index(drop=True)


def _revised(
    fresh: pd.DataFrame,
    latest: pd.DataFrame,
    rows: pd.Series,
    compared: Iterable[str],
    dates: tuple[str, ...],
    number_cols: Iterable[str] = (),
) -> pd.Series:
    """
    This function marks the fresh rows whose values differ from the stored row of their key.

    Args:
        fresh (pd.DataFrame): The fresh rows.
        latest (pd.DataFrame): The stored rows, one per key; not empty.
        rows (pd.Series): For each fresh row, the position of its stored row,
            or -1 when there is none (:func:`_matching_rows`).
        compared (Iterable[str]): The columns compared. One the stored rows
            lack holds no value there yet, so any fresh value is a change.
        dates (tuple[str, ...]): Columns holding dates.
        number_cols (Iterable[str]): Columns whose text is read as numbers
            where it can be.

    Returns:
        pd.Series: A boolean mask in the order of ``fresh``, with a fresh index.
        It is false for a row without a stored one.
    """
    known = rows >= 0
    revised = pd.Series(data=False, index=known.index)
    declared = set(number_cols).difference(dates)
    for col in compared:
        now = fresh[col].reset_index(drop=True)
        then = pd.Series(pd.NA, index=known.index, dtype="string")
        if col in latest.columns:
            then = latest[col].iloc[rows].reset_index(drop=True)
        if col in declared:
            now, then = _as_numbers(now), _as_numbers(then)
        revised |= known & ~_same_values(
            now,
            then,
            is_date=col in dates,
            is_text=col not in declared and bool(_text_keys([col], fresh, latest)),
        )
    return revised


def _as_numbers(values: pd.Series) -> pd.Series:
    """
    This function reads the text in a column of numbers as :func:`update_frame` reads it from the file.

    Args:
        values (pd.Series): A column named in ``number_cols``.

    Returns:
        pd.Series: ``values`` when it holds numbers only; else its text as
        numbers, and as text where it is none.
    """
    if pd.api.types.is_numeric_dtype(values.dtype):
        return values
    text = values.astype("string").fillna("")
    return _stored_numbers(text.astype(object).where(text.ne("")), keep_text=True)


def _matching_rows(keys: pd.DataFrame, stored_keys: pd.DataFrame) -> pd.Series:
    """
    This function finds the stored row that has the key of each fresh row.

    Rows are matched by the values alone, whatever the frames' row labels and
    column names are.

    Args:
        keys (pd.DataFrame): The fresh rows' keys (:func:`key_strings`).
        stored_keys (pd.DataFrame): The stored rows' keys, each only once.

    Returns:
        pd.Series: For each fresh row, the position of the stored row, or -1
        when there is none.
    """
    names = list(range(keys.shape[1]))
    fresh, stored = (
        frame.reset_index(drop=True).set_axis(names, axis=1)
        for frame in (keys, stored_keys)
    )
    stored["row"] = range(len(stored))
    found = fresh.merge(stored, on=names, how="left")["row"]
    return found.fillna(-1).astype("int64")


def read_existing(
    existing: pd.DataFrame | str | Path,
    like: pd.DataFrame,
    value_cols: Sequence[str] = (),
    *,
    text_cols: Iterable[str] = (),
) -> pd.DataFrame:
    """
    This function normalises an "already extracted" source into a comparable frame.

    A frame is copied, so the caller's is not changed. A CSV is read as text, so
    key columns keep their exact spelling (``"01"`` stays ``"01"``); the value
    columns are then parsed back into numbers, and text there that is no number
    (a marker such as ``":"``) is read as missing; :func:`update_frame` keeps
    it. A column of whole numbers with a gap is read as floats, as pandas does,
    or as ``Int64`` when floats would round one of them. Only an empty field
    counts as missing: codes such as ``"NA"`` (Namibia) or ``"None"`` are kept
    as text, not turned into NaN as pandas does by default. A missing or empty
    (zero-byte) file counts as no prior extract.

    Args:
        existing (pd.DataFrame | str | Path): The prior extract or a CSV path.
        like (pd.DataFrame): The fresh frame; a missing or empty file gives an
            empty frame with its columns.
        value_cols (Sequence[str]): Numeric columns to parse after reading a
            CSV.
        text_cols (Iterable[str]): Columns forced to ``str`` either way (such as
            a raw ``period`` label); missing values stay missing.

    Returns:
        pd.DataFrame: A comparable copy of the prior extract.
    """
    if isinstance(existing, (str, Path)):
        path = Path(existing)
        if not path.exists() or path.stat().st_size == 0:
            return like.iloc[0:0]
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
        for col in value_cols:
            if col in frame.columns:
                frame[col] = _stored_numbers(frame[col])
        # Parsing column by column leaves one block per column; consolidate so
        # callers can add columns to a wide frame without pandas warning.
        frame = frame.copy()
    else:
        frame = existing.copy()
    for col in text_cols:
        if col in frame.columns:
            # A missing value stays missing: astype(str) alone spells it "nan"
            # on pandas < 3, a key that never matches the fresh row again.
            values = frame[col]
            frame[col] = values.astype(str).mask(values.isna())
    return frame


def _read_stored(
    path: Path,
    fresh: pd.DataFrame,
    number_cols: Iterable[str],
    text_cols: Iterable[str],
) -> pd.DataFrame:
    """
    This function reads the CSV :func:`update_frame` updates, losing nothing it has to write back.

    Args:
        path (Path): The CSV; a missing or empty one gives no rows.
        fresh (pd.DataFrame): The fresh rows. A column they name by something
            else than text, such as the year ``2023``, gets that name here
            too, as a CSV gives it back as ``"2023"``.
        number_cols (Iterable[str]): Columns parsed into numbers; text that is
            no number is kept.
        text_cols (Iterable[str]): Columns left as text.

    Returns:
        pd.DataFrame: The stored rows.
    """
    as_text = set(text_cols)
    stored = read_existing(path, fresh, text_cols=as_text)
    names = {str(c): c for c in fresh.columns if not isinstance(c, str)}
    stored = stored.rename(
        columns={text: c for text, c in names.items() if text not in fresh.columns}
    )
    if stored.empty:
        return stored
    for col in number_cols:
        if col in stored.columns and col not in as_text:
            stored[col] = _stored_numbers(stored[col], keep_text=True)
    # One block again, as in read_existing: columns may be added below.
    return stored.copy()


def _to_number(text: pd.Series) -> pd.Series:
    """
    This function parses a column read as text into numbers, exactly.

    ``pd.to_numeric`` before pandas 3.1 can land one unit in the last place off
    a full-precision float that ``to_csv`` wrote (about one value in eight), so
    an unchanged stored value would compare as a revision on every run. The
    values it parses as floats are parsed again with ``float``, which is exact;
    text that is not a number still becomes ``NaN``.

    Args:
        text (pd.Series): A column read from CSV as text.

    Returns:
        pd.Series: The parsed numbers.
    """
    numbers = pd.to_numeric(text, errors="coerce")
    if pd.api.types.is_float_dtype(numbers):
        parsed = numbers.notna()
        numbers[parsed] = text[parsed].astype("float64")
    return numbers


def _stored_numbers(text: pd.Series, *, keep_text: bool = False) -> pd.Series:
    """
    This function parses a stored column into numbers without rounding a whole one.

    A gap makes a column one of floats, which cannot hold every whole number
    above 2**53: if one would be rounded, all the whole numbers are kept as
    such. Any other column is what :func:`_to_number` gives.

    Args:
        text (pd.Series): A column read from CSV as text.
        keep_text (bool): Keep text that is not a number, in a column of
            objects, where it would become ``NaN``.

    Returns:
        pd.Series: The parsed numbers.
    """
    numbers = _to_number(text)
    if keep_text:
        # "nan" is a number that is missing, not text.
        words = numbers.isna() & text.notna() & (text.str.strip().str.lower() != "nan")
        if words.any():
            mixed = text.astype(object)
            mixed[~words] = _stored_numbers(text[~words]).astype(object)
            return mixed
    if not pd.api.types.is_float_dtype(numbers) or numbers.abs().max() < _FLOAT_EXACT:
        return numbers
    whole = text.str.fullmatch(r"\s*[+-]?\d+\s*").eq(other=True)
    exact = [int(digits) for digits in text[whole]]
    if exact == numbers[whole].tolist():
        return numbers
    held = numbers.notna()
    numbers = numbers.astype(object)
    numbers[whole] = pd.Series(exact, index=text.index[whole], dtype=object)
    return _as_int64(numbers) if whole.equals(held) else numbers


def _as_int64(numbers: pd.Series) -> pd.Series:
    """
    This function gives whole numbers with gaps pandas' own integer type.

    Args:
        numbers (pd.Series): Python integers and missing values.

    Returns:
        pd.Series: An ``Int64`` column, or ``numbers`` when one is too large.
    """
    try:
        return numbers.astype("Int64")
    except OverflowError:
        return numbers


def upsert(  # ruff: ignore[too-many-parameters] - keyword-only options
    existing: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    sort_cols: Sequence[str] | None = None,
    *,
    date_cols: Iterable[str] = ("date",),
    numeric_cols: Iterable[str] = (),
    revisions: Literal["replace", "keep"] = "replace",
    value_cols: Sequence[str] | None = None,
    vintage: Vintage | None = None,
    vintage_col: str = VINTAGE,
    tz: str = "UTC",
) -> pd.DataFrame:
    """
    This function merges ``fresh`` into ``existing``, the fresh row winning on a key clash.

    Stored history that ``fresh`` no longer covers is kept. Date columns, the
    ones named in ``date_cols`` and any other that ``fresh`` holds as
    datetimes, are unified to timestamps (stored ones are text after a CSV
    read; a column with a time zone in ``fresh`` gets that zone; times kept as
    text with different offsets from UTC keep their own), and rows are sorted
    by ``sort_cols`` compared as text, except the ``numeric_cols`` among them,
    which are compared as numbers (so ``9`` sorts before ``10``).

    With ``revisions="keep"`` nothing stored is replaced. A fresh row is
    added, with ``vintage`` in ``vintage_col``, when its key is new or when
    one of its ``value_cols`` differs from the latest stored row of the key
    (by the rule in the module docstring: a CSV round trip is no revision); an
    unchanged row adds nothing, so the frame grows only by what the source
    changed. The ``<vintage_col>_kind`` column says how each vintage was
    obtained: ``"backfilled"`` for the rows of the first fetch (history the
    source already held, known no later than then), ``"fetched"`` for rows
    added later, and ``"published"`` for provider vintages merged by
    :func:`import_vintages`. Stored rows without a vintage (an extract
    written before revisions were kept) count as older than any vintage.
    Rows are sorted by ``sort_cols``, then by vintage. A key that ``fresh``
    no longer holds keeps its rows: a deletion at the source is not
    recorded.

    Args:
        existing (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The fresh rows.
        key_cols (Sequence[str]): The identifying columns.
        sort_cols (Sequence[str] | None): Sort order; ``key_cols`` when
            ``None``.
        date_cols (Iterable[str]): Columns holding dates. Datetime columns are
            found by themselves.
        numeric_cols (Iterable[str]): Sort columns compared as numbers; values
            that are not numbers sort last.
        revisions (Literal["replace", "keep"]): ``"replace"`` (the default)
            overwrites a revised row; ``"keep"`` keeps every vintage. Rows
            stored with ``"keep"`` are refused by ``"replace"``, which would
            delete their older vintages.
        value_cols (Sequence[str] | None): With ``"keep"``, the columns whose
            change makes a revision; every column but the keys when ``None``.
            A change in any other column alone (a status flag, a label) adds
            no row, so the stored row keeps its old text there.
        vintage (Vintage | None): With ``"keep"``, when ``fresh`` was
            fetched; now when ``None``. A time is written as
            ``YYYY-MM-DDTHH:MM:SSZ`` (a naive time is taken as UTC); a date
            (``datetime.date`` or ``"YYYY-MM-DD"``) is kept as a date.
        vintage_col (str): With ``"keep"``, the column holding the vintage.
            With ``"replace"``, a column of that name is one like any other.
        tz (str): With ``"keep"``, the time zone of vintages given as dates.
            It decides which vintage is the latest when a date and a time fall
            on the same day (see :func:`as_of`).

    Returns:
        pd.DataFrame: The merged rows with a fresh index.

    Raises:
        ValueError: If ``revisions`` is neither mode, if ``vintage`` is not a
            time, if ``vintage_col`` is a key column, if ``value_cols`` seem
            to be misspelt (see :func:`select_new`), or if a stored row's
            vintage is later than ``vintage`` (the order of vintages would
            no longer be the order they were fetched in; merge provider
            vintages with :func:`import_vintages` instead). With ``"keep"``
            too, if ``fresh`` holds several vintages of one key. With
            ``"replace"``, if the stored rows are kept vintages, under
            ``vintage_col`` or another name, and the vintage is not a key
            column.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by the checks below
    _check_mode(revisions)
    named = tuple(date_cols)
    kept_col = vintage_col if revisions == "keep" else None
    dates = _date_cols(named, existing, fresh, kept_col)
    order_cols = list(key_cols if sort_cols is None else sort_cols)
    if revisions == "replace":
        _refuse_kept_vintages(existing, fresh, key_cols, vintage_col, named)
        keys = pd.concat(
            _shared_keys(
                key_cols,
                dates,
                _with_columns(existing, key_cols, fresh),
                _with_columns(fresh, key_cols, existing),
            )
        )
        combined = _stacked(existing, fresh)
        combined = combined[~keys.duplicated(keep="last").to_numpy()]
        return _sorted(combined, fresh, order_cols, dates, numeric_cols)
    _check_vintage_col(vintage_col, key_cols)
    stamp = _vintage_text(vintage)
    stored = _with_vintage_cols(existing, vintage_col)
    _check_vintage_order(stored, vintage_col, stamp, tz)
    added, _ = _changed_rows(
        stored, fresh, key_cols, dates, vintage_col, value_cols, tz=tz
    )
    added[vintage_col] = stamp
    added[vintage_col + _KIND_SUFFIX] = "backfilled" if stored.empty else "fetched"
    combined = _one_spelling(_stacked(stored, added), key_cols, dates)
    return _sorted(combined, fresh, [*order_cols, vintage_col], dates, numeric_cols)


def import_vintages(
    existing: pd.DataFrame,
    vintages: pd.DataFrame,
    key_cols: Sequence[str],
    sort_cols: Sequence[str] | None = None,
    *,
    date_cols: Iterable[str] = ("date",),
    numeric_cols: Iterable[str] = (),
    value_cols: Sequence[str] | None = None,
    vintage_col: str = VINTAGE,
) -> pd.DataFrame:
    """
    This function merges vintages a provider publishes into rows kept by ``upsert(..., revisions="keep")``.

    Sources such as ALFRED (a FRED query's ``realtime_start``) or an SDMX
    query with ``includeHistory`` return every past value with the date it
    was published. Those dates can be older than vintages already stored, so
    the rows are merged in vintage order rather than appended. A row with the
    same key and vintage as stored ones replaces them; every other stored row
    stays, also where two updates of one day were kept with a date as vintage.
    Imported rows are marked ``"published"`` in ``<vintage_col>_kind``.

    A row that repeats the previous value of its key is kept too: it says that
    the value still held on that day, which counts once an earlier vintage is
    corrected. :func:`as_of` and :func:`revision_report` read such rows
    correctly.

    Args:
        existing (pd.DataFrame): The stored rows (with or without vintages).
        vintages (pd.DataFrame): The provider's rows, with the date or time
            each was published in ``vintage_col``. A ``datetime64`` column
            without a time zone holds dates when every time in it is
            midnight, and UTC times otherwise.
        key_cols (Sequence[str]): The identifying columns, without the
            vintage.
        sort_cols (Sequence[str] | None): Sort order; ``key_cols`` when
            ``None``.
        date_cols (Iterable[str]): Columns holding dates.
        numeric_cols (Iterable[str]): Sort columns compared as numbers.
        value_cols (Sequence[str] | None): The value columns, checked for
            misspelt names (see :func:`select_new`). The result does not
            depend on them, as rows are kept whether or not a value changed.
        vintage_col (str): The column holding the vintage.

    Returns:
        pd.DataFrame: The merged rows, sorted by ``sort_cols`` then vintage,
        with a fresh index.

    Raises:
        ValueError: If ``vintage_col`` is a key column or missing from
            ``vintages``, if one of its values is missing or is not a date or
            time, if ``value_cols`` seem to be misspelt, or if a text key
            column of ``existing`` has codes such as ``110.0`` that
            ``vintages`` writes ``110``, as :func:`update_frame`.
    """
    _check_vintage_col(vintage_col, key_cols)
    if vintage_col not in vintages.columns:
        msg = f"vintages has no {vintage_col!r} column."
        raise ValueError(msg)
    if value_cols is not None:
        _check_value_cols(value_cols, key_cols, existing, vintages)
    dates = _date_cols(date_cols, existing, vintages, vintage_col)
    _refuse_respelled_keys(None, existing, vintages, key_cols, dates, vintage_col)
    order_cols = list(key_cols if sort_cols is None else sort_cols)
    kind_col = vintage_col + _KIND_SUFFIX
    stored = _with_vintage_cols(existing, vintage_col)
    imported = vintages.copy()
    imported[vintage_col] = _published_texts(imported[vintage_col])
    imported[kind_col] = "published"
    combined = _stacked(stored, imported)
    keys = pd.concat(
        _shared_keys(
            key_cols,
            dates,
            _with_columns(stored, key_cols, imported),
            _with_columns(imported, key_cols, stored),
        ),
        ignore_index=True,
    )
    replaced = _replaced_vintages(combined, keys, len(stored), vintage_col)
    kept = _one_spelling(combined[~replaced].copy(), key_cols, dates)
    return _sorted(kept, vintages, [*order_cols, vintage_col], dates, numeric_cols)


def _replaced_vintages(
    combined: pd.DataFrame, keys: pd.DataFrame, first: int, vintage_col: str
) -> pd.Series:
    """
    This function marks the rows whose key and vintage a later imported row has too.

    wrapkit up to 0.11.9 wrote the vintage of a provider's date column as
    midnight UTC. An imported date replaces such a row as well, so importing
    the vintages again corrects a table written that way.

    Args:
        combined (pd.DataFrame): The stored rows, then the imported ones.
        keys (pd.DataFrame): Their keys (:func:`key_strings`).
        first (int): The position of the first imported row.
        vintage_col (str): The vintage column.

    Returns:
        pd.Series: A boolean mask, same index.
    """
    stamps = combined[vintage_col].astype("string").fillna("")
    published = combined[vintage_col + _KIND_SUFFIX].astype("string").eq("published")
    days = stamps.str.removesuffix("T00:00:00Z")
    days = stamps.where(~published.fillna(value=False), days)
    # The vintage column is no key, so its name is free among the keys.
    stamped = keys.assign(**{vintage_col: stamps})
    dated = keys.assign(**{vintage_col: days})
    given = stamped[first:]
    repeated = given.duplicated(keep="last")
    given = given[~repeated.to_numpy()]
    replaced = (_matching_rows(stamped, given) >= 0) | (
        _matching_rows(dated, given) >= 0
    )
    replaced[first:] = repeated.to_numpy()
    return replaced


def _check_mode(revisions: str) -> None:
    """
    This function refuses a ``revisions`` option that is neither mode.

    Args:
        revisions (str): The option.

    Raises:
        ValueError: If it is neither ``"replace"`` nor ``"keep"``.
    """
    if revisions not in {"replace", "keep"}:
        msg = f"revisions must be 'replace' or 'keep', got {revisions!r}."
        raise ValueError(msg)


def _check_vintage_order(
    stored: pd.DataFrame, vintage_col: str, stamp: str, tz: str
) -> None:
    """
    This function refuses to add a vintage older than one already stored.

    Args:
        stored (pd.DataFrame): The stored rows; without ``vintage_col`` they
            have no vintage.
        vintage_col (str): The vintage column.
        stamp (str): The vintage to add.
        tz (str): The time zone of vintages that are dates.

    Raises:
        ValueError: If a stored row has a later vintage.
    """
    if vintage_col not in stored.columns:
        return
    known = _vintage_times(stored[vintage_col], tz)
    now = _vintage_times(pd.Series([stamp]), tz).iloc[0]
    if known.notna().any() and known.max() > now:
        latest = stored[vintage_col][(known == known.max()).to_numpy()].iloc[0]
        msg = (
            f"The stored rows hold vintage {latest}, later than {stamp}; "
            "vintages must be added in the order they were fetched (merge "
            "provider vintages with import_vintages)."
        )
        raise ValueError(msg)


def _check_vintage_col(vintage_col: str, key_cols: Sequence[str]) -> None:
    """
    This function refuses a vintage column that is also a key column.

    Args:
        vintage_col (str): The vintage column.
        key_cols (Sequence[str]): The identifying columns.

    Raises:
        ValueError: If ``vintage_col`` is a key column.
    """
    if vintage_col in key_cols:
        msg = f"vintage_col {vintage_col!r} cannot be a key column."
        raise ValueError(msg)


def _refuse_several_vintages(
    fresh: pd.DataFrame, keys: pd.DataFrame, vintage_col: str
) -> None:
    """
    This function refuses fetched rows that hold several vintages of one key, of which one would be kept.

    Args:
        fresh (pd.DataFrame): The fresh rows.
        keys (pd.DataFrame): Their keys (:func:`key_strings`).
        vintage_col (str): The vintage column.

    Raises:
        ValueError: If two rows of a key have different vintages.
    """
    if vintage_col not in fresh.columns:
        return
    vintages = fresh[vintage_col].astype("string").fillna("")
    rows = keys.assign(**{vintage_col: vintages})
    if rows.drop_duplicates()[[*keys.columns]].duplicated().any():
        msg = (
            f"The fresh rows hold several vintages of one key (column "
            f"{vintage_col!r}). An update keeps one row per key, stamped with "
            "the time of the fetch; merge vintages the provider publishes "
            "with import_vintages."
        )
        raise ValueError(msg)


def _refuse_kept_vintages(
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    vintage_col: str,
    date_cols: tuple[str, ...],
) -> None:
    """
    This function refuses to replace rows in stored vintages, which would delete the older ones.

    Args:
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The rows that would replace them.
        key_cols (Sequence[str]): The identifying columns. With the vintage
            among them each vintage has its own key, so none is lost.
        vintage_col (str): The vintage column the caller named.
        date_cols (tuple[str, ...]): Columns holding dates.

    Raises:
        ValueError: If the stored rows are kept vintages.
    """
    name = _kept_vintage_col(stored, fresh, key_cols, vintage_col, date_cols)
    if name is None:
        return
    columns = [c for c in (name, name + _KIND_SUFFIX) if c in stored.columns]
    dates = "" if date_cols == ("date",) else f", date_cols={date_cols!r}"
    msg = (
        f"The stored rows are kept vintages (column {name!r}): replacing "
        "revised rows would delete the older ones, so nothing was changed. "
        f"Pass revisions='keep' and vintage_col={name!r} to go on keeping "
        "every vintage. To hold only the latest values instead, start another "
        "file from as_of(rows, key_cols, "
        f"vintage_col={name!r}{dates}).drop(columns={columns!r}), where rows "
        "is what read_existing returns for this file."
    )
    raise ValueError(msg)


def _kept_vintage_col(
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    vintage_col: str,
    date_cols: tuple[str, ...],
) -> str | None:
    """
    This function finds the vintage column of stored rows written with ``revisions="keep"``.

    The kind column marks them. A column called ``vintage`` alone does not: a
    source may have a data column of that name.

    Args:
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The rows that would replace them.
        key_cols (Sequence[str]): The identifying columns.
        vintage_col (str): The vintage column the caller named.
        date_cols (tuple[str, ...]): Columns holding dates.

    Returns:
        str | None: The column, or ``None`` when the rows are no kept
        vintages.
    """
    for name in stored.columns:
        if name in key_cols or f"{name}{_KIND_SUFFIX}" not in stored.columns:
            continue
        kinds = stored[f"{name}{_KIND_SUFFIX}"].dropna().astype(str)
        if name == vintage_col and kinds.ne("").any():
            return name
        # Another column than the one named: the caller may have forgotten to
        # name it again. A source's own column would still arrive, or hold
        # other words.
        own = f"{name}{_KIND_SUFFIX}" in fresh.columns or not kinds.isin(_KINDS).all()
        if len(kinds) and not own:
            return name
    if (
        vintage_col in stored.columns
        and vintage_col not in key_cols
        and vintage_col not in fresh.columns
    ):
        # wrapkit 0.10.1 and earlier wrote no kind column. Several rows of one
        # key tell its vintages from a column that no longer arrives.
        known = [c for c in key_cols if c in stored.columns]
        text = _text_keys(known, stored, fresh)
        keys = key_strings(stored, known, date_cols=date_cols, text_cols=text)
        if known and keys.duplicated().any():
            return vintage_col
    return None


def _vintage_cols(vintage_col: str | None) -> list[str]:
    """
    This function names the columns that hold kept vintages.

    Args:
        vintage_col (str | None): The vintage column; ``None`` when no
            vintages are kept, and a column of that name is one like any other.

    Returns:
        list[str]: The vintage column and its kind, or nothing.
    """
    return [] if vintage_col is None else [vintage_col, vintage_col + _KIND_SUFFIX]


def _with_vintage_cols(frame: pd.DataFrame, vintage_col: str) -> pd.DataFrame:
    """
    This function returns a copy of ``frame`` with the vintage and kind columns, missing where absent, and a fresh index.

    Args:
        frame (pd.DataFrame): Stored rows.
        vintage_col (str): The vintage column.

    Returns:
        pd.DataFrame: The copy.
    """
    stored = frame.reset_index(drop=True)
    for col in (vintage_col, vintage_col + _KIND_SUFFIX):
        if col not in stored.columns:
            stored[col] = pd.Series(pd.NA, index=stored.index, dtype="string")
    return stored


def _compared_cols(
    frame: pd.DataFrame,
    key_cols: Sequence[str],
    vintage_col: str | None,
    value_cols: Sequence[str] | None,
) -> list[str]:
    """
    This function lists the columns whose change makes a revision.

    Args:
        frame (pd.DataFrame): The rows compared.
        key_cols (Sequence[str]): The identifying columns.
        vintage_col (str | None): The vintage column, never compared (nor its
            kind); ``None`` when no vintages are kept.
        value_cols (Sequence[str] | None): The chosen columns; every other
            column when ``None``.

    Returns:
        list[str]: The columns of ``frame`` to compare.
    """
    skip = {*key_cols, *_vintage_cols(vintage_col)}
    chosen = frame.columns if value_cols is None else value_cols
    return [c for c in chosen if c in frame.columns and c not in skip]


def _group_labels(keys: pd.DataFrame) -> pd.Series:
    """
    This function joins key strings into one label per row, for grouping.

    Args:
        keys (pd.DataFrame): Key columns as strings (:func:`key_strings`).

    Returns:
        pd.Series: One label per row, same index.
    """
    if keys.empty:
        # agg on a frame without rows (or columns) gives a frame, not labels.
        return pd.Series([], index=keys.index, dtype=object)
    return keys.agg("\x1f".join, axis=1)


def _is_date_only(value: object) -> bool:
    """
    This function tells whether a vintage or cut-off is a calendar date rather than a time.

    Args:
        value (object): A date, a time or text.

    Returns:
        bool: True for a ``datetime.date`` that is not a ``datetime`` and for
        text that names a day and no time, such as ``"YYYY-MM-DD"``.
    """
    if isinstance(value, str):
        return _DATE_ONLY.fullmatch(value.strip()) is not None
    return isinstance(value, dt.date) and not isinstance(value, dt.datetime)


def _vintage_text(vintage: Vintage | None) -> str:
    """
    This function writes a vintage: a date as ``YYYY-MM-DD``, a time as ``YYYY-MM-DDTHH:MM:SSZ`` in UTC.

    Args:
        vintage (Vintage | None): A date, a time (naive means UTC), or
            ``None`` for now.

    Returns:
        str: The vintage.

    Raises:
        ValueError: If ``vintage`` is not a date or time, or does not say
            which one: pandas reads the number ``20240531`` as nanoseconds
            since 1970, and the text ``"201201"`` as 20 December 2001.
    """
    if vintage is None:
        return pd.Timestamp.now(tz="UTC").strftime(_VINTAGE_FORMAT)
    unclear = (
        f"vintage must be a time, got {vintage!r}. Write a date as '2024-05-31' "
        "and a time as '2024-05-31T10:00:00Z', or pass a date or a Timestamp."
    )
    date_only = _is_date_only(vintage)
    clear = date_only or not pd.api.types.is_number(vintage)
    if isinstance(vintage, str) and not date_only:
        clear = _DAY_AND_TIME.fullmatch(vintage.strip()) is not None
    if not clear or pd.isna(vintage):
        raise ValueError(unclear)
    try:
        moment = pd.Timestamp(vintage)
        if moment.tzinfo is not None:
            moment = moment.tz_convert("UTC").tz_localize(None)
        day = moment.date().isoformat()  # Not strftime: "900" on some systems.
    except (TypeError, ValueError, OverflowError, NotImplementedError) as exc:
        raise ValueError(unclear) from exc
    return day if date_only else f"{day}T{moment:%H:%M:%S}Z"


def _published_texts(values: pd.Series) -> list[str]:
    """
    This function writes a provider's column of vintages as :func:`_vintage_text` does.

    Args:
        values (pd.Series): Dates or times. Timestamps without a time zone
            are dates when all of them are at midnight, as pandas has no
            column type for dates.

    Returns:
        list[str]: The vintages.

    Raises:
        ValueError: If a value is missing, or not a date or time.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _vintage_text
    # ``None`` would mean now.
    vintages = list(values.astype(object).where(values.notna(), float("nan")))
    naive = [isinstance(v, dt.datetime) and v.tzinfo is None for v in vintages]
    if all(v.time() == dt.time() for v, n in zip(vintages, naive, strict=True) if n):
        vintages = [v.date() if n else v for v, n in zip(vintages, naive, strict=True)]
    return [_vintage_text(v) for v in vintages]


def _zone(tz: str) -> dt.tzinfo:
    """
    This function returns a time zone by name.

    Args:
        tz (str): An IANA name such as ``"America/Chicago"``, or anything
            pandas takes as a time zone, such as ``"+01:00"``.

    Returns:
        dt.tzinfo: The zone, from the ``zoneinfo`` module where it has it.
        pandas 2 would take it from ``pytz``, which knows no clock changes
        after 2037 and rounds local times before standard time to minutes.
    """
    try:
        return ZoneInfo(str(tz))
    except (KeyError, ValueError, OSError):  # Not a name in the database.
        return cast("dt.tzinfo", pd.Timestamp(0, tz=tz).tzinfo)


def _day_start(day: dt.date, zone: dt.tzinfo) -> dt.datetime:
    """
    This function returns the first instant at which clocks in ``zone`` show ``day``.

    That is midnight on most days. Where the clocks change at midnight, a day
    can begin later (at 01:00, or with the next day when a whole day was left
    out) or reach midnight twice, and then begins the first time. The end of a
    day is the start of the next one.

    Args:
        day (dt.date): The day.
        zone (dt.tzinfo): The time zone.

    Returns:
        dt.datetime: The instant in UTC, to the second.
    """
    midnight = dt.datetime.combine(day, dt.time(), zone)
    clock = midnight.replace(tzinfo=dt.UTC)
    try:
        # Where the clocks change, midnight read with the offset before the
        # change (fold 0) and after it (fold 1); elsewhere both are the same.
        start = clock - cast("dt.timedelta", midnight.utcoffset())
        early = clock - cast("dt.timedelta", midnight.replace(fold=1).utcoffset())
    except OverflowError:  # The first day of the year 1, east of Greenwich.
        return dt.datetime.min.replace(tzinfo=dt.UTC)
    if early >= start:
        return start
    # Midnight was left out: the change lies between the two readings.
    seconds = range(int((start - early).total_seconds()))
    first = bisect_left(
        seconds,
        True,  # ruff: ignore[boolean-positional-value-in-call] - the value searched for
        key=lambda n: (early + dt.timedelta(seconds=n)).astimezone(zone).date() >= day,
    )
    return early + dt.timedelta(seconds=first)


def _vintage_times(values: pd.Series, tz: str = "UTC") -> pd.Series:
    """
    This function reads a vintage column as UTC times; missing vintages stay missing.

    A date-only vintage (``YYYY-MM-DD``) is read as the start of that day in
    ``tz``.

    Args:
        values (pd.Series): Vintages as text or timestamps.
        tz (str): The time zone of date-only vintages.

    Returns:
        pd.Series: UTC timestamps, same index.
    """
    text = values.astype("string")
    dated = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(value=False).astype(bool)
    # A copy: pandas 2 warns about assigning to what ``.dt`` returns.
    times: pd.Series = _read_dates(text.where(~dated), utc=True)
    times = cast("pd.Series", times.dt.as_unit("us").copy())
    if dated.any():
        zone = _zone(tz)
        days = {
            d: _day_start(dt.date.fromisoformat(d), zone) for d in text[dated].unique()
        }
        times[dated] = pd.Series(
            [days[day] for day in text[dated]], dtype=times.dtype
        ).array
    return times


def _known_by(times: pd.Series, when: Vintage, tz: str) -> pd.Series:
    """
    This function marks the vintages known at ``when``.

    A date-only ``when`` covers that whole day in ``tz``; a time (naive means
    UTC) includes vintages up to it. Missing vintages are always known.

    Args:
        times (pd.Series): Vintages as UTC times (:func:`_vintage_times`).
        when (Vintage): The cut-off.
        tz (str): The time zone of date-only vintages and cut-offs.

    Returns:
        pd.Series: A boolean mask, same index.
    """
    text = _vintage_text(when)
    if text == dt.date.max.isoformat():  # No day follows: "still current".
        return pd.Series(data=True, index=times.index)
    if _is_date_only(text):
        end = dt.date.fromisoformat(text) + dt.timedelta(days=1)
        known = times < pd.Timestamp(_day_start(end, _zone(tz)))
    else:
        known = times <= pd.Timestamp(text)
    return times.isna() | known


def _changed_rows(
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    dates: tuple[str, ...],
    vintage_col: str | None,
    value_cols: Sequence[str] | None = None,
    number_cols: Iterable[str] = (),
    tz: str = "UTC",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    This function returns the fresh rows whose key is new or whose values differ from the latest stored ones.

    Args:
        stored (pd.DataFrame): The stored rows; ordered by ``vintage_col``
            when they have one, else taken in order.
        fresh (pd.DataFrame): The fresh rows; on a repeated key the last wins.
        key_cols (Sequence[str]): The identifying columns.
        dates (tuple[str, ...]): Columns holding dates.
        vintage_col (str | None): The vintage column, never compared (nor its
            kind); ``None`` when no vintages are kept.
        value_cols (Sequence[str] | None): The columns compared; every other
            column of ``fresh`` when ``None``.
        number_cols (Iterable[str]): Columns whose text is read as numbers
            where it can be.
        tz (str): The time zone of vintages that are dates.

    Returns:
        tuple[pd.DataFrame, pd.Series]: A copy of the rows to add, without the
        vintage columns, and for each of them whether its key is new.

    Raises:
        ValueError: If ``fresh`` holds several vintages of one key, or if
            ``value_cols`` seem to be misspelt.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by the checks below
    # Rows are picked by label below, and the caller's labels may repeat.
    ordered = stored.reset_index(drop=True)
    fresh_keys, stored_keys = _shared_keys(
        key_cols,
        dates,
        _with_columns(fresh, key_cols, ordered),
        _with_columns(ordered, key_cols, fresh),
    )
    if vintage_col is not None:
        _refuse_several_vintages(fresh, fresh_keys, vintage_col)
        fresh = fresh.drop(columns=_vintage_cols(vintage_col), errors="ignore")
    if value_cols is not None:
        _check_value_cols(value_cols, key_cols, fresh, ordered)
    last = ~fresh_keys.duplicated(keep="last").to_numpy()
    fresh, fresh_keys = fresh[last], fresh_keys[last]
    if stored.empty:
        return fresh.copy(), pd.Series(data=True, index=fresh.index)
    if vintage_col is not None and vintage_col in ordered.columns:
        order = _vintage_times(ordered[vintage_col], tz).sort_values(
            na_position="first", kind="stable"
        )
        ordered, stored_keys = ordered.loc[order.index], stored_keys.loc[order.index]
    newest = ~stored_keys.duplicated(keep="last").to_numpy()
    rows = _matching_rows(fresh_keys, stored_keys[newest])
    compared = _compared_cols(fresh, key_cols, vintage_col, value_cols)
    is_new = rows < 0
    changed = is_new | _revised(
        fresh, ordered[newest], rows, compared, dates, number_cols
    )
    return fresh[changed.to_numpy()].copy(), is_new[changed]


def _sorted(
    combined: pd.DataFrame,
    fresh: pd.DataFrame,
    order_cols: Sequence[str],
    dates: tuple[str, ...],
    numeric_cols: Iterable[str],
) -> pd.DataFrame:
    """
    This function unifies the date columns of merged rows and sorts them.

    Args:
        combined (pd.DataFrame): The merged rows.
        fresh (pd.DataFrame): The fresh rows, whose date columns give the
            time zone.
        order_cols (Sequence[str]): Sort columns, compared as text.
        dates (tuple[str, ...]): Columns holding dates.
        numeric_cols (Iterable[str]): Sort columns compared as numbers.

    Returns:
        pd.DataFrame: The rows, sorted, with a fresh index.
    """
    combined = combined.copy()
    for col in dates:
        if col in combined.columns:
            zone = getattr(fresh[col].dtype, "tz", None) if col in fresh else None
            if zone is None:
                combined[col] = _read_dates(combined[col])
            else:
                # Stored text has mixed offsets across a DST change: read it
                # as UTC, then put it back into the fresh column's zone.
                stamps = _read_dates(combined[col], utc=True)
                combined[col] = stamps.dt.tz_convert(zone)
    text = _text_keys(order_cols, combined)
    sort_keys = key_strings(combined, order_cols, date_cols=dates, text_cols=text)
    for col in set(numeric_cols).intersection(order_cols):
        sort_keys[col] = pd.to_numeric(combined[col], errors="coerce")
    order = sort_keys.sort_values(list(order_cols), kind="stable").index
    return combined.loc[order].reset_index(drop=True)


def as_of(
    frame: pd.DataFrame,
    key_cols: Sequence[str],
    when: Vintage | None = None,
    *,
    vintage_col: str = VINTAGE,
    date_cols: Iterable[str] = ("date",),
    tz: str = "UTC",
) -> pd.DataFrame:
    """
    This function returns the data as it was known at ``when``: each key's latest row by then.

    A date-only ``when`` (``datetime.date`` or ``"YYYY-MM-DD"``) covers that
    whole day in ``tz``, so a value published or fetched during the day is
    known; a time includes vintages up to it. Date-only vintages (published
    dates from :func:`import_vintages`) count from the start of their day in
    ``tz``: pass the provider's zone, such as ``"America/Chicago"`` for
    ALFRED. Rows without a vintage count as older than any vintage, so they
    are always known. A key whose first vintage is later than ``when`` is
    left out.

    Args:
        frame (pd.DataFrame): Rows kept by ``upsert(..., revisions="keep")``.
        key_cols (Sequence[str]): The identifying columns.
        when (Vintage | None): The date or time (a naive time is UTC); the
            latest vintage of every key when ``None``. ``"9999-12-31"``, which
            providers write for "still current", includes every vintage.
        vintage_col (str): The column holding the vintage.
        date_cols (Iterable[str]): Key columns holding dates.
        tz (str): The time zone of dates, in ``when`` and in date-only
            vintages. Where the clocks change at midnight, a day runs from
            the first instant the clocks show it to the first of the next.

    Returns:
        pd.DataFrame: One row per key, in ``frame``'s order, with a fresh
        index; the vintage column says which vintage each row comes from.

    Raises:
        ValueError: If ``when`` is not a date or time.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _vintage_text
    # Rows are picked by label below, and the caller's labels may repeat.
    frame = frame.reset_index(drop=True)
    times = _vintage_times(frame[vintage_col], tz)
    known = frame
    if when is not None:
        known = frame[_known_by(times, when, tz).to_numpy()]
        times = times[known.index]
    order = times.sort_values(na_position="first", kind="stable").index
    text = _text_keys(key_cols, frame)
    keys = key_strings(known.loc[order], key_cols, date_cols=date_cols, text_cols=text)
    latest = keys.index[~keys.duplicated(keep="last").to_numpy()]
    return known.loc[known.index.isin(latest)].reset_index(drop=True)


def revision_report(
    frame: pd.DataFrame,
    key_cols: Sequence[str],
    value_col: str = "value",
    *,
    vintage_col: str = VINTAGE,
    date_cols: Iterable[str] = ("date",),
    tz: str = "UTC",
) -> pd.DataFrame:
    """
    This function lists every revision of ``value_col``: each later vintage of a key whose value differs.

    Args:
        frame (pd.DataFrame): Rows kept by ``upsert(..., revisions="keep")``.
        key_cols (Sequence[str]): The identifying columns.
        value_col (str): The column whose revisions are listed.
        vintage_col (str): The column holding the vintage.
        date_cols (Iterable[str]): Key columns holding dates.
        tz (str): The time zone of date-only vintages, as in :func:`as_of`. It
            sets the order of a published date and a fetch on the same day.

    Returns:
        pd.DataFrame: The key columns, ``vintage_col`` (when the revised value
        was fetched or published), ``previous`` and ``revised`` (the value
        before and after) and ``change`` (``revised - previous`` where both
        are numbers, else missing), ordered by key and vintage; empty with
        those columns when nothing was revised. A row that changed only in
        other columns is not listed.
    """
    dates = tuple(date_cols)
    # Rows are picked by label below, and the caller's labels may repeat.
    frame = frame.reset_index(drop=True)
    times = _vintage_times(frame[vintage_col], tz)
    order = times.sort_values(na_position="first", kind="stable").index
    ordered = frame.loc[order]
    exact = _text_keys(key_cols, frame)
    group = _group_labels(
        key_strings(ordered, key_cols, date_cols=dates, text_cols=exact)
    ).to_numpy()
    text = key_strings(ordered, [value_col], date_cols=dates)[value_col]
    previous_text = text.groupby(group).shift()
    revised = previous_text.notna() & (text != previous_text)
    previous = ordered[value_col].groupby(group).shift()
    report = ordered.loc[revised, [*key_cols, vintage_col]].copy()
    report["previous"] = previous[revised]
    report["revised"] = ordered.loc[revised, value_col]
    before = pd.to_numeric(report["previous"], errors="coerce")
    after = pd.to_numeric(report["revised"], errors="coerce")
    report["change"] = after - before
    sort = key_strings(
        report, [*key_cols, vintage_col], date_cols=dates, text_cols=exact
    )
    return report.loc[
        sort.sort_values(list(sort.columns), kind="stable").index
    ].reset_index(drop=True)


class SchemaChangeError(ValueError):
    """This class is the error :func:`update_frame` raises when the fresh rows' columns differ from the stored ones."""


@dataclass(frozen=True, eq=False)
class UpdateResult:
    """
    This class is the outcome of one :func:`update_frame` run.

    Attributes:
        path (Path): The file updated (or that would be, on a dry run).
        changes (pd.DataFrame): The fresh rows that are new or revised; all
            fresh rows when the file was created.
        new (int): Rows whose key the file did not hold.
        revised (int): Rows whose key it held with other values.
        rows (int): Rows in the file after the update.
        created (bool): The file was missing, empty or held no rows.
        written (bool): The file was written (not on a dry run, nor when
            nothing changed).
        dry_run (bool): Nothing was written or logged.
        vintage (str | None): With ``revisions="keep"``, the vintage stamped
            on the added rows.
    """

    path: Path
    changes: pd.DataFrame
    new: int
    revised: int
    rows: int
    created: bool
    written: bool
    dry_run: bool = False
    vintage: str | None = None

    def summary(self) -> str:
        """
        This method returns the one-line status a wrapper's ``update-csv`` command prints.

        Returns:
            str: Such as ``"Added 3 new and 1 revised rows -> data/gdp.csv
            (412 rows)"``.
        """
        if self.dry_run:
            target = f"{self.path} (a new file)" if self.created else str(self.path)
            return (
                f"Would add {self.new:,} new and {self.revised:,} revised rows "
                f"to {target}"
            )
        if self.created:
            return f"Created {self.path} with {self.rows:,} rows"
        if not self.written:
            return f"{self.path} is up to date ({self.rows:,} rows)"
        return (
            f"Added {self.new:,} new and {self.revised:,} revised rows -> "
            f"{self.path} ({self.rows:,} rows)"
        )


def update_frame(  # ruff: ignore[too-many-parameters,too-many-locals] - keyword-only options of one update
    path: str | Path,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    sort_cols: Sequence[str] | None = None,
    *,
    value_cols: Sequence[str] | None = None,
    number_cols: Sequence[str] = (),
    text_cols: Iterable[str] = (),
    date_cols: Iterable[str] = ("date",),
    numeric_cols: Iterable[str] = (),
    revisions: Literal["replace", "keep"] = "replace",
    vintage: Vintage | None = None,
    vintage_col: str = VINTAGE,
    tz: str = "UTC",
    dry_run: bool = False,
    allow_schema_change: bool = False,
    record: bool | Iterable[Retrieval] = False,
    log: bool | None = None,
) -> UpdateResult:
    """
    This function updates a CSV with fresh rows: the body every wrapper's ``update_csv`` shares.

    It reads the stored rows (as :func:`read_existing` does; a missing, empty
    or header-only file is a first run), checks that the fresh rows have the
    same columns, finds the rows that are new or revised (by the rule in the
    module docstring), merges them with :func:`upsert` and writes the
    file with :func:`~wrapkit.io.write_frame`, so it has the same bytes on
    every run and can carry a provenance record. A file that nothing changed
    is not rewritten. A stored row that ``fresh`` does not hold keeps its
    values: a marker such as ``":"`` in one of the ``number_cols`` stays, and
    long whole numbers are not rounded. Each run, including one that found
    nothing new, can be appended to ``<file>.updates.jsonl``
    (:func:`read_update_log`); with ``revisions="keep"`` that log tells
    "unchanged at that time" apart from "not checked at that time".

    Args:
        path (str | Path): The CSV to create or update.
        fresh (pd.DataFrame): The rows just fetched.
        key_cols (Sequence[str]): The identifying columns.
        sort_cols (Sequence[str] | None): Sort order; ``key_cols`` when
            ``None``.
        value_cols (Sequence[str] | None): The columns whose change makes a
            revision; every column but the keys when ``None``. A change in
            any other column alone (a status flag, a label) is no revision:
            it is not counted, and does not cause the file to be written.
            With ``"replace"`` the row takes the new text once another change
            has the file written; with ``"keep"`` it keeps the old one. Name
            the column here to store such a change at once.
        number_cols (Sequence[str]): Columns parsed back into numbers when
            the CSV is read (such as ``"value"``). Text in them that is no
            number is kept.
        text_cols (Iterable[str]): Columns read as text either way.
        date_cols (Iterable[str]): Columns holding dates. Datetime columns are
            found by themselves.
        numeric_cols (Iterable[str]): Sort columns compared as numbers.
        revisions (Literal["replace", "keep"]): ``"replace"`` overwrites a
            revised row; ``"keep"`` keeps every vintage (see :func:`upsert`).
            A file written with ``"keep"`` needs it on every later update.
        vintage (Vintage | None): With ``"keep"``, when ``fresh`` was
            fetched; now when ``None``.
        vintage_col (str): With ``"keep"``, the column holding the vintage.
            With ``"replace"``, a column of that name is one like any other.
        tz (str): With ``"keep"``, the time zone of vintages given as dates
            (see :func:`upsert`).
        dry_run (bool): Count the changes but write and log nothing. What
            would stop the update before it writes raises here too.
        allow_schema_change (bool): Merge even when ``fresh`` adds or lacks
            columns, which then hold missing values in the other rows.
        record (bool | Iterable[Retrieval]): Write a provenance record next to
            the file. ``True`` takes the requests attached to ``fresh``
            (:func:`~wrapkit.provenance.retrievals_of`); an iterable gives
            them. An update adds them to those of the record already there. A
            warning is logged when the record cannot account for every stored
            row: there was none, or it did not match the file. When nothing
            changed, the record is written only if it is missing or does not
            match the file. ``False`` writes no record, and a warning is
            logged when that leaves an old one behind.
        log (bool | None): Append the run to ``<file>.updates.jsonl``;
            ``None`` logs with ``revisions="keep"`` only.

    Returns:
        UpdateResult: What changed; :meth:`UpdateResult.summary` gives the
        status line.

    Raises:
        SchemaChangeError: If the stored rows have other columns than
            ``fresh`` (with ``"keep"``, the vintage columns aside) and
            ``allow_schema_change`` is false.
        ValueError: If ``path`` is not a CSV, if it holds kept vintages and
            ``revisions`` is ``"replace"``, if a text key column of the file
            has codes such as ``110.0`` that the fresh rows write ``110``, or
            as :func:`upsert` does; on a dry run and when nothing changed too.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _check_schema
    path = Path(path)
    if frame_format(path) != "csv":
        msg = f"update_frame updates CSV files, got {path}."
        raise ValueError(msg)
    _check_mode(revisions)
    keep = revisions == "keep"
    kept_col = vintage_col if keep else None
    stamp = None
    if keep:
        _check_vintage_col(vintage_col, key_cols)
        stamp = _vintage_text(vintage)
    requests = _requests(fresh, record)
    stored = _read_stored(path, fresh, number_cols, text_cols)
    named = tuple(date_cols)
    if stamp is None:
        _refuse_kept_vintages(stored, fresh, key_cols, vintage_col, named)
    else:
        _check_vintage_order(stored, vintage_col, stamp, tz)
    created = stored.empty
    if not allow_schema_change:
        # A header-only file holds no rows but still names its columns: check
        # them too. A missing or zero-byte file reads as fresh's own columns.
        _check_schema(path, stored, fresh, kept_col)
    if created:
        # Columns only fresh has (its keys among them, after an allowed
        # schema change) are added to the empty stored frame.
        stored = stored.reindex(
            columns=list(dict.fromkeys([*fresh.columns, *stored.columns]))
        )
    dates = _date_cols(named, stored, fresh, kept_col)
    _refuse_respelled_keys(path, stored, fresh, key_cols, dates, kept_col)
    changes, is_new = _changed_rows(
        stored, fresh, key_cols, dates, kept_col, value_cols, number_cols, tz
    )
    new = int(is_new.sum())
    rows = len(stored)
    changed = created or not changes.empty
    if changed:
        # A dry run merges too: it raises what the update would, and counts
        # the rows the file would have.
        merged = upsert(
            stored,
            changes if keep else fresh,
            key_cols,
            sort_cols,
            date_cols=dates,
            numeric_cols=numeric_cols,
            revisions=revisions,
            value_cols=value_cols,
            vintage=stamp,
            vintage_col=vintage_col,
            tz=tz,
        )
        rows = len(merged)
        if dry_run:
            _check_writable(merged, path, record=requests is not None)
        else:
            _write_update(merged, path, requests, created=created)
    elif requests is not None and not dry_run and not record_matches(path):
        order_cols = list(key_cols if sort_cols is None else sort_cols)
        typed = _typed_like(stored, fresh)
        settled = _sorted(typed, fresh, order_cols, dates, numeric_cols)
        write_record(
            path,
            _with_earlier_requests(path, requests),
            data_sha256=frame_digest(settled),
            rows=len(settled),
            columns={str(name): str(kind) for name, kind in settled.dtypes.items()},
        )
    result = UpdateResult(
        path=path,
        changes=changes.reset_index(drop=True),
        new=new,
        revised=len(changes) - new,
        rows=rows,
        created=created,
        written=changed and not dry_run,
        dry_run=dry_run,
        vintage=stamp,
    )
    if not dry_run and (keep if log is None else log):
        _append_log(result, revisions)
    return result


def _refuse_respelled_keys(
    path: Path | None,
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    dates: tuple[str, ...],
    vintage_col: str | None,
) -> None:
    """
    This function refuses fresh rows whose codes are written ``110`` where the stored rows have ``110.0``.

    :func:`~wrapkit.frames.tidy_frame` wrote ``110.0`` up to wrapkit 0.11.9
    when the column also held a gap or a fraction. Text keys are compared as
    spelled, so each of those rows would count as new and be stored a second
    time.

    Args:
        path (Path | None): The stored file, for the message; ``None`` for
            rows that the caller read.
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The fresh rows.
        key_cols (Sequence[str]): The identifying columns.
        dates (tuple[str, ...]): Columns holding dates, which are not codes.
        vintage_col (str | None): The column of kept vintages, which tells the
            newer of two stored rows; ``None`` when there is none.

    Raises:
        ValueError: If a text key column of the stored rows has a code such as
            ``110.0`` and not ``110``, while the fresh rows have ``110`` and
            no code that ends in ``.0``.
    """
    keys = [c for c in key_cols if c in stored]
    shared = [c for c in keys if c in fresh and c not in dates]
    for col in _text_keys(shared, stored, fresh):
        # Most files have no such code, and this is all they cost.
        have = stored[col].astype("string").dropna()
        if not have.str.endswith(".0").any():
            continue
        now = fresh[col].astype("string").dropna()
        if now.str.endswith(".0").any():
            continue
        # Sets, as pandas 3 takes a minute for ``isin`` with a million strings.
        spelled = set(have.tolist())
        respelled = [
            code
            for code in set(now.tolist()) - spelled
            if f"{code}.0" in spelled and re.fullmatch(r"-?\d+", code)
        ]
        if respelled:
            code = min(respelled)
            repair = (
                "Read the file with pandas.read_csv(path, dtype=str, "
                "keep_default_na=False), remove the ending from that column with "
                ".str.removesuffix('.0'), write the file with write_frame and "
                "update again; stored vintages are kept."
            )
            joined = stored[keys].copy()
            joined[col] = joined[col].astype("string").str.removesuffix(".0")
            dated = vintage_col in stored and stored[vintage_col].notna().all()
            if joined.duplicated().any() and not dated:
                repair = (
                    "Some rows are stored under both spellings already, and "
                    "nothing shows which are newer, so fetch the data again into "
                    "a new file."
                )
            different = (
                "give one of them another spelling"
                if path is None
                else "merge with upsert, with the same revisions, and write_frame"
            )
            msg = (
                f"{path or 'The stored table'} has the code '{code}.0' in column "
                f"{col!r} and the fresh rows have '{code}', so such rows would "
                f"count as new. {repair} If the two are different codes, "
                f"{different} instead."
            )
            raise ValueError(msg)


def _typed_like(stored: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """
    This function turns text read from a CSV back into the numbers and truth values it stands for.

    The digest in a provenance record tells ``True`` from ``"True"``, so the
    record of an unchanged file needs the types of the rows fetched.

    Args:
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The fresh rows, which show what a column holds.

    Returns:
        pd.DataFrame: The stored rows; text that is neither is kept.
    """
    typed = stored.copy()
    for col in typed.columns.intersection(fresh.columns):
        if _holds_numbers(typed[col]):
            continue
        kind = pd.api.types.infer_dtype(fresh[col], skipna=True)
        if kind == "boolean":
            truth = typed[col].map({"True": True, "False": False}).astype(object)
            typed[col] = truth.where(truth.notna(), typed[col]).infer_objects()
        elif kind in {"integer", "floating", "mixed-integer-float"}:
            typed[col] = _stored_numbers(typed[col], keep_text=True)
    return typed


def _requests(
    fresh: pd.DataFrame, record: bool | Iterable[Retrieval]
) -> tuple[Retrieval, ...] | None:
    """
    This function reads the ``record`` option of :func:`update_frame`.

    Args:
        fresh (pd.DataFrame): The fresh rows.
        record (bool | Iterable[Retrieval]): The option.

    Returns:
        tuple[Retrieval, ...] | None: The requests behind ``fresh``; ``None``
        when no record is wanted.
    """
    if record is False:
        return None
    return retrievals_of(fresh) if record is True else tuple(record)


def _write_update(
    merged: pd.DataFrame,
    path: Path,
    requests: tuple[Retrieval, ...] | None,
    *,
    created: bool,
) -> None:
    """
    This function writes the updated file and, if wanted, its provenance record.

    Args:
        merged (pd.DataFrame): The rows.
        path (Path): The CSV.
        requests (tuple[Retrieval, ...] | None): The requests behind the fresh
            rows; ``None`` for no record.
        created (bool): Whether the file held no rows before.
    """
    if requests is None:
        write_frame(merged, path, "csv")
        return
    if not created:
        requests = _with_earlier_requests(path, requests)
    write_frame(merged, path, "csv", record=requests)


def _with_earlier_requests(
    path: Path, requests: tuple[Retrieval, ...]
) -> tuple[Retrieval, ...]:
    """
    This function puts the requests of a file's provenance record before those of its update.

    A warning is logged when the record cannot account for every stored row.
    The requests it lists are kept even then: they are behind some of the rows.

    Args:
        path (Path): The data file, not yet updated.
        requests (tuple[Retrieval, ...]): The requests behind the fresh rows.

    Returns:
        tuple[Retrieval, ...]: All of them.
    """
    try:
        earlier = read_record(path)
    except (FileNotFoundError, ValueError) as exc:
        _LOGGER.warning(
            "%s had no provenance record that can be read, so the new one lists"
            " only the requests of this update, not those behind the rows"
            " stored before (%s).",
            path,
            exc,
        )
        return requests
    if not record_matches(path):
        _LOGGER.warning(
            "The provenance record of %s did not match the file, so some of its"
            " rows may come from requests that the record does not list.",
            path,
        )
    return (*earlier.retrievals, *requests)


def _check_writable(merged: pd.DataFrame, path: Path, *, record: bool) -> None:
    """
    This function raises on a dry run what :func:`~wrapkit.io.write_frame` would before writing.

    Args:
        merged (pd.DataFrame): The rows the file would hold.
        path (Path): The CSV.
        record (bool): Whether a provenance record would be written.

    Raises:
        ValueError: With ``record``, if two columns have the same name.
        OSError: If the file's folder does not exist.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by frame_digest
    if record:
        frame_digest(merged)
    if not path.parent.is_dir():
        msg = f"Cannot save file into a non-existent directory: '{path.parent}'"
        raise OSError(msg)


def _check_schema(
    path: Path, stored: pd.DataFrame, fresh: pd.DataFrame, vintage_col: str | None
) -> None:
    """
    This function refuses fresh rows whose columns differ from the stored ones.

    Args:
        path (Path): The stored file, for the message.
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The fresh rows.
        vintage_col (str | None): The vintage column, ignored (with its
            kind); ``None`` when no vintages are kept.

    Raises:
        SchemaChangeError: If a column is in one and not the other.
    """
    skip = set(_vintage_cols(vintage_col))
    have = [c for c in stored.columns if c not in skip]
    gained = [c for c in fresh.columns if c not in have and c not in skip]
    lost = [c for c in have if c not in fresh.columns]
    if gained or lost:
        msg = (
            f"The fresh rows do not have the columns of {path}: they add "
            f"{gained} and lack {lost}. A changed query or a source that "
            "renamed a dimension would mix incomparable rows; pass "
            "allow_schema_change=True to merge them anyway."
        )
        raise SchemaChangeError(msg)


def _log_path(path: Path) -> Path:
    """
    This function returns the run log of a data file.

    Args:
        path (Path): The data file, or its log.

    Returns:
        Path: ``<file>.updates.jsonl``.
    """
    if path.name.endswith(_LOG_SUFFIX):
        return path
    return path.with_name(path.name + _LOG_SUFFIX)


def _append_log(result: UpdateResult, revisions: str) -> None:
    """
    This function appends one run to the data file's run log.

    A last line that a crash or a full disk cut short is ended first, so the
    new one stands on a line of its own.

    Args:
        result (UpdateResult): The run.
        revisions (str): The revisions mode.
    """
    digest = (
        hashlib.sha256(result.path.read_bytes()).hexdigest()
        if result.path.exists()
        else None
    )
    entry = {
        "time": pd.Timestamp.now(tz="UTC").strftime(_VINTAGE_FORMAT),
        "file": result.path.name,
        "revisions": revisions,
        "vintage": result.vintage,
        "created": result.created,
        "written": result.written,
        "new": result.new,
        "revised": result.revised,
        "rows": result.rows,
        "sha256": digest,
    }
    line = json.dumps(entry, sort_keys=True) + "\n"
    with _log_path(result.path).open("ab+") as handle:
        if handle.seek(0, os.SEEK_END):
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                line = "\n" + line
        handle.write(line.encode("utf-8"))


def read_update_log(path: str | Path) -> pd.DataFrame:
    """
    This function reads the run log :func:`update_frame` keeps next to a data file.

    A line that is damaged, as a crash or a full disk leaves it, is left out,
    and a warning is logged.

    Args:
        path (str | Path): The data file or its ``.updates.jsonl`` log.

    Returns:
        pd.DataFrame: One row per run, oldest first: ``time``, ``file``,
        ``revisions``, ``vintage``, ``created``, ``written``, ``new``,
        ``revised``, ``rows`` and ``sha256`` (of the file after the run);
        empty with those columns when there is no log.
    """
    log = _log_path(Path(path))
    if not log.exists():
        return pd.DataFrame(columns=list(_LOG_COLUMNS))
    lines = log.read_text(encoding="utf-8", errors="replace").split("\n")
    entries = []
    damaged = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        entry, whole = _log_entry(line)
        if entry is not None:
            entries.append(entry)
        if not whole:
            damaged.append(number)
    if damaged:
        _LOGGER.warning(
            "%s has damaged lines (%s); the runs they were to record are left out.",
            log,
            ", ".join(map(str, damaged)),
        )
    return pd.DataFrame(entries, columns=list(_LOG_COLUMNS))


def _log_entry(line: str) -> tuple[dict[str, Any] | None, bool]:
    """
    This function reads one line of the run log.

    wrapkit 0.11.9 and earlier wrote the entry after a cut one on the same
    line; it is still whole.

    Args:
        line (str): The line.

    Returns:
        tuple[dict[str, Any] | None, bool]: The entry the line holds or ends
        with, or ``None``, and whether the line holds nothing else.
    """
    for start in (0, line.rfind("{")):
        try:
            entry = json.loads(line[max(start, 0) :])
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            return entry, start == 0
    return None, False


def lookback_start(last: str | dt.date | pd.Timestamp, spec: int | str) -> pd.Timestamp:
    """
    This function returns where an update re-fetches from: ``spec`` before the last stored date.

    Sources revise recent history, so an update re-fetches a window before
    the last stored date rather than only what follows it. A window in days
    suits daily data; for monthly, quarterly or annual series ``spec`` can
    name the unit instead.

    Args:
        last (str | dt.date | pd.Timestamp): The last stored date.
        spec (int | str): A number of days (``730`` or ``"730"``), or a count
            and unit: ``"730d"``, ``"8w"``, ``"18m"`` (months), ``"8q"``
            (quarters) or ``"2y"``, in either case.

    Returns:
        pd.Timestamp: The first date to re-fetch.

    Raises:
        ValueError: If ``spec`` is not such a window, or is negative.
    """
    match = _LOOKBACK.fullmatch(str(spec).strip())
    if isinstance(spec, bool) or match is None:
        msg = (
            f"lookback must be a number of days or a count and unit such as "
            f"'730d', '8q' or '2y', got {spec!r}."
        )
        raise ValueError(msg)
    count, unit = int(match.group(1)), (match.group(2) or "d").lower()
    offsets = {
        "d": pd.DateOffset(days=count),
        "w": pd.DateOffset(weeks=count),
        "m": pd.DateOffset(months=count),
        "q": pd.DateOffset(months=3 * count),
        "y": pd.DateOffset(years=count),
    }
    return pd.Timestamp(last) - offsets[unit]


def last_date(
    path: str | Path,
    date_col: str = "date",
    by: Sequence[str] = (),
) -> pd.Timestamp | None:
    """
    This function returns the last date stored in a CSV, for the series that lags most.

    With ``by`` (such as ``["series_id"]``), the last date of each series is
    taken and the earliest of them returned, so an update re-fetches enough
    for every series. A blank is a key like any other. A series without any
    date does not count.

    Args:
        path (str | Path): The CSV.
        date_col (str): The date column.
        by (Sequence[str]): Columns identifying a series.

    Returns:
        pd.Timestamp | None: The date, in UTC (and marked so) when the stored
        times have an offset from UTC, else without a time zone; ``None`` when
        the file is missing, empty, holds no rows or no dates.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        usecols=[date_col, *by],
    )
    stamps = _read_dates(frame[date_col])
    if not pd.api.types.is_datetime64_dtype(stamps):  # Some have an offset.
        stamps = _read_dates(frame[date_col], utc=True)
    frame = frame.assign(**{date_col: stamps})
    latest = (
        frame.groupby(list(by), dropna=False)[date_col].max().min()
        if by
        else frame[date_col].max()
    )
    return None if pd.isna(latest) else pd.Timestamp(latest)
