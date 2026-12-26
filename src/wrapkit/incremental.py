"""
This module handles incremental updates of a long extract: it finds new or revised rows and upserts them.

Each wrapper's ``new_observations`` and ``update_csv`` reduce to three steps:
read what is already stored (:func:`read_existing`), pick the fresh rows that
are new or revised (:func:`select_new`), and merge them in
(:func:`upsert`). Keys are compared as text, so a CSV round-trip that changed
their dtypes (``110`` read back as ``"110.0"``, a date read back as text) does
not defeat the match, and two missing values count as equal. Text codes are
compared as they are spelled: ``"12"`` and ``"12.0"`` are two codes.

By default a revised value replaces the stored one. For research that needs
the data as it was known at the time (real-time or vintage datasets: GDP,
trade or price series that statistics offices revise after publication),
``upsert(..., revisions="keep")`` keeps every value ever fetched, each row
stamped with the ``vintage`` (the time it was fetched) at which it first
appeared. Successive updates of one CSV then build a vintage dataset even for
a source that publishes none. :func:`as_of` rebuilds the data as known at a
given time, and :func:`revision_report` lists each revision with its previous
value and the change. Vintages a provider publishes (ALFRED's real-time
periods, an SDMX query's history) are merged in with :func:`import_vintages`.

:func:`update_frame` is the whole update of a CSV that every wrapper's
``update_csv`` performs: read, check the columns, merge, write with
reproducible bytes, and log the run. :func:`lookback_start` and
:func:`last_date` give the date to re-fetch from.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For telling a date vintage from a time
import hashlib  # For the file hash in the run log
import json  # For the run log's lines
import re  # For date-only vintages and look-back windows
from dataclasses import dataclass  # For UpdateResult
from pathlib import Path  # For the CSV path of a prior extract
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
)  # For the type-only imports, the revisions mode and loose values

import pandas as pd  # For the frames, the CSV reader and date parsing

from wrapkit.io import frame_format, write_frame  # For writing the updated file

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

#: The default name of the column that stamps each kept row with its vintage.
VINTAGE = "vintage"

#: A vintage or cut-off: a time, or a date (``datetime.date`` or
#: ``"YYYY-MM-DD"``) for a whole day.
type Vintage = str | dt.date | pd.Timestamp

# How a vintage time is written: ISO 8601 in UTC, to the second.
_VINTAGE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# A vintage given as a calendar date.
_DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")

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
_WHOLE_DECIMAL = r"^([+-]?\d+)\.0+$"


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
    any fraction of a second kept; missing values become ``""``. A whole number spelled as a decimal (``"110.0"``) is written as an
    integer (``"110"``): pandas spells a number by its column's dtype, and a
    key column turns float when a fetch has a gap in it, so the same key would
    otherwise read ``110`` in one run and ``110.0`` in the next (or in the
    stored CSV). Codes without a decimal point, such as ``"01"``, are kept.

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


def _stamp(value: object, *, utc: bool) -> pd.Timestamp:
    """
    This function parses one date that nanosecond timestamps may not hold.

    Args:
        value (object): A timestamp or ISO text.
        utc (bool): Whether to return the time in UTC; a naive one counts as
            UTC.

    Returns:
        pd.Timestamp: The date.
    """
    stamp = pd.Timestamp(
        dt.datetime.fromisoformat(value)
        if isinstance(value, str)
        else cast("Any", value)
    )
    if not utc:
        return stamp
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _read_dates(series: pd.Series, *, utc: bool = False) -> pd.Series:
    """
    This function parses a column of dates, including days nanoseconds cannot hold.

    Nanosecond timestamps span 1677 to 2262. pandas 2 reads every text date
    that way, and so does pandas 3 when the column also holds nanosecond
    timestamps, so an earlier or later day fails the whole column. Such a
    column is read in microseconds; any other keeps the unit pandas gives it.

    Args:
        series (pd.Series): Dates, as timestamps or ISO text.
        utc (bool): Whether to return times in UTC; naive ones count as UTC.

    Returns:
        pd.Series: The dates, missing where the date is.
    """
    try:
        return pd.to_datetime(series, format="ISO8601", utc=utc)
    except pd.errors.OutOfBoundsDatetime:
        parsed = pd.to_datetime(series, format="ISO8601", utc=utc, errors="coerce")
    # A copy: pandas 2 warns about assigning to what ``.dt`` returns.
    parsed = parsed.dt.as_unit("us").copy()
    outside = parsed.isna() & series.notna()
    parsed[outside] = pd.Series(
        [_stamp(value, utc=utc) for value in series[outside]], dtype=parsed.dtype
    ).array
    return parsed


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
    text: pd.Series = stamps.dt.strftime("%Y-%m-%dT%H:%M:%S")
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
    are selected too; two missing values count as equal.

    Args:
        fresh (pd.DataFrame): A freshly fetched long frame.
        existing (pd.DataFrame): The previously stored long frame.
        key_cols (list[str]): The identifying columns.
        value_cols (list[str]): The value columns compared for revisions.
        include_revisions (bool): Also select rows whose stored value changed.
        date_cols (Iterable[str]): Key columns holding dates.

    Returns:
        pd.DataFrame: The subset of ``fresh`` to add or upsert, with ``fresh``'s
        columns and a fresh index; ``fresh`` itself when nothing is stored.
    """
    if existing.empty:
        return fresh
    dates = tuple(date_cols)
    text = _text_keys(key_cols, fresh, existing)
    keys = key_strings(fresh, key_cols, date_cols=dates, text_cols=text)
    stored_keys = key_strings(existing, key_cols, date_cols=dates, text_cols=text)
    last = ~stored_keys.duplicated(keep="last").to_numpy()
    rows = _matching_rows(keys, stored_keys[last])
    selected = rows < 0
    if include_revisions:
        for col in value_cols:
            if col not in existing.columns or col in key_cols:
                continue
            now = fresh[col].reset_index(drop=True)
            prev = existing[col][last].iloc[rows].reset_index(drop=True)
            # ``<NA>`` against a value compares as ``<NA>`` in nullable dtypes;
            # count it as a difference so the mask stays boolean.
            equal = (now == prev).astype("boolean").fillna(value=False).astype(bool)
            same = equal | (now.isna() & prev.isna())
            selected |= ~same
    return fresh[selected.to_numpy()].reset_index(drop=True)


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
    columns are then parsed back into numbers. Only an empty field counts as
    missing: codes such as ``"NA"`` (Namibia) or ``"None"`` are kept as text,
    not turned into NaN as pandas does by default. A missing or empty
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
                frame[col] = _to_number(frame[col])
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
) -> pd.DataFrame:
    """
    This function merges ``fresh`` into ``existing``, the fresh row winning on a key clash.

    Stored history that ``fresh`` no longer covers is kept. Date columns are
    unified to timestamps (stored ones are text after a CSV read; a column with
    a time zone in ``fresh`` gets that zone), and rows
    are sorted by ``sort_cols`` compared as text, except the ``numeric_cols``
    among them, which are compared as numbers (so ``9`` sorts before ``10``).

    With ``revisions="keep"`` nothing stored is replaced. A fresh row is
    added, with ``vintage`` in ``vintage_col``, when its key is new or when
    one of its ``value_cols`` differs from the latest stored row of the key
    (compared as text, as keys are, so a CSV round trip is no revision); an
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
        date_cols (Iterable[str]): Columns holding dates.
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

    Returns:
        pd.DataFrame: The merged rows with a fresh index.

    Raises:
        ValueError: If ``revisions`` is neither mode, if ``vintage`` is not a
            time, if ``vintage_col`` is a key column, or if a stored row's
            vintage is later than ``vintage`` (the order of vintages would
            no longer be the order they were fetched in; merge provider
            vintages with :func:`import_vintages` instead). With
            ``"replace"``, if the stored rows are kept vintages, under
            ``vintage_col`` or another name, and the vintage is not a key
            column.
    """
    if revisions not in {"replace", "keep"}:
        msg = f"revisions must be 'replace' or 'keep', got {revisions!r}."
        raise ValueError(msg)
    dates = tuple(date_cols)
    order_cols = list(key_cols if sort_cols is None else sort_cols)
    if revisions == "replace":
        _refuse_kept_vintages(existing, fresh, key_cols, vintage_col, dates)
        combined = pd.concat([existing, fresh], ignore_index=True)
        text = _text_keys(key_cols, existing, fresh)
        keys = key_strings(combined, key_cols, date_cols=dates, text_cols=text)
        combined = combined[~keys.duplicated(keep="last").to_numpy()]
        return _sorted(combined, fresh, order_cols, dates, numeric_cols)
    _check_vintage_col(vintage_col, key_cols)
    stamp = _vintage_text(vintage)
    stored = _with_vintage_cols(existing, vintage_col)
    known = _vintage_times(stored[vintage_col])
    if known.notna().any() and known.max() > _vintage_times(pd.Series([stamp])).iloc[0]:
        latest = stored[vintage_col][(known == known.max()).to_numpy()].iloc[0]
        msg = (
            f"The stored rows hold vintage {latest}, later than {stamp}; "
            "vintages must be added in the order they were fetched (merge "
            "provider vintages with import_vintages)."
        )
        raise ValueError(msg)
    added = _changed_rows(stored, fresh, key_cols, dates, vintage_col, value_cols)
    added[vintage_col] = stamp
    added[vintage_col + _KIND_SUFFIX] = "backfilled" if stored.empty else "fetched"
    combined = pd.concat([stored, added], ignore_index=True)
    combined = _one_spelling(combined, key_cols, dates)
    return _sorted(combined, fresh, [*order_cols, vintage_col], dates, numeric_cols)


def import_vintages(  # ruff: ignore[too-many-locals] - one merge, step by step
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
    the rows are merged in vintage order rather than appended: each key's
    rows are ordered by vintage, a row whose ``value_cols`` repeat the
    key's previous row is dropped (it is no revision), and a row with the
    same key and vintage as stored ones replaces them. Stored rows of one
    key and vintage, such as two updates of one day kept with a date as
    vintage, otherwise all stay. Imported rows are marked ``"published"`` in
    ``<vintage_col>_kind``.

    Args:
        existing (pd.DataFrame): The stored rows (with or without vintages).
        vintages (pd.DataFrame): The provider's rows, with the date or time
            each was published in ``vintage_col``.
        key_cols (Sequence[str]): The identifying columns, without the
            vintage.
        sort_cols (Sequence[str] | None): Sort order; ``key_cols`` when
            ``None``.
        date_cols (Iterable[str]): Columns holding dates.
        numeric_cols (Iterable[str]): Sort columns compared as numbers.
        value_cols (Sequence[str] | None): The columns whose change makes a
            revision; every column but the keys when ``None``.
        vintage_col (str): The column holding the vintage.

    Returns:
        pd.DataFrame: The merged rows, sorted by ``sort_cols`` then vintage,
        with a fresh index.

    Raises:
        ValueError: If ``vintage_col`` is a key column or missing from
            ``vintages``, or if one of its values is not a date or time.
    """
    _check_vintage_col(vintage_col, key_cols)
    if vintage_col not in vintages.columns:
        msg = f"vintages has no {vintage_col!r} column."
        raise ValueError(msg)
    dates = tuple(date_cols)
    order_cols = list(key_cols if sort_cols is None else sort_cols)
    kind_col = vintage_col + _KIND_SUFFIX
    imported = vintages.copy()
    imported[vintage_col] = [_vintage_text(v) for v in imported[vintage_col]]
    imported[kind_col] = "published"
    combined = pd.concat(
        [_with_vintage_cols(existing, vintage_col), imported], ignore_index=True
    )
    exact = _text_keys(key_cols, existing, vintages)
    keys = key_strings(combined, key_cols, date_cols=dates, text_cols=exact)
    stamps = combined[vintage_col].astype("string").fillna("")
    # The vintage column is no key, so its name is free among the keys.
    stamped = keys.assign(**{vintage_col: stamps})
    old, new = stamped.iloc[: len(existing)], stamped.iloc[len(existing) :]
    last = ~new.duplicated(keep="last")
    stays = _matching_rows(old, new[last.to_numpy()]) < 0
    combined = combined[pd.concat([stays, last]).to_numpy()]
    order = _vintage_times(combined[vintage_col]).sort_values(
        na_position="first", kind="stable"
    )
    ordered = combined.loc[order.index]
    group = _group_labels(
        key_strings(ordered, key_cols, date_cols=dates, text_cols=exact)
    )
    compared = _compared_cols(ordered, key_cols, vintage_col, value_cols)
    text = key_strings(ordered, compared, date_cols=dates)
    previous = text.groupby(group).shift()
    repeated = (text == previous).all(axis=1) & previous.notna().all(axis=1)
    kept = _one_spelling(ordered[~repeated.to_numpy()].copy(), key_cols, dates)
    return _sorted(kept, vintages, [*order_cols, vintage_col], dates, numeric_cols)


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
    vintage_col: str,
    value_cols: Sequence[str] | None,
) -> list[str]:
    """
    This function lists the columns whose change makes a revision.

    Args:
        frame (pd.DataFrame): The rows compared.
        key_cols (Sequence[str]): The identifying columns.
        vintage_col (str): The vintage column, never compared (nor its kind).
        value_cols (Sequence[str] | None): The chosen columns; every other
            column when ``None``.

    Returns:
        list[str]: The columns of ``frame`` to compare.
    """
    skip = {*key_cols, vintage_col, vintage_col + _KIND_SUFFIX}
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
        ``"YYYY-MM-DD"`` text.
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
        ValueError: If ``vintage`` is not a date or time.
    """
    if vintage is None:
        return pd.Timestamp.now(tz="UTC").strftime(_VINTAGE_FORMAT)
    try:
        moment = pd.Timestamp(vintage)
    except (TypeError, ValueError) as exc:
        msg = f"vintage must be a time, got {vintage!r}."
        raise ValueError(msg) from exc
    if pd.isna(moment):
        msg = f"vintage must be a time, got {vintage!r}."
        raise ValueError(msg)
    if _is_date_only(vintage):
        return moment.strftime("%Y-%m-%d")
    moment = (
        moment.tz_localize("UTC") if moment.tzinfo is None else moment.tz_convert("UTC")
    )
    return moment.strftime(_VINTAGE_FORMAT)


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
    times = pd.to_datetime(text.where(~dated), format="ISO8601", utc=True)
    if dated.any():
        days = pd.to_datetime(text[dated], format="%Y-%m-%d").dt.tz_localize(tz)
        times[dated] = days.dt.tz_convert("UTC")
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
    if _is_date_only(text):
        day = pd.Timestamp(text).tz_localize(tz)
        known = times < (day + pd.DateOffset(days=1)).tz_convert("UTC")
    else:
        known = times <= pd.Timestamp(text)
    return times.isna() | known


def _changed_rows(
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    dates: tuple[str, ...],
    vintage_col: str,
    value_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    This function returns the fresh rows whose key is new or whose values differ from the latest stored ones.

    Args:
        stored (pd.DataFrame): The stored rows; ordered by ``vintage_col``
            when they have one, else taken in order.
        fresh (pd.DataFrame): The fresh rows; on a repeated key the last wins.
        key_cols (Sequence[str]): The identifying columns.
        dates (tuple[str, ...]): Columns holding dates.
        vintage_col (str): The vintage column, never compared (nor its kind).
        value_cols (Sequence[str] | None): The columns compared; every other
            column of ``fresh`` when ``None``.

    Returns:
        pd.DataFrame: A copy of the rows to add, without the vintage columns.
    """
    fresh = fresh.drop(
        columns=[vintage_col, vintage_col + _KIND_SUFFIX], errors="ignore"
    )
    text = _text_keys(key_cols, fresh, stored)
    fresh_keys = key_strings(fresh, key_cols, date_cols=dates, text_cols=text)
    fresh = fresh[~fresh_keys.duplicated(keep="last").to_numpy()]
    if stored.empty:
        return fresh.copy()
    # Rows are picked by label below, and the caller's labels may repeat.
    ordered = stored.reset_index(drop=True)
    if vintage_col in ordered.columns:
        order = _vintage_times(ordered[vintage_col]).sort_values(
            na_position="first", kind="stable"
        )
        ordered = ordered.loc[order.index]
    latest_keys = key_strings(ordered, key_cols, date_cols=dates, text_cols=text)
    latest = ordered[~latest_keys.duplicated(keep="last").to_numpy()]
    compared_values = _compared_cols(fresh, key_cols, vintage_col, value_cols)
    compared = [*key_cols, *compared_values]
    missing = [c for c in compared_values if c not in latest.columns]
    if missing:
        # A column the stored rows lack holds no value yet: any fresh value
        # in it is a change.
        blank = pd.DataFrame(
            {c: pd.Series(pd.NA, index=latest.index, dtype="string") for c in missing}
        )
        latest = pd.concat([latest, blank], axis=1)
    # Values are compared as text: 110 and 110.0, or a date and its ISO text
    # after a CSV round trip, are the same value.
    now = key_strings(fresh, compared, date_cols=dates, text_cols=text)
    then = key_strings(latest, compared, date_cols=dates, text_cols=text)
    rows = _matching_rows(now[[*key_cols]], then[[*key_cols]]).to_numpy()
    changed = rows < 0
    for col in compared_values:
        changed |= now[col].to_numpy() != then[col].to_numpy()[rows]
    return fresh[changed].copy()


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
            latest vintage of every key when ``None``.
        vintage_col (str): The column holding the vintage.
        date_cols (Iterable[str]): Key columns holding dates.
        tz (str): The time zone of dates, in ``when`` and in date-only
            vintages.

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
) -> pd.DataFrame:
    """
    This function lists every revision of ``value_col``: each later vintage of a key whose value differs.

    Args:
        frame (pd.DataFrame): Rows kept by ``upsert(..., revisions="keep")``.
        key_cols (Sequence[str]): The identifying columns.
        value_col (str): The column whose revisions are listed.
        vintage_col (str): The column holding the vintage.
        date_cols (Iterable[str]): Key columns holding dates.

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
    times = _vintage_times(frame[vintage_col])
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
    dry_run: bool = False,
    allow_schema_change: bool = False,
    record: bool | Iterable[Retrieval] = False,
    log: bool | None = None,
) -> UpdateResult:
    """
    This function updates a CSV with fresh rows: the body every wrapper's ``update_csv`` shares.

    It reads the stored rows (:func:`read_existing`; a missing, empty or
    header-only file is a first run), checks that the fresh rows have the
    same columns, finds the rows that are new or revised (compared as text,
    as :func:`upsert` does), merges them with :func:`upsert` and writes the
    file with :func:`~wrapkit.io.write_frame`, so it has the same bytes on
    every run and can carry a provenance record. A file that nothing changed
    is not rewritten. Each run, including one that found nothing new, can be
    appended to ``<file>.updates.jsonl`` (:func:`read_update_log`); with
    ``revisions="keep"`` that log tells "unchanged at that time" apart from
    "not checked at that time".

    Args:
        path (str | Path): The CSV to create or update.
        fresh (pd.DataFrame): The rows just fetched.
        key_cols (Sequence[str]): The identifying columns.
        sort_cols (Sequence[str] | None): Sort order; ``key_cols`` when
            ``None``.
        value_cols (Sequence[str] | None): The columns whose change makes a
            revision; every column but the keys when ``None``.
        number_cols (Sequence[str]): Columns parsed back into numbers when
            the CSV is read (such as ``"value"``).
        text_cols (Iterable[str]): Columns read as text either way.
        date_cols (Iterable[str]): Columns holding dates.
        numeric_cols (Iterable[str]): Sort columns compared as numbers.
        revisions (Literal["replace", "keep"]): ``"replace"`` overwrites a
            revised row; ``"keep"`` keeps every vintage (see :func:`upsert`).
            A file written with ``"keep"`` needs it on every later update.
        vintage (Vintage | None): With ``"keep"``, when ``fresh`` was
            fetched; now when ``None``.
        vintage_col (str): With ``"keep"``, the column holding the vintage.
        dry_run (bool): Count the changes but write and log nothing.
        allow_schema_change (bool): Merge even when ``fresh`` adds or lacks
            columns, which then hold missing values in the other rows.
        record (bool | Iterable[Retrieval]): Passed to
            :func:`~wrapkit.io.write_frame`: write a provenance record next
            to the file.
        log (bool | None): Append the run to ``<file>.updates.jsonl``;
            ``None`` logs with ``revisions="keep"`` only.

    Returns:
        UpdateResult: What changed; :meth:`UpdateResult.summary` gives the
        status line.

    Raises:
        SchemaChangeError: If the stored rows have other columns than
            ``fresh`` (vintage columns aside) and ``allow_schema_change`` is
            false.
        ValueError: If ``path`` is not a CSV, if it holds kept vintages and
            ``revisions`` is ``"replace"`` (on a dry run and when nothing
            changed too), or as :func:`upsert` does.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _check_schema
    path = Path(path)
    if frame_format(path) != "csv":
        msg = f"update_frame updates CSV files, got {path}."
        raise ValueError(msg)
    dates = tuple(date_cols)
    keep = revisions == "keep"
    stamp = _vintage_text(vintage) if keep else None
    stored = read_existing(path, fresh, number_cols, text_cols=text_cols)
    if revisions == "replace":
        _refuse_kept_vintages(stored, fresh, key_cols, vintage_col, dates)
    created = stored.empty
    if not allow_schema_change:
        # A header-only file holds no rows but still names its columns: check
        # them too. A missing or zero-byte file reads as fresh's own columns.
        _check_schema(path, stored, fresh, vintage_col)
    if created:
        # Columns only fresh has (its keys among them, after an allowed
        # schema change) are added to the empty stored frame.
        stored = stored.reindex(
            columns=list(dict.fromkeys([*fresh.columns, *stored.columns]))
        )
    changes = _changed_rows(stored, fresh, key_cols, dates, vintage_col, value_cols)
    text = _text_keys(key_cols, stored, fresh)
    known = set(
        _group_labels(key_strings(stored, key_cols, date_cols=dates, text_cols=text))
    )
    fresh_new = ~_group_labels(
        key_strings(changes, key_cols, date_cols=dates, text_cols=text)
    ).isin(known)
    new = int(fresh_new.sum())
    revised = len(changes) - new
    rows = len(stored) + (len(changes) if keep else new)
    written = not dry_run and (created or not changes.empty)
    if written:
        merged = upsert(
            stored,
            fresh,
            key_cols,
            sort_cols,
            date_cols=dates,
            numeric_cols=numeric_cols,
            revisions=revisions,
            value_cols=value_cols,
            vintage=stamp,
            vintage_col=vintage_col,
        )
        rows = len(merged)
        write_frame(merged, path, "csv", record=record)
    result = UpdateResult(
        path=path,
        changes=changes.reset_index(drop=True),
        new=new,
        revised=revised,
        rows=rows,
        created=created,
        written=written,
        dry_run=dry_run,
        vintage=stamp,
    )
    if not dry_run and (keep if log is None else log):
        _append_log(result, revisions)
    return result


def _check_schema(
    path: Path, stored: pd.DataFrame, fresh: pd.DataFrame, vintage_col: str
) -> None:
    """
    This function refuses fresh rows whose columns differ from the stored ones.

    Args:
        path (Path): The stored file, for the message.
        stored (pd.DataFrame): The stored rows.
        fresh (pd.DataFrame): The fresh rows.
        vintage_col (str): The vintage column, ignored (with its kind).

    Raises:
        SchemaChangeError: If a column is in one and not the other.
    """
    skip = {vintage_col, vintage_col + _KIND_SUFFIX}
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
    with _log_path(result.path).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def read_update_log(path: str | Path) -> pd.DataFrame:
    """
    This function reads the run log :func:`update_frame` keeps next to a data file.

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
    entries = [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return pd.DataFrame(entries, columns=list(_LOG_COLUMNS))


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
    for every series.

    Args:
        path (str | Path): The CSV.
        date_col (str): The date column.
        by (Sequence[str]): Columns identifying a series.

    Returns:
        pd.Timestamp | None: The date; ``None`` when the file is missing,
        empty, holds no rows or no dates.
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
    stamps = _date_text(frame[date_col])
    frame = frame.assign(**{date_col: _read_dates(stamps)})
    latest = (
        frame.groupby(list(by))[date_col].max().min() if by else frame[date_col].max()
    )
    return None if pd.isna(latest) else pd.Timestamp(latest)
