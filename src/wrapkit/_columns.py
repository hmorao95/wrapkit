"""This module turns the values of a JSON answer into frame columns without rounding or refusing any."""

from __future__ import annotations  # For postponed evaluation of annotations

import math  # For recognising NaN
import re  # For cutting a time's fraction to microseconds
from typing import TYPE_CHECKING, Any  # For type hints

import pandas as pd  # For the columns

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence  # For type hints of the records

# Whole numbers up to here are exact as 64-bit floats; above, some are rounded.
EXACT = 2**53

# A time's fraction past the microseconds.
_PAST_MICROSECONDS = re.compile(r"(\.\d{6})\d+")


def cells(rows: Sequence[Mapping[str, Any]], name: str) -> pd.Series:
    """
    This function returns one column of the records as sent.

    pandas builds a column of whole numbers and nulls as floats, so a type is
    converted from these values, not from the column of a frame.

    Args:
        rows (Sequence[Mapping[str, Any]]): The records.
        name (str): The column.

    Returns:
        pd.Series: The values, as an object column; ``None`` where a record
        lacks the column.
    """
    return pd.Series([row.get(name) for row in rows], dtype=object)


def whole_numbers(values: pd.Series) -> pd.Series:
    """
    This function converts a column to nullable integers, exactly.

    Args:
        values (pd.Series): An object column of numbers, numeric text and
            missing values.

    Returns:
        pd.Series: An ``Int64`` column. A value that is not a whole number
        raises ``ValueError`` or ``TypeError``, one that 64 bits cannot hold
        ``OverflowError``.
    """
    numbers = [int(v) if isinstance(v, str) else v for v in values]
    return pd.Series(numbers, index=values.index, dtype=object).astype("Int64")


def decimals(values: pd.Series) -> pd.Series:
    """
    This function converts a column to floats, each value to the nearest one.

    Args:
        values (pd.Series): An object column of numbers, numeric text and
            missing values.

    Returns:
        pd.Series: A ``float64`` column. A value that is not a number raises
        ``ValueError`` or ``TypeError``, one that no float can hold
        ``OverflowError``.
    """
    missing = values.isna()
    # Zeros in place of the missing values: beside a missing one, pandas 2
    # reads long whole numbers sent as text one unit off in the last place.
    filled = values.copy()
    filled[missing] = 0
    return pd.to_numeric(filled).astype("float64").mask(missing)


def keep_long_numbers(
    frame: pd.DataFrame, rows: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    """
    This function puts back the whole numbers pandas rounded when it built a frame.

    pandas builds a column of whole numbers with a missing value as
    ``float64``, which rounds some numbers above 2**53. Such a column becomes
    ``Int64``, or Python integers when 64 bits cannot hold one of them. Every
    other column is left as it is, one that also holds decimals included.

    Args:
        frame (pd.DataFrame): The frame pandas built from ``rows``; changed in
            place.
        rows (Sequence[Mapping[str, Any]]): The records.

    Returns:
        pd.DataFrame: ``frame``.
    """
    for name in frame.columns:
        column = frame[name]
        if column.dtype != "float64" or not (column.abs() >= EXACT).any():
            continue
        sent = cells(rows, name)
        if all(_is_whole(v) for v in sent if not _is_missing(v)):
            try:
                frame[name] = whole_numbers(sent)
            except OverflowError:
                frame[name] = sent
    return frame


def _is_missing(value: object) -> bool:
    """
    This function tells whether a JSON value stands for a missing one.

    Args:
        value (object): The value.

    Returns:
        bool: ``True`` for ``None`` and NaN.
    """
    return value is None or (isinstance(value, float) and math.isnan(value))


def _is_whole(value: object) -> bool:
    """
    This function tells whether a JSON value was sent as a whole number.

    Args:
        value (object): The value.

    Returns:
        bool: ``True`` for an integer that is not a boolean.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def read_dates(values: pd.Series, *, utc: bool = False) -> pd.Series:
    """
    This function parses a column of ISO 8601 dates, including days nanoseconds cannot hold.

    Nanosecond timestamps span 1677 to 2262. pandas 2 reads every date that
    way, and so does pandas 3 when one has more than six decimals, so
    ``9999-12-31`` or ``0001-01-01`` would fail the whole column. Such a
    column is read in microseconds; any other keeps the unit pandas gives it.

    Args:
        values (pd.Series): ISO 8601 text and missing values.
        utc (bool): Whether to return times in UTC; one without an offset
            counts as UTC.

    Returns:
        pd.Series: A ``datetime64`` column.

    Raises:
        ValueError: If a value is not an ISO 8601 date, or the dates have
            different offsets and ``utc`` is ``False``.
    """
    try:
        return pd.to_datetime(values, format="ISO8601", utc=utc)
    except pd.errors.OutOfBoundsDatetime:
        near = pd.to_datetime(values, format="ISO8601", utc=utc, errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(near):
        # pandas 2 returns objects for offsets that differ; pandas 3 raises.
        msg = "the dates have different offsets from UTC"
        raise ValueError(msg)
    far = near.isna() & values.notna()
    stamps = {value: _far_date(value, utc=utc) for value in values[far].unique()}
    zones = {str(s.tzinfo): s.tzinfo for s in stamps.values() if pd.notna(s)}
    if near.notna().any():
        zones[str(near.dt.tz)] = near.dt.tz
    if len(zones) > 1:
        msg = f"the dates have different offsets from UTC ({', '.join(sorted(zones))})"
        raise ValueError(msg)
    zone = next(iter(zones.values()), None)
    # Put together as instants in UTC, not as timestamps: pandas 2 makes
    # another date of a timestamp whose UTC time is in the year 0 or 10000
    # (``0001-01-01T00:00:00+01:00``), without an error.
    instants = near.to_numpy("datetime64[us]").copy()
    instants[far] = [stamps[value].asm8 for value in values[far]]
    dates = pd.Series(instants, index=values.index)
    return dates if zone is None else dates.dt.tz_localize("UTC").dt.tz_convert(zone)


def _far_date(value: object, *, utc: bool) -> pd.Timestamp:
    """
    This function parses one date that a column of nanoseconds could not take.

    Args:
        value (object): The text of a date, or something that is no date.
        utc (bool): Whether to return the time in UTC; one without an offset
            counts as UTC.

    Returns:
        pd.Timestamp: The date, to the microsecond; ``NaT`` for empty text.
    """
    text = str(value)
    try:
        # Refuses what is not ISO 8601, which ``pd.Timestamp`` would guess at.
        return pd.to_datetime(text, format="ISO8601", utc=utc)
    except pd.errors.OutOfBoundsDatetime:
        stamp = pd.Timestamp(_PAST_MICROSECONDS.sub(r"\1", text))
    if not utc:
        return stamp
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
