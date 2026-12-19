"""
This module handles incremental updates of a long extract: it finds new or revised rows and upserts them.

Each wrapper's ``new_observations`` and ``update_csv`` reduce to three steps:
read what is already stored (:func:`read_existing`), pick the fresh rows that
are new or revised (:func:`select_new`), and merge them in
(:func:`upsert`). Keys are compared as text, so a CSV round-trip that changed
their dtypes (``"01"`` read back as ``1``, a date read back as text) does not
defeat the match, and two missing values count as equal.

By default a revised value replaces the stored one. For research that needs
the data as it was known at the time (real-time or vintage datasets: GDP,
trade or price series that statistics offices revise after publication),
``upsert(..., revisions="keep")`` keeps every value ever fetched, each row
stamped with the ``vintage`` (the time it was fetched) at which it first
appeared. Successive updates of one CSV then build a vintage dataset even for
a source that publishes none. :func:`as_of` rebuilds the data as known at a
given time, and :func:`revision_report` lists each revision with its previous
value and the change.
"""

from __future__ import annotations  # For postponed evaluation of annotations

from pathlib import Path  # For the CSV path of a prior extract
from typing import (
    TYPE_CHECKING,
    Literal,
)  # For the type-only imports and the revisions mode

import pandas as pd  # For the frames, the CSV reader and date parsing

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence  # For type hints of column lists

__all__ = [
    "VINTAGE",
    "as_of",
    "key_strings",
    "read_existing",
    "revision_report",
    "select_new",
    "upsert",
]

#: The default name of the column that stamps each kept row with its vintage.
VINTAGE = "vintage"

# How a vintage is written: ISO 8601 in UTC, to the second.
_VINTAGE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# A whole number spelled as a decimal ("110.0", "-3.00"); group 1 is "110".
_WHOLE_DECIMAL = r"^([+-]?\d+)\.0+$"


def key_strings(
    frame: pd.DataFrame,
    key_cols: Sequence[str],
    *,
    date_cols: Iterable[str] = ("date",),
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

    Args:
        frame (pd.DataFrame): A fetched or stored frame.
        key_cols (Sequence[str]): The identifying columns.
        date_cols (Iterable[str]): Key columns holding dates.

    Returns:
        pd.DataFrame: The key columns as plain strings, same index as ``frame``.
    """
    dates = set(date_cols)
    columns: dict[str, pd.Series] = {}
    for col in key_cols:
        series = frame[col]
        if col in dates:
            series = _date_text(series)
        text = series.astype("string").fillna("")
        if col not in dates:
            text = text.str.replace(_WHOLE_DECIMAL, r"\1", regex=True)
        columns[col] = text.astype(str)
    # Built in one go: adding many columns one by one fragments the frame.
    return pd.DataFrame(columns, index=frame.index)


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
    stamps = pd.to_datetime(series, format="ISO8601", utc=True)
    text = stamps.dt.strftime("%Y-%m-%dT%H:%M:%S")
    nanos = stamps.dt.microsecond * 1000 + stamps.dt.nanosecond
    fraction = (nanos.fillna(0) != 0).to_numpy()
    if fraction.any():
        digits = [f".{int(n):09d}".rstrip("0") for n in nanos[fraction]]
        text = text.where(~fraction, text + pd.Series(digits, text.index[fraction]))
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
        columns and a fresh index.
    """
    if existing.empty:
        return fresh
    dates = tuple(date_cols)
    prior_cols = [c for c in value_cols if c in existing.columns]
    renamed = {c: f"_prev_{c}" for c in prior_cols}
    columns = dict(key_strings(fresh, key_cols, date_cols=dates).items())
    columns.update((col, fresh[col]) for col in prior_cols)
    # Built in one go: wide frames have hundreds of value columns, and adding
    # them one by one makes pandas warn about a fragmented frame.
    left = pd.DataFrame(columns, index=fresh.index)
    stored = dict(key_strings(existing, key_cols, date_cols=dates).items())
    stored.update((renamed[col], existing[col]) for col in prior_cols)
    prior = pd.DataFrame(stored, index=existing.index).drop_duplicates(
        subset=key_cols, keep="last"
    )
    merged = left.merge(prior, on=key_cols, how="left", indicator=True)
    selected = merged["_merge"] == "left_only"
    if include_revisions:
        for col in prior_cols:
            now, prev = merged[col], merged[f"_prev_{col}"]
            # ``<NA>`` against a value compares as ``<NA>`` in nullable dtypes;
            # count it as a difference so the mask stays boolean.
            equal = (now == prev).astype("boolean").fillna(value=False).astype(bool)
            same = equal | (now.isna() & prev.isna())
            selected |= (merged["_merge"] == "both") & ~same
    return fresh[selected.to_numpy()].reset_index(drop=True)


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


def upsert(  # ruff: ignore[too-many-arguments] - keyword-only options
    existing: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    sort_cols: Sequence[str] | None = None,
    *,
    date_cols: Iterable[str] = ("date",),
    numeric_cols: Iterable[str] = (),
    revisions: Literal["replace", "keep"] = "replace",
    vintage: str | pd.Timestamp | None = None,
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
    any of its other columns differs from the latest stored row of the key
    (compared as text, as keys are, so a CSV round trip is no revision); an
    unchanged row adds nothing, so the frame grows only by what the source
    changed. Stored rows without a vintage (an extract written before
    revisions were kept) count as older than any vintage. Rows are sorted by
    ``sort_cols``, then by vintage. A key that ``fresh`` no longer holds keeps
    its rows: a deletion at the source is not recorded.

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
            overwrites a revised row; ``"keep"`` keeps every vintage.
        vintage (str | pd.Timestamp | None): With ``"keep"``, when ``fresh``
            was fetched (a naive time is taken as UTC); now when ``None``.
            Written as ``YYYY-MM-DDTHH:MM:SSZ``.
        vintage_col (str): With ``"keep"``, the column holding the vintage.

    Returns:
        pd.DataFrame: The merged rows with a fresh index.

    Raises:
        ValueError: If ``revisions`` is neither mode, if ``vintage`` is not a
            time, if ``vintage_col`` is a key column, or if a stored row's
            vintage is later than ``vintage`` (the order of vintages would
            no longer be the order they were fetched in).
    """
    if revisions not in {"replace", "keep"}:
        msg = f"revisions must be 'replace' or 'keep', got {revisions!r}."
        raise ValueError(msg)
    dates = tuple(date_cols)
    order_cols = list(key_cols if sort_cols is None else sort_cols)
    if revisions == "replace":
        combined = pd.concat([existing, fresh], ignore_index=True)
        keys = key_strings(combined, key_cols, date_cols=dates)
        combined = combined[~keys.duplicated(keep="last").to_numpy()]
        return _sorted(combined, fresh, order_cols, dates, numeric_cols)
    if vintage_col in key_cols:
        msg = f"vintage_col {vintage_col!r} cannot be a key column."
        raise ValueError(msg)
    stamp = _vintage_text(vintage)
    stored = existing.copy()
    if vintage_col not in stored.columns:
        stored[vintage_col] = pd.Series(pd.NA, index=stored.index, dtype="string")
    known = _vintage_times(stored[vintage_col])
    if known.notna().any() and known.max() > pd.Timestamp(stamp):
        msg = (
            f"The stored rows hold vintage {known.max():{_VINTAGE_FORMAT}}, "
            f"later than {stamp}; vintages must be added in the order they "
            "were fetched."
        )
        raise ValueError(msg)
    added = _changed_rows(stored, fresh, key_cols, dates, vintage_col)
    added[vintage_col] = stamp
    combined = pd.concat([stored, added], ignore_index=True)
    return _sorted(combined, fresh, [*order_cols, vintage_col], dates, numeric_cols)


def _vintage_text(vintage: str | pd.Timestamp | None) -> str:
    """
    This function writes a vintage as ``YYYY-MM-DDTHH:MM:SSZ`` in UTC.

    Args:
        vintage (str | pd.Timestamp | None): A time (naive means UTC), or
            ``None`` for now.

    Returns:
        str: The vintage.

    Raises:
        ValueError: If ``vintage`` is not a time.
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
    moment = (
        moment.tz_localize("UTC") if moment.tzinfo is None else moment.tz_convert("UTC")
    )
    return moment.strftime(_VINTAGE_FORMAT)


def _vintage_times(values: pd.Series) -> pd.Series:
    """
    This function reads a vintage column as UTC times; missing vintages stay missing.

    Args:
        values (pd.Series): Vintages as text or timestamps.

    Returns:
        pd.Series: UTC timestamps.
    """
    return pd.to_datetime(values, format="ISO8601", utc=True)


def _changed_rows(
    stored: pd.DataFrame,
    fresh: pd.DataFrame,
    key_cols: Sequence[str],
    dates: tuple[str, ...],
    vintage_col: str,
) -> pd.DataFrame:
    """
    This function returns the fresh rows whose key is new or whose values differ from the latest stored ones.

    Args:
        stored (pd.DataFrame): The stored rows, with a vintage column.
        fresh (pd.DataFrame): The fresh rows; on a repeated key the last wins.
        key_cols (Sequence[str]): The identifying columns.
        dates (tuple[str, ...]): Columns holding dates.
        vintage_col (str): The vintage column, never compared.

    Returns:
        pd.DataFrame: A copy of the rows to add, without a vintage column.
    """
    fresh = fresh.drop(columns=[vintage_col], errors="ignore")
    fresh_keys = key_strings(fresh, key_cols, date_cols=dates)
    fresh = fresh[~fresh_keys.duplicated(keep="last").to_numpy()]
    if stored.empty:
        return fresh.copy()
    order = _vintage_times(stored[vintage_col]).sort_values(
        na_position="first", kind="stable"
    )
    ordered = stored.loc[order.index]
    latest_keys = key_strings(ordered, key_cols, date_cols=dates)
    latest = ordered[~latest_keys.duplicated(keep="last").to_numpy()]
    value_cols = [c for c in fresh.columns if c not in key_cols]
    compared = [*key_cols, *value_cols]
    missing = [c for c in value_cols if c not in latest.columns]
    if missing:
        # A column the stored rows lack holds no value yet: any fresh value
        # in it is a change.
        blank = pd.DataFrame(
            {c: pd.Series(pd.NA, index=latest.index, dtype="string") for c in missing}
        )
        latest = pd.concat([latest, blank], axis=1)
    # Values are compared as text, like keys: 110 and 110.0, or a date and
    # its ISO text after a CSV round trip, are the same value.
    now = key_strings(fresh, compared, date_cols=dates)
    then = key_strings(latest, compared, date_cols=dates)
    then = then.rename(columns={c: f"_then_{c}" for c in value_cols})
    merged = now.reset_index().merge(
        then, on=list(key_cols), how="left", indicator=True
    )
    changed = merged["_merge"] == "left_only"
    for col in value_cols:
        changed |= merged[col] != merged[f"_then_{col}"]
    return fresh.loc[merged.loc[changed.to_numpy(), "index"]].copy()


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
                combined[col] = pd.to_datetime(combined[col], format="ISO8601")
            else:
                # Stored text has mixed offsets across a DST change: read it
                # as UTC, then put it back into the fresh column's zone.
                stamps = pd.to_datetime(combined[col], format="ISO8601", utc=True)
                combined[col] = stamps.dt.tz_convert(zone)
    sort_keys = key_strings(combined, order_cols, date_cols=dates)
    for col in set(numeric_cols).intersection(order_cols):
        sort_keys[col] = pd.to_numeric(combined[col], errors="coerce")
    order = sort_keys.sort_values(list(order_cols), kind="stable").index
    return combined.loc[order].reset_index(drop=True)


def as_of(
    frame: pd.DataFrame,
    key_cols: Sequence[str],
    when: str | pd.Timestamp | None = None,
    *,
    vintage_col: str = VINTAGE,
    date_cols: Iterable[str] = ("date",),
) -> pd.DataFrame:
    """
    This function returns the data as it was known at ``when``: each key's latest row by then.

    Rows without a vintage count as older than any vintage, so they are
    always known. A key whose first vintage is later than ``when`` is left
    out.

    Args:
        frame (pd.DataFrame): Rows kept by ``upsert(..., revisions="keep")``.
        key_cols (Sequence[str]): The identifying columns.
        when (str | pd.Timestamp | None): The time (naive means UTC); the
            latest vintage of every key when ``None``.
        vintage_col (str): The column holding the vintage.
        date_cols (Iterable[str]): Key columns holding dates.

    Returns:
        pd.DataFrame: One row per key, in ``frame``'s order, with a fresh
        index; the vintage column says which vintage each row comes from.

    Raises:
        ValueError: If ``when`` is not a time.
    """  # ruff: ignore[docstring-extraneous-exception] - raised by _vintage_text
    times = _vintage_times(frame[vintage_col])
    known = frame
    if when is not None:
        cutoff = pd.Timestamp(_vintage_text(when))
        known = frame[(times.isna() | (times <= cutoff)).to_numpy()]
        times = times[known.index]
    order = times.sort_values(na_position="first", kind="stable").index
    keys = key_strings(known.loc[order], key_cols, date_cols=date_cols)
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
        was fetched), ``previous`` and ``revised`` (the value before and
        after) and ``change`` (``revised - previous`` where both are numbers,
        else missing), ordered by key and vintage; empty with those columns
        when nothing was revised. A row that changed only in other columns
        is not listed.
    """
    dates = tuple(date_cols)
    times = _vintage_times(frame[vintage_col])
    order = times.sort_values(na_position="first", kind="stable").index
    ordered = frame.loc[order]
    keys = key_strings(ordered, key_cols, date_cols=dates)
    group = keys.apply(tuple, axis=1)
    text = key_strings(ordered, [value_col], date_cols=dates)[value_col]
    previous_text = text.groupby(group.to_numpy()).shift()
    revised = previous_text.notna() & (text != previous_text)
    previous = ordered[value_col].groupby(group.to_numpy()).shift()
    report = ordered.loc[revised, [*key_cols, vintage_col]].copy()
    report["previous"] = previous[revised]
    report["revised"] = ordered.loc[revised, value_col]
    before = pd.to_numeric(report["previous"], errors="coerce")
    after = pd.to_numeric(report["revised"], errors="coerce")
    report["change"] = after - before
    sort = key_strings(report, [*key_cols, vintage_col], date_cols=dates)
    return report.loc[
        sort.sort_values(list(sort.columns), kind="stable").index
    ].reset_index(drop=True)
