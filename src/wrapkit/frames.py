"""
This module holds the DataFrame helpers shared by the wrappers: the tidy shape, polars, periods.

The opt-in tidy shape every wrapper offers is one row per observation with the
columns ``date``, then the source's dimension columns, then ``value`` (float64)
and ``unit`` (string, ``<NA>`` when unknown). Which columns are dimensions and
where the unit comes from is the wrapper's business; :func:`tidy_frame` applies
the shared column order, dtypes and sort.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the days a date with its year last can be
import re  # For the snake_case and period-label regular expressions
import unicodedata  # For dropping accents from column names
from contextlib import suppress  # For a reading of a date that is no day
from typing import TYPE_CHECKING, Any  # For type hints and the type-only imports below

import pandas as pd  # For the tidy frames and the period timestamps

from wrapkit.incremental import _to_number  # For reading text values exactly

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence  # For the type hints of the lists

    import polars as pl  # For the return type hint of as_polars

__all__ = [
    "TIDY_VALUE_COLUMNS",
    "as_polars",
    "empty_tidy",
    "period_end",
    "period_start",
    "snake",
    "tidy_frame",
]

#: The fixed trailing columns of the tidy shape.
TIDY_VALUE_COLUMNS = ("value", "unit")


def snake(name: str, *, acronyms: bool = False) -> str:
    """
    This function converts a column name to snake_case.

    Splits camelCase boundaries and turns any run of non-alphanumeric
    characters into one underscore: ``stateDescription`` becomes
    ``state_description`` and ``area-name`` becomes ``area_name``.

    By default a run of capitals stays glued to the next word (``GDPValue``
    becomes ``gdpvalue``). With ``acronyms`` the run is kept as a word of its
    own: ``GDPValue`` becomes ``gdp_value`` and ``isCAMRelevant``
    ``is_cam_relevant``.

    Accents are dropped and German letters spelled out (``Região`` becomes
    ``regiao``, ``Größe`` and ``GRÖSSE`` ``groesse``); other letters, such as
    ``ø``, are kept.

    Args:
        name (str): The raw column name.
        acronyms (bool): Split a run of capitals from the word that follows.

    Returns:
        str: The lower-case snake_case name.
    """
    name = _plain_letters(name)
    if acronyms:
        name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    spaced = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name)
    return re.sub(r"[\W_]+", "_", spaced).strip("_").lower()


# German letters spelled out, as in "Groesse": an umlaut is its vowel plus "e".
# Other accents are just dropped.
_UMLAUT = re.compile(r"[äöüÄÖÜ]")
_SHARP_S = re.compile(r"(.?)ß")


def _spell_umlaut(match: re.Match[str]) -> str:
    """
    This function spells an umlaut as its vowel plus ``e``, or ``E`` inside a word in capitals.

    A small ``e`` between capitals would look like the end of a camelCase
    word, and ``GRÖSSE`` would become ``groe_sse``.

    Args:
        match (re.Match[str]): The umlaut, found in the whole name.

    Returns:
        str: The two letters.
    """
    letter, name, at = match[0], match.string, match.start()
    after = name[at + 1 : at + 2]
    neighbour = after if after.isalpha() else name[:at][-1:]
    capital = letter.isupper() and neighbour.isupper()
    return unicodedata.normalize("NFD", letter)[0] + ("E" if capital else "e")


def _plain_letters(name: str) -> str:
    """
    This function drops accents and spells out German letters, keeping every other character.

    Args:
        name (str): A column name.

    Returns:
        str: ``name`` without combining marks, each umlaut spelled as its
        vowel plus ``e`` and ``ß`` as ``ss``.
    """
    # An umlaut may be stored as two characters, the vowel and its dots.
    name = unicodedata.normalize("NFC", name)
    name = _SHARP_S.sub(lambda m: m[1] + ("SS" if m[1].isupper() else "ss"), name)
    name = _UMLAUT.sub(_spell_umlaut, name)
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def empty_tidy(dims: Sequence[str]) -> pd.DataFrame:
    """
    This function returns an empty frame in the tidy shape, with its dtypes.

    Args:
        dims (Sequence[str]): The dimension columns, in order.

    Returns:
        pd.DataFrame: Columns ``date``, ``dims``, ``value``, ``unit``.
    """
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            **{c: pd.Series(dtype="string") for c in dims},
            "value": pd.Series(dtype="float64"),
            "unit": pd.Series(dtype="string"),
        }
    )


def tidy_frame(frame: pd.DataFrame, dims: Sequence[str]) -> pd.DataFrame:
    """
    This function puts a frame into the tidy shape's column order, dtypes and row order.

    ``date`` becomes ``datetime64[ns]`` (``datetime64[us]`` when a date is
    before 1678 or after 2261, which nanoseconds cannot hold), the dimensions
    ``string``, ``value`` ``float64`` (unparseable values become NaN) and
    ``unit`` ``string`` with blank units as ``<NA>``. A missing ``unit``
    column is added as all ``<NA>``. Rows are sorted by the dimensions, then
    ``date`` (stable), and get a fresh index. Other columns are dropped.

    A period in ``date`` (``2024-Q2``, ``2024-M06``, the number ``2024``) is
    dated by its first day, as :func:`period_start` reads it. A label that
    function refuses raises ``ValueError`` here too, and so does a date in
    digits that does not start with its four-digit year (``01/11/2026``,
    ``26-11-01``), wherever it stands in the column: read such a column with
    ``pandas.to_datetime`` and its ``format`` first.

    A whole number in a dimension is written without decimals, ``110`` and
    not ``110.0``, however pandas stores the column: a column of whole numbers
    turns into decimals as soon as one value is missing. Text is kept as it is
    spelled.

    Args:
        frame (pd.DataFrame): A frame with ``date``, ``dims``, ``value`` and
            optionally ``unit``.
        dims (Sequence[str]): The dimension columns, in order.

    Returns:
        pd.DataFrame: The tidy frame (a new object; the input is not changed).
    """
    if frame.empty:
        return empty_tidy(dims)
    tidy = frame.copy()
    tidy["date"] = _dates(tidy["date"])
    for col in dims:
        tidy[col] = _dimension(tidy[col])
    if not pd.api.types.is_numeric_dtype(tidy["value"]):
        tidy["value"] = _to_number(_plain(tidy["value"]))
    tidy["value"] = tidy["value"].astype("float64")
    unit = (
        tidy["unit"] if "unit" in tidy.columns else pd.Series(pd.NA, index=tidy.index)
    )
    text = unit.astype("string")
    # A blank unit carries no information: treat it as missing.
    tidy["unit"] = text.mask(text.eq("").fillna(value=False))
    return (
        tidy[["date", *dims, *TIDY_VALUE_COLUMNS]]
        .sort_values([*dims, "date"], kind="stable")
        .reset_index(drop=True)
    )


def _plain(column: pd.Series) -> pd.Series:
    """
    This function turns a categorical column into the values it stands for.

    Args:
        column (pd.Series): Any column.

    Returns:
        pd.Series: The values as objects; another column unchanged.
    """
    categorical = isinstance(column.dtype, pd.CategoricalDtype)
    return column.astype(object) if categorical else column


# What pandas calls a column of numbers held as Python objects, not all whole.
_DECIMAL_OBJECTS = frozenset({"floating", "mixed-integer-float"})

# The largest whole number up to which every one has its own float.
_EXACT = 2**53


def _dimension(column: pd.Series) -> pd.Series:
    """
    This function spells a dimension as text, a whole number always without decimals.

    The spelling depends on the value alone, not on the other values of the
    column, so a code reads the same in every fetch.

    Args:
        column (pd.Series): The raw codes.

    Returns:
        pd.Series: The codes, with the dtype ``string``.
    """
    text = column.astype("string")
    if pd.api.types.is_object_dtype(column):
        if pd.api.types.infer_dtype(column, skipna=True) not in _DECIMAL_OBJECTS:
            return text
        column = pd.to_numeric(column)
    if not pd.api.types.is_float_dtype(column):
        return text
    whole = ((column % 1 == 0) & (column.abs() <= _EXACT)).fillna(value=False)
    text[whole] = column[whole].astype("int64").astype("string")
    return text


# A nanosecond count below this lies within four months of 1970, so a column
# of such numbers holds years (2024), compact dates (20240615) or a count in
# another unit, not the nanoseconds pandas takes a number for.
_NANOSECONDS_FROM = 10**16

# The shortest full date in ISO form, 2024-01-15, has ten characters.
_ISO_DAY_LENGTH = 10

# The years that fit whole into the range of nanoseconds.
_FIRST_YEAR = 1678
_LAST_YEAR = 2261


def _dates(column: pd.Series) -> pd.Series:
    """
    This function reads the ``date`` column of a tidy frame.

    pandas reads it, except where it would take a period or a number for
    something else (``201112`` for 20 November 2012, ``2024-M06`` for six
    seconds past midnight, ``2024`` for nanoseconds since 1970): a column with
    such a value is read label by label, as :func:`period_start` reads them.

    Args:
        column (pd.Series): Dates, as timestamps, text or numbers.

    Returns:
        pd.Series: The dates, as ``datetime64[ns]``, or as ``datetime64[us]``
        when a date is out of the range of nanoseconds.

    Raises:
        ValueError: If a number has decimals: ``2024.1`` may be January or
            October. If a date in digits does not start with its year.
    """
    column = _plain(column)
    if isinstance(column.dtype, pd.DatetimeTZDtype):
        return column.astype("datetime64[ns]")  # raises: the shape has no time zone
    kind = pd.api.types.infer_dtype(column, skipna=True)
    if kind == "integer" or kind in _DECIMAL_OBJECTS:
        numbers = pd.to_numeric(column)
        if numbers.abs().max() < _NANOSECONDS_FROM:
            broken = numbers[numbers.notna() & (numbers % 1 != 0)]
            if not broken.empty:
                msg = f"Cannot parse period {broken.iloc[0]}."
                raise ValueError(msg)
            return _dates_by_label(_dimension(numbers))
    elif kind == "string" or kind.startswith("mixed"):
        labels = [x for x in column.dropna().unique().tolist() if isinstance(x, str)]
        _refuse_day_or_month_first(labels)
        short = [label for label in labels if len(label) < _ISO_DAY_LENGTH]
        if kind == "string" and not all(map(_names_a_day, short)):
            return _dates_by_label(column)
        # pandas 2 finds no format in such a first date, and guesses each one.
        first = next((label for label in labels if re.search(r"\d", label)), "")
        year = _FULL_YEAR.search(first)
        if year and not _FIRST_YEAR <= int(year[0]) <= _LAST_YEAR:
            return _far_dates(column)
    try:
        return pd.to_datetime(column).astype("datetime64[ns]")
    except pd.errors.OutOfBoundsDatetime:
        return _far_dates(column)


def _dates_by_label(column: pd.Series) -> pd.Series:
    """
    This function reads a column of period labels with :func:`period_start`.

    Args:
        column (pd.Series): Labels as text; a blank one is a missing date.

    Returns:
        pd.Series: The first instant of each period.
    """
    labels = column.dropna().unique()
    starts = pd.Series(
        [_start(label) for label in labels], index=labels, dtype="datetime64[us]"
    )
    return _in_nanoseconds(column.map(starts).astype("datetime64[us]"))


def _far_dates(column: pd.Series) -> pd.Series:
    """
    This function reads a date column with a day that nanoseconds cannot hold (before 1678, after 2261).

    Args:
        column (pd.Series): Dates, as timestamps, date objects or text.

    Returns:
        pd.Series: The dates, as ``datetime64[us]`` when they need it.
    """
    text = pd.api.types.infer_dtype(column, skipna=True) == "string"
    dates = pd.to_datetime(
        column, format="ISO8601" if text else None, errors="coerce"
    ).astype("datetime64[us]")
    # pandas 2 leaves such a day out, and both leave out a date in another
    # form (15 June 1600).
    far = column.notna() & ~dates.between(pd.Timestamp.min, pd.Timestamp.max)
    read: list[Any] = [
        _start(value) if isinstance(value, str) else pd.Timestamp(value)
        for value in column[far]
    ]
    dates.loc[far] = pd.Series(read, dtype="datetime64[us]").to_numpy()
    return _in_nanoseconds(dates)


def _in_nanoseconds(dates: pd.Series) -> pd.Series:
    """
    This function gives dates the dtype of a tidy frame, if that can hold them.

    Args:
        dates (pd.Series): Dates as ``datetime64[us]``.

    Returns:
        pd.Series: The dates as ``datetime64[ns]``, or unchanged when one is
        out of its range.
    """
    try:
        return dates.astype("datetime64[ns]")
    except pd.errors.OutOfBoundsDatetime:
        return dates


def as_polars(frame: pd.DataFrame, dist: str) -> pl.DataFrame:
    """
    This function converts a pandas result to polars, importing polars lazily.

    polars is an optional extra of every wrapper, so it is only imported when a
    caller asks for ``as_polars=True``.

    Args:
        frame (pd.DataFrame): The pandas result.
        dist (str): The wrapper's distribution name, for the install hint.

    Returns:
        pl.DataFrame: ``polars.from_pandas(frame)``.

    Raises:
        ImportError: If polars is not installed.
    """
    try:
        import polars as pl  # For converting the result (an optional extra)
    except ImportError as exc:
        msg = f'polars is not installed; install it with pip install "{dist}[polars]"'
        raise ImportError(msg) from exc
    return pl.from_pandas(frame)


# A period label at year, quarter or month precision: 2024, 2024-Q2 (or
# 2024Q2), 2024-06 (or 202406) and the SDMX month 2024-M06 (or 2024M6). Other
# spellings of a month (2024-6, 2024/06, 06/2024, Jun 2024) or a quarter
# (2Q2024, 24Q2) are recognised by pandas' period parser (_other_period).
# pandas.Timestamp reads 2024-M06 as 2024-01-01 00:00:06, so that spelling must
# be caught here.
_YEAR = re.compile(r"^\s*(\d{4})\s*$")
_QUARTER = re.compile(r"^\s*(\d{4})-?Q([1-4])\s*$", re.IGNORECASE)
_MONTH = re.compile(
    r"^\s*(\d{4})(?:-?(0[1-9]|1[0-2])|-?M(0?[1-9]|1[0-2]))\s*$", re.IGNORECASE
)
# A letter on its own, as in the codes 2024-T2, 2024-S1 or M06 2024.
_LONE_LETTER = re.compile(r"(?<![^\W\d_])[^\W\d_](?![^\W\d_])")
# How to write a period, for the message about one that cannot be read.
_PERIOD_HINT = "use 2024, 2024-Q2, 2024-06 or 2024-06-03."
# The parts of a date: its numbers and the name of its month.
_DATE_PART = re.compile(r"\d+|[^\W\d_]{3,}")
# A date in digits that does not start with its year, 01/11/2026 or 26-11-01, also
# after a weekday or a time of day (10:00, 10 AM). A label with its year first is
# dropped at once, which keeps a long column fast.
_DAY_OR_MONTH_FIRST = re.compile(
    r"^(?!\d{4})\s*(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\W+"
    r"|\d+:[\d:.]+[^\w:.]\W*|\d+(?::[\d:.]+)?\s*[ap]m\W+)*"
    r"\d{1,2}[^\w:]+\d{1,2}[^\w:]+\d",
    re.IGNORECASE,
)
# A day in digits with its four-digit year last, 30/11/2026 or 30.11.2026 12:00.
_YEAR_LAST = re.compile(r"^\s*(\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?![^\s,T])")
# A date written without separators at the start of a label, 20240615, also with
# its time of day, 202406151230 or 20240615123045.
_COMPACT_DAY = re.compile(r"^\s*\d{8}(?:\d{4}|\d{6})?(?!\d)")
# pandas reads no year before this from two digits.
_TWO_DIGIT_YEARS = 1900
# A year with all its digits, 0900 or 20240615.
_FULL_YEAR = re.compile(r"(?<!\d)\d{4}")


def _span(label: str) -> tuple[pd.Timestamp, int] | None:
    """
    This function returns the start of a year, quarter or month label and its length.

    Args:
        label (str): The period label.

    Returns:
        tuple[pd.Timestamp, int] | None: The first day and the number of
        months, or ``None`` when ``label`` is not at one of those precisions.
    """
    if m := _YEAR.match(label):
        return pd.Timestamp(year=int(m[1]), month=1, day=1), 12
    if m := _QUARTER.match(label):
        return pd.Timestamp(year=int(m[1]), month=3 * int(m[2]) - 2, day=1), 3
    if m := _MONTH.match(label):
        return pd.Timestamp(year=int(m[1]), month=int(m[2] or m[3]), day=1), 1
    return _other_period(label)


def _other_period(label: str) -> tuple[pd.Timestamp, int] | None:
    """
    This function returns the first day of a quarter or month label in another spelling, and its length.

    ``2024-6``, ``2024/06``, ``06/2024``, ``2024.06`` and ``Jun 2024`` name a
    month, ``2Q2024`` a quarter; :func:`pandas.Timestamp` would read each as
    the period's first day, so an end bound would stop there.
    :class:`pandas.Period` infers the precision instead (a full date stays a
    day). It skips a ``T`` or an ``M`` it does not expect, so it would take
    ``2024-T2``, a second quarter or four months in several languages, for
    February: a month with a letter code is not accepted. Neither is one
    without a year, which pandas puts in the year 1.

    Args:
        label (str): The period label.

    Returns:
        tuple[pd.Timestamp, int] | None: The first day and the number of
        months, or ``None`` when the label is no quarter or month.
    """
    try:
        period = pd.Period(label.strip())
    except (ValueError, TypeError):
        return None
    if not isinstance(period, pd.Period) or not _has_year(label, period.year):
        return None  # NaT (an empty label), or a month without a year
    if period.freqstr.startswith("Q"):
        return pd.Timestamp(year=period.year, month=period.month - 2, day=1), 3
    if period.freqstr == "M" and not _LONE_LETTER.search(label):
        return pd.Timestamp(year=period.year, month=period.month, day=1), 1
    return None


def _has_year(label: str, year: int) -> bool:
    """
    This function tells whether pandas found the year it returned in the label.

    It puts a label without one in the year 1, and reads two digits as a year
    after 1900.

    Args:
        label (str): The label.
        year (int): The year pandas read.

    Returns:
        bool: False when the year is made up.
    """
    return year > 0 and (year >= _TWO_DIGIT_YEARS or bool(_FULL_YEAR.search(label)))


def _refuse_day_or_month_first(labels: Iterable[str]) -> None:
    """
    This function raises for a date in digits that does not start with its year.

    ``01/11/2026`` is 1 November in most countries and 11 January in some.
    pandas reads the month first, except where that is no month
    (``13/11/2026``), so the days of one series would change their order. It
    reads ``26-11-01`` that way too, as 26 November 2001.

    Args:
        labels (Iterable[str]): The labels.

    Raises:
        ValueError: If one of them is such a date.
    """
    for label in filter(_DAY_OR_MONTH_FIRST.match, labels):
        msg = (
            f"Cannot parse period {label!r}: a date in digits must start with its "
            f"four-digit year, as in 2026-11-01. To read a column in another order, "
            f"give the order: pandas.to_datetime(column, format='%d/%m/%Y')."
        )
        raise ValueError(msg)


def _year_first(label: str) -> str:
    """
    This function writes a day in digits with its year first, if the label can only be that one day.

    It is for a single label. The days of a column must all have their year
    first, since ``13/11/2026`` says nothing about ``12/11/2026`` beside it.

    Args:
        label (str): The label.

    Returns:
        str: ``2026-11-30`` for ``30/11/2026`` and ``11/30/2026``, with the time
        of day if there is one. ``01/11/2026``, ``31/02/2026`` and any other
        label are returned as they are.
    """
    found = _YEAR_LAST.match(label)
    if found is None:
        return label
    first, second, year = int(found[1]), int(found[3]), int(found[4])
    days = set()
    for month, day in ((first, second), (second, first)):
        with suppress(ValueError):
            days.add(dt.date(year, month, day))
    if len(days) != 1:
        return label
    return f"{days.pop().isoformat()}{label[found.end() :]}"


def _names_a_day(label: str) -> bool:
    """
    This function tells whether a label holds a day, a month and a year, or no number at all (``today``).

    Args:
        label (str): The label.

    Returns:
        bool: False for ``06/24``, ``Jun-24`` or ``M06 2024``, in which
        :func:`pandas.Timestamp` takes a number for something it is not.
    """
    parts = _DATE_PART.findall(label)
    if bool(_COMPACT_DAY.match(label)) or not any(part.isdigit() for part in parts):
        return True
    return len(parts) >= len(("day", "month", "year"))


def period_start(label: str) -> pd.Timestamp:
    """
    This function returns the first instant of a period label.

    Args:
        label (str): ``2024``, ``2024-Q2`` or ``2Q2024``, a month
            (``2024-06``, ``2024-6``, ``06/2024``, ``Jun 2024``, ``2024-M06``)
            or a date :func:`pandas.Timestamp` parses (``2024-06-15``,
            ``2024-06-15T12:00``).

    Returns:
        pd.Timestamp: The start of the period. An unparseable label raises
        ``ValueError``, and so does one that does not say its year and period
        for certain: ``06/24``, ``Jun-24``, ``Jun``, or a code other than
        ``Q`` and ``M`` such as ``2024-T2`` and ``2024-S1``. A date in digits
        must start with its four-digit year, or end with it and have one
        reading: ``30/11/2026`` and ``11/30/2026`` are 30 November, while
        ``01/11/2026`` and ``26-11-01`` raise. :func:`tidy_frame` refuses all
        four, because one column can hold both kinds.

    Raises:
        ValueError: If the label is blank.
    """
    start = _start(_year_first(label))
    if pd.isna(start):
        msg = f"Cannot parse period {label!r}; {_PERIOD_HINT}"
        raise ValueError(msg)
    return start


def period_end(label: str) -> pd.Timestamp:
    """
    This function returns the exclusive end of a period label: an end bound covers its period.

    The shared "end" rule: ``end="2024"`` means up to the end of 2024, so the
    exclusive bound is 2025-01-01; ``2024-Q2`` ends at 2024-07-01 and
    ``2024-06`` at 2024-07-01. A full date or timestamp is returned as given:
    the wrapper decides whether a day bound is inclusive.

    Args:
        label (str): A period label (see :func:`period_start`).

    Returns:
        pd.Timestamp: The first instant after a year, quarter or month label,
        or the parsed timestamp itself. A label :func:`period_start` refuses
        raises ``ValueError``.

    Raises:
        ValueError: If the period ends after the year 9999, the last one a
            timestamp can hold.
    """
    span = _span(label)
    if span is None:
        return period_start(label)
    try:
        return span[0] + pd.DateOffset(months=span[1])
    except (ValueError, OverflowError) as exc:
        msg = f"Cannot parse period {label!r}: it ends after the year 9999."
        raise ValueError(msg) from exc


def _start(label: str) -> pd.Timestamp:
    """
    This function returns the first instant of a period label, or of the date it names.

    Args:
        label (str): The label.

    Returns:
        pd.Timestamp: The start, or ``NaT`` for a blank label.

    Raises:
        ValueError: If pandas cannot parse the label, or would make up a part
            of the date.
    """
    if span := _span(label):
        return span[0]
    _refuse_day_or_month_first([label])
    msg = f"Cannot parse period {label!r}; {_PERIOD_HINT}"
    try:
        value = pd.Timestamp(label.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(msg) from exc
    if pd.isna(value):
        return value
    if not (_names_a_day(label) and _has_year(label, value.year)):
        raise ValueError(msg)
    return value
