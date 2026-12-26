"""This module tests :mod:`wrapkit.frames`."""

from __future__ import annotations  # For postponed evaluation of annotations

import builtins  # For patching __import__ to hide polars
import datetime as dt  # For date columns that hold date objects
import math  # For values with 16 and 17 digits
import time  # For bounding the run time of snake
import unicodedata  # For names whose umlauts are stored as two characters
from typing import TYPE_CHECKING, Any, Literal  # For type hints

import pandas as pd  # For the input frames and the expected timestamps
import pytest  # For parametrize, raises and monkeypatch

from wrapkit import frames  # For the module under test
from wrapkit.incremental import update_frame  # For storing two tidy fetches

if TYPE_CHECKING:
    from pathlib import Path  # For type hints


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("stateDescription", "state_description"),
        ("area-name", "area_name"),
        ("  Value (USD) ", "value_usd"),
        ("already_snake", "already_snake"),
    ],
)
def test_snake(raw: str, expected: str) -> None:
    """This function checks that names become snake_case."""
    assert frames.snake(raw) == expected


@pytest.mark.parametrize(
    ("raw", "default", "with_acronyms"),
    [
        ("GDPValue", "gdpvalue", "gdp_value"),
        ("isCAMRelevant", "is_camrelevant", "is_cam_relevant"),
        ("tpTsoGCVMin", "tp_tso_gcvmin", "tp_tso_gcv_min"),
        ("pointKey", "point_key", "point_key"),
        ("ID", "id", "id"),
    ],
)
def test_snake_acronyms(raw: str, default: str, with_acronyms: str) -> None:
    """This function checks that acronyms stay glued by default and that ``acronyms=True`` splits them off."""
    assert frames.snake(raw) == default
    assert frames.snake(raw, acronyms=True) == with_acronyms


def test_snake_acronyms_takes_linear_time() -> None:
    """This function checks that a long run of capitals does not take minutes (it was quadratic)."""
    start = time.perf_counter()
    assert frames.snake("A" * 200_000, acronyms=True) == "a" * 200_000
    assert time.perf_counter() - start < 30


def test_empty_tidy_dtypes() -> None:
    """This function checks that the empty shape has the tidy columns and dtypes."""
    empty = frames.empty_tidy(["area", "variable"])
    assert list(empty.columns) == ["date", "area", "variable", "value", "unit"]
    assert str(empty["date"].dtype) == "datetime64[ns]"
    assert str(empty["area"].dtype) == "string"
    assert str(empty["value"].dtype) == "float64"


def test_tidy_frame_orders_casts_and_sorts() -> None:
    """This function checks that columns, dtypes and sort order follow the shared shape."""
    raw = pd.DataFrame(
        {
            "extra": [1, 2, 3],
            "value": ["1.5", "x", 3],
            "area": ["B", "A", "A"],
            "date": ["2024-02-01", "2024-02-01", "2024-01-01"],
            "unit": ["MW", "", None],
        }
    )
    tidy = frames.tidy_frame(raw, ["area"])
    assert list(tidy.columns) == ["date", "area", "value", "unit"]
    assert tidy["area"].tolist() == ["A", "A", "B"]
    assert tidy["date"].dt.strftime("%Y-%m").tolist() == [
        "2024-01",
        "2024-02",
        "2024-02",
    ]
    assert tidy["value"].isna().tolist() == [False, True, False]
    assert tidy["unit"].isna().tolist() == [True, True, False]
    assert raw.columns[0] == "extra"  # input untouched


def test_tidy_frame_adds_missing_unit_and_handles_empty() -> None:
    """This function checks that a missing unit column is all <NA> and that an empty input gives the empty shape."""
    tidy = frames.tidy_frame(
        pd.DataFrame({"date": ["2024"], "k": ["a"], "value": [1]}), ["k"]
    )
    assert tidy["unit"].isna().all()
    assert frames.tidy_frame(pd.DataFrame(), ["k"]).columns.tolist() == [
        "date",
        "k",
        "value",
        "unit",
    ]


def test_as_polars() -> None:
    """This function checks that a pandas frame converts to polars."""
    out = frames.as_polars(pd.DataFrame({"a": [1, 2]}), "x-api")
    assert out.shape == (2, 1)


def test_as_polars_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that the error names the wrapper's extra when polars is missing."""
    real_import = builtins.__import__

    def _no_polars(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "polars":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_polars)
    with pytest.raises(ImportError, match=r'pip install "x-api\[polars\]"'):
        frames.as_polars(pd.DataFrame(), "x-api")


@pytest.mark.parametrize(
    ("label", "start", "end"),
    [
        ("2024", "2024-01-01", "2025-01-01"),
        ("2024-Q2", "2024-04-01", "2024-07-01"),
        ("2024q4", "2024-10-01", "2025-01-01"),
        ("2024-06", "2024-06-01", "2024-07-01"),
        ("202412", "2024-12-01", "2025-01-01"),
        # Other month spellings cover the whole month, not its first day.
        ("2024-6", "2024-06-01", "2024-07-01"),
        ("2024/06", "2024-06-01", "2024-07-01"),
        ("06/2024", "2024-06-01", "2024-07-01"),
        ("2024.12", "2024-12-01", "2025-01-01"),
        ("Jun 2024", "2024-06-01", "2024-07-01"),
        (" june 2024 ", "2024-06-01", "2024-07-01"),
        ("2024-06-15", "2024-06-15", "2024-06-15"),
        (" 2024-06-15T12:30 ", "2024-06-15 12:30", "2024-06-15 12:30"),
    ],
)
def test_period_bounds(label: str, start: str, end: str) -> None:
    """This function checks that year, quarter and month labels cover their whole period."""
    assert frames.period_start(label) == pd.Timestamp(start)
    assert frames.period_end(label) == pd.Timestamp(end)


@pytest.mark.parametrize("label", ["soon", "", "  ", "2024-13", "13/2024"])
def test_period_bad_label(label: str) -> None:
    """This function checks that unparseable labels raise ValueError."""
    with pytest.raises(ValueError, match="Cannot parse period"):
        frames.period_end(label)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Região", "regiao"),
        ("Größe Einheit", "groesse_einheit"),
        ("Bevölkerung (Männer)", "bevoelkerung_maenner"),
        ("Søren", "søren"),
        ("ÜberGröße", "ueber_groesse"),
    ],
)
def test_snake_non_ascii(raw: str, expected: str) -> None:
    """This function checks that accents are dropped and umlauts spelled out, not turned into underscores."""
    assert frames.snake(raw) == expected


@pytest.mark.parametrize("label", ["2024-M06", "2024M06", "2024-M6", "2024m6"])
def test_sdmx_month_labels(label: str) -> None:
    """This function checks that the SDMX month spelling is a whole month, not 2024-01-01 00:00:06."""
    assert frames.period_start(label) == pd.Timestamp("2024-06-01")
    assert frames.period_end(label) == pd.Timestamp("2024-07-01")


@pytest.mark.parametrize("label", ["2024-M13", "2024-M00"])
def test_sdmx_month_out_of_range_is_an_error(label: str) -> None:
    """This function checks that a month number outside 1-12 is not silently read as a time of day."""
    with pytest.raises(ValueError, match="Cannot parse period"):
        frames.period_start(label)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("GRÖSSE", "groesse"),
        ("LÄNDER", "laender"),
        ("ÜBERSCHUSS", "ueberschuss"),
        ("SPEISEMENÜ", "speisemenue"),
        ("GRÖßE", "groesse"),
        ("BEVÖLKERUNG_GESAMT", "bevoelkerung_gesamt"),
        ("REGIÃO", "regiao"),
        ("Größe", "groesse"),
    ],
)
@pytest.mark.parametrize("acronyms", [False, True])
@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_snake_german_words(
    raw: str, expected: str, acronyms: bool, form: Literal["NFC", "NFD"]
) -> None:
    """This function checks that a German word in capitals stays one word, whichever way its umlaut is stored."""
    name = unicodedata.normalize(form, raw)
    assert frames.snake(name, acronyms=acronyms) == expected


def test_snake_umlaut_before_small_letters_starts_a_word() -> None:
    """This function checks that a capital umlaut still starts a camelCase word."""
    assert frames.snake("preisÄnderung") == "preis_aenderung"
    assert frames.snake("EUÖffnung", acronyms=True) == "eu_oeffnung"


@pytest.mark.parametrize(
    ("label", "start", "end"),
    [
        ("2Q2024", "2024-04-01", "2024-07-01"),
        ("4Q-2024", "2024-10-01", "2025-01-01"),
        ("1Q24", "2024-01-01", "2024-04-01"),
        ("24Q2", "2024-04-01", "2024-07-01"),
        # A date with a day keeps its reading, also with a two-digit year.
        ("20240615", "2024-06-15", "2024-06-15"),
        ("15 Jun 24", "2024-06-15", "2024-06-15"),
        ("15-Jun-24", "2024-06-15", "2024-06-15"),
        ("15Jun2024", "2024-06-15", "2024-06-15"),
        ("Jun 15, 2024", "2024-06-15", "2024-06-15"),
        ("0001-06-24", "0001-06-24", "0001-06-24"),
    ],
)
def test_period_other_spellings(label: str, start: str, end: str) -> None:
    """This function checks that a quarter written year last is a whole quarter and that full dates are read as before."""
    assert frames.period_start(label) == pd.Timestamp(start)
    assert frames.period_end(label) == pd.Timestamp(end)


@pytest.mark.parametrize(
    "label",
    [
        "2024-T2",
        "2024T4",
        "2024 T2",
        "T2 2024",
        "2T2024",
        "M06 2024",
        "M01-2024",
        "Jun-24",
        "24 Jun",
        "06/24",
        "01/24",
        "Jun",
        "T2",
        "12:30",
        "2024,06",
        "-2024",
    ],
)
def test_period_unclear_label_is_an_error(label: str) -> None:
    """This function checks that a label without a clear year and period is refused, not read as another date."""
    for read in (frames.period_start, frames.period_end):
        with pytest.raises(ValueError, match="Cannot parse period"):
            read(label)
    with pytest.raises(ValueError, match="Cannot parse period"):
        frames.tidy_frame(
            pd.DataFrame({"date": [label], "k": ["a"], "value": [1.0]}), ["k"]
        )


def test_the_error_for_a_period_shows_how_to_write_one() -> None:
    """This function checks the message for a label that cannot be read, or only with a made-up part."""
    for label in ("240815", "Jun 15", "soon", ""):
        with pytest.raises(
            ValueError, match="use 2024, 2024-Q2, 2024-06 or 2024-06-03"
        ):
            frames.period_start(label)


def test_period_today() -> None:
    """This function checks that ``today``, which pandas reads as the current time, still works as a bound."""
    day = pd.Timestamp.now().normalize()
    assert frames.period_start("today").normalize() in {day, day + pd.Timedelta("1D")}


@pytest.mark.parametrize("label", ["9999", "9999-Q4", "9999-12"])
def test_period_last_year(label: str) -> None:
    """This function checks that a period of the year 9999 has a start, and an end that is refused with its label."""
    assert frames.period_start(label).year == 9999
    with pytest.raises(ValueError, match=f"Cannot parse period '{label}'"):
        frames.period_end(label)


def _tidy_dates(dates: Any) -> pd.Series:
    """
    This function returns the ``date`` column :func:`~wrapkit.frames.tidy_frame` makes, in the rows' order.

    Args:
        dates (Any): The raw dates.

    Returns:
        pd.Series: The dates.
    """
    order = [f"{n:03d}" for n in range(len(dates))]
    raw = pd.DataFrame({"date": dates, "k": order, "value": 1.0})
    return frames.tidy_frame(raw, ["k"])["date"]


@pytest.mark.parametrize(
    ("dates", "expected"),
    [
        (["201112", "200106"], ["2011-12-01", "2001-06-01"]),
        (["2024-M06", "2024-M07"], ["2024-06-01", "2024-07-01"]),
        (["2Q2024", "3Q2024"], ["2024-04-01", "2024-07-01"]),
        (["2024-Q2", None, ""], ["2024-04-01", None, None]),
        ([2023, 2024], ["2023-01-01", "2024-01-01"]),
        ([2023, None], ["2023-01-01", None]),
        ([202406, 202407], ["2024-06-01", "2024-07-01"]),
        ([20240615, 20240616], ["2024-06-15", "2024-06-16"]),
        (["2024", "2024-06-15"], ["2024-01-01", "2024-06-15"]),
        # With the time of day, and next to a shorter label.
        ([202406150000, None], ["2024-06-15", None]),
        ([20240615000000, 20240616], ["2024-06-15", "2024-06-16"]),
        (["202406150000", "202406"], ["2024-06-15", "2024-06-01"]),
        (["2024-01-13", "nan", ""], ["2024-01-13", None, None]),
        ([dt.date(2024, 1, 13), None], ["2024-01-13", None]),
        # Nanoseconds since 1970, which is how pandas reads a large number.
        ([1_717_200_000_000_000_000, 0], ["2024-06-01", "1970-01-01"]),
    ],
)
def test_tidy_frame_dates(dates: list[Any], expected: list[str | None]) -> None:
    """This function checks that a date column of period labels, numbers or dates is read as ``period_start`` reads it."""
    for column in (dates, pd.Series(dates, dtype=object)):
        got = _tidy_dates(column)
        assert got.dtype == "datetime64[ns]"
        assert got.tolist() == pd.to_datetime(pd.Series(expected)).tolist()


@pytest.mark.parametrize(
    "label",
    [
        "01/11/2026",
        "01-11-2026",
        "01.11.2026",
        "1/2/2026",
        "01, 11, 2026",
        "01/11/26",
        "26-11-01",
        "01/11/2026 10:00",
        "Sun 01/11/2026",
        "10:00 01/11/2026",
        "10:00 AM 01/11/2026",
        "10 am, 01/11/2026",
        "Sun 10:00 01/11/2026",
        # No day, or a year in two digits.
        "31/02/2026",
        "13/13/2026",
        "30-11-26",
        "30/11/26 12:00",
        # Two separators, or something other than a time after the year.
        "30/11.2026",
        "30/11/2026/5",
    ],
)
def test_day_or_month_first_is_an_error(label: str) -> None:
    """This function checks that a date in digits that does not start with its year is refused, with the form to use."""
    for read in (
        frames.period_start,
        frames.period_end,
        lambda day: _tidy_dates([day, day]),
    ):
        with pytest.raises(ValueError, match="with its four-digit year") as info:
            read(label)
        assert f"Cannot parse period {label!r}: " in str(info.value)
        assert "pandas.to_datetime(column, format=" in str(info.value)


# A warning fails the test: pandas gives one when it reads such a day itself.
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("30/11/2026", "2026-11-30"),
        ("30.11.2026", "2026-11-30"),
        ("11/30/2026", "2026-11-30"),
        ("11-11-2026", "2026-11-11"),
        ("1/1/2026", "2026-01-01"),
        ("29/2/2024", "2024-02-29"),
        (" 30/11/2026 ", "2026-11-30"),
        ("30/11/2026 12:00", "2026-11-30 12:00"),
        ("30/11/2026T12:00:05", "2026-11-30 12:00:05"),
        ("11/30/2026, 12:00", "2026-11-30 12:00"),
        ("30/11/2026 12:00+01:00", "2026-11-30 12:00+01:00"),
    ],
)
def test_a_day_with_its_year_last_and_one_reading(label: str, expected: str) -> None:
    """This function checks that such a day is read as a single label, but not in a column."""
    want = pd.Timestamp(expected)
    assert frames.period_start(label) == frames.period_end(label) == want
    for column in ([label], ["2024-Q1", label], ["1600-01-01", label]):
        with pytest.raises(ValueError, match="with its four-digit year"):
            _tidy_dates(column)


@pytest.mark.parametrize(
    "dates",
    [
        ["nan", "01/11/2026", "02/11/2026"],
        ["NaT", "13/11/2026"],
        ["", None, "01/11/2026"],
        ["2026-11-01", "02/11/2026"],
        ["1 Nov 26", "02/11/26"],
        [dt.date(2026, 11, 1), "02/11/2026"],
        [pd.Timestamp("2026-11-01"), 20261101, "02/11/2026"],
        pd.Categorical(["01/11/2026", "02/11/2026"]),
    ],
)
def test_tidy_frame_checks_the_order_of_every_date(dates: Any) -> None:
    """This function checks that a date with its day or month first is found wherever it stands in the column."""
    with pytest.raises(ValueError, match="with its four-digit year"):
        _tidy_dates(dates)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("202406151230", "2024-06-15 12:30"),
        ("20240615123045", "2024-06-15 12:30:45"),
        ("20240615T1230", "2024-06-15 12:30"),
        ("20240615 1230", "2024-06-15 12:30"),
    ],
)
def test_a_date_and_time_without_separators(label: str, expected: str) -> None:
    """This function checks that a timestamp written in digits only, as ENTSO-E does, is read to the minute or second."""
    want = pd.Timestamp(expected)
    assert frames.period_start(label) == frames.period_end(label) == want
    assert _tidy_dates([label, label]).tolist() == [want, want]
    if label.isdigit():
        assert _tidy_dates([int(label)])[0] == want


def test_tidy_frame_categorical_columns() -> None:
    """This function checks that a categorical column reads as the same values in a plain one, unreadable ones included."""
    raw = pd.DataFrame(
        {
            "date": pd.Categorical(["2024-M06", "2024-M07", None]),
            "k": pd.Categorical(["a", "b", "c"]),
            "value": pd.Categorical(["1.5", ":", None]),
        }
    )
    tidy = frames.tidy_frame(raw, ["k"])
    assert tidy["date"][:2].tolist() == [
        pd.Timestamp("2024-06-01"),
        pd.Timestamp("2024-07-01"),
    ]
    assert pd.isna(tidy["date"][2])
    assert tidy["value"].dtype == "float64"
    assert tidy["value"][0] == 1.5
    assert tidy["value"][1:].isna().all()
    numbers = raw.assign(date=pd.Categorical([2024, 2025, None]), value=[1, 2, 3])
    assert frames.tidy_frame(numbers, ["k"])["date"][0] == pd.Timestamp("2024-01-01")


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("2026/11/01", "2026-11-01"),
        ("2026.11.1", "2026-11-01"),
        ("2026 11 01", "2026-11-01"),
        ("1 Nov 2026", "2026-11-01"),
        ("Sun, 1 Nov 2026", "2026-11-01"),
        ("Nov 1, 26 10:00", "2026-11-01 10:00"),
        ("2026-11-01 10:11:12", "2026-11-01 10:11:12"),
        ("11/2026", "2026-11-01"),
        ("2026/11", "2026-11-01"),
    ],
)
def test_year_first_or_named_month_is_read(label: str, expected: str) -> None:
    """This function checks that a date whose day and month cannot be confused is still read."""
    assert frames.period_start(label) == pd.Timestamp(expected)
    assert _tidy_dates([label])[0] == pd.Timestamp(expected)


@pytest.mark.parametrize(
    "dates", [["2024-M13"], [24], [45000, 45001], [1_717_200_000], [2024.5]]
)
def test_tidy_frame_refuses_unclear_dates(dates: list[Any]) -> None:
    """This function checks that a label or number that is no date raises instead of giving 1970 or a time of day."""
    with pytest.raises(ValueError, match="Cannot parse period"):
        _tidy_dates(dates)


# A warning fails the test: pandas 2 gives one when it has to guess the format.
@pytest.mark.parametrize(
    "dates",
    [
        ["1600-01-01", "2024-01-01", None],
        ["1600-01-01T00:00:00", "2024-01-01", None],
        ["16000101", "20240101", None],
        ["1 January 1600", "1 January 2024", None],
        ["1600", "2024", None],
        [dt.date(1600, 1, 1), dt.date(2024, 1, 1), None],
        pd.Series(["1600-01-01", "2024-01-01", None]).astype("datetime64[us]"),
    ],
)
def test_tidy_frame_far_dates(dates: Any) -> None:
    """This function checks that a date before 1677 is kept, in microseconds, instead of failing the table."""
    got = _tidy_dates(dates)
    assert got.dtype == "datetime64[us]"
    assert got[:2].tolist() == [pd.Timestamp("1600-01-01"), pd.Timestamp("2024-01-01")]
    assert pd.isna(got[2])


def test_tidy_frame_far_dates_after_a_blank_or_a_near_one() -> None:
    """This function checks that the first date of the column does not decide how the others are read."""
    for blank in ("", "nan", "NaT"):
        late = _tidy_dates([blank, "0900-06-15", "2024-01-01"])
        assert late[1:].tolist() == [
            pd.Timestamp("0900-06-15"),
            pd.Timestamp("2024-01-01"),
        ]
    got = _tidy_dates(["", "2024-01-01", "2300-06-15", "1600-06-15"])
    assert got.dtype == "datetime64[us]"
    assert got.astype("string").str[:10].tolist()[1:] == [
        "2024-01-01",
        "2300-06-15",
        "1600-06-15",
    ]
    # In the first and the last year of nanoseconds a day may still fit.
    assert _tidy_dates(["1677-12-01", "2262-01-01"]).dtype == "datetime64[ns]"


@pytest.mark.parametrize(
    "dates", [["15/06/1600", "01/06/1600"], ["1600-06-15", "01/06/2024"]]
)
def test_tidy_frame_far_dates_with_the_day_first(dates: list[str]) -> None:
    """This function checks that a column with an early date does not have its day and month guessed."""
    with pytest.raises(ValueError, match="Cannot parse period"):
        _tidy_dates(dates)


@pytest.mark.parametrize("dtype", ["object", "string", "float64", "datetime64[ns]"])
def test_tidy_frame_without_any_date(dtype: Any) -> None:
    """This function checks that a date column with nothing in it stays missing."""
    got = _tidy_dates(pd.Series([None, None], dtype=dtype))
    assert got.dtype == "datetime64[ns]"
    assert got.isna().all()


def test_tidy_frame_far_dates_need_a_year() -> None:
    """This function checks that a date without a year is not kept as a day of the year 1."""
    with pytest.raises(ValueError, match="Cannot parse period"):
        _tidy_dates(["Jun 24 12:00"])


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        ([110, 120], ["110", "120"]),
        ([110, 120, None], ["110", "120", None]),
        ([110.0, 2.5, -3.0, None], ["110", "2.5", "-3", None]),
        (pd.Series([110, None], dtype="Int64"), ["110", None]),
        (pd.Series([110.0, None, 2.5], dtype=object), ["110", None, "2.5"]),
        (pd.Series([110.0, None], dtype="Float64"), ["110", None]),
        # Text is kept as it is spelled, and a number too large to be exact as pandas spells it.
        (["110.0", "110", "01"], ["110.0", "110", "01"]),
        ([1e300, None], ["1e+300", None]),
        ([10**25, None], [str(10**25), None]),
        ([float("inf"), 1.0], ["inf", "1"]),
        ([True, False], ["True", "False"]),
    ],
)
def test_tidy_frame_spells_a_number_one_way(
    codes: Any, expected: list[str | None]
) -> None:
    """This function checks that a whole number reads ``110``, with a gap in the column or without."""
    rows = [f"2024-01-{n:02d}" for n in range(1, len(codes) + 1)]
    raw = pd.DataFrame({"date": rows, "code": codes, "value": 1.0})
    tidy = frames.tidy_frame(raw, ["code"]).sort_values("date")
    assert tidy["code"].dtype == "string"
    assert [None if pd.isna(c) else c for c in tidy["code"]] == expected


def test_tidy_frame_with_a_gap_updates_the_stored_rows(tmp_path: Path) -> None:
    """This function checks that a fetch with a missing code matches the rows a fetch without one stored."""
    path = tmp_path / "data.csv"
    for codes in ([110, 120], [110, 120, None]):
        raw = pd.DataFrame({"date": "2024-01-01", "code": codes, "value": 1.0})
        result = update_frame(path, frames.tidy_frame(raw, ["code"]), ["date", "code"])
    assert (result.new, result.revised, result.rows) == (1, 0, 3)


def test_tidy_frame_reads_long_decimals_exactly() -> None:
    """This function checks that text values are the nearest float, also where ``pd.to_numeric`` misses by one digit."""
    # Values of 16 and 17 digits, short ones with many zeros, and exponents.
    numbers = [n * math.pi * 10.0 ** (n % 12 - 9) for n in range(1, 1995)]
    numbers += [2.1277e-13, 1.42112e201, 2.56743822e-279, 0.1, 0.25, 1e-05]
    text = [*map(repr, numbers), "12", "x", "", None]
    raw = pd.DataFrame({"date": "2024-01-01", "k": range(len(text)), "value": text})
    for kind in ("object", "string"):
        tidy = frames.tidy_frame(raw.astype({"value": kind}), ["k"])
        value = tidy["value"].set_axis(tidy["k"].astype(int)).sort_index()
        assert value.dtype == "float64"
        assert value[:2001].tolist() == [*numbers, 12.0]
        assert value[2001:].isna().all()
