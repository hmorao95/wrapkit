"""Tests for wrapkit._columns: the columns of a JSON answer, with nothing rounded or refused."""

from __future__ import annotations  # For postponed evaluation of annotations

import random  # For long numbers of every size
from typing import Any  # For type hints of the JSON values

import pandas as pd  # For the columns
import pytest  # For parametrized tests and expected exceptions

from wrapkit._columns import (  # ruff: ignore[import-private-name] - tests the private module itself
    decimals,  # For float columns
    keep_long_numbers,  # For whole numbers floats round
    read_dates,  # For dates nanoseconds cannot hold
    whole_numbers,  # For integer columns
)

# A meter number of 18 digits, which a 64-bit float rounds.
_LONG = 571313174000000017


def _column(*values: object) -> pd.Series:
    """This function returns an object column, as sent."""
    return pd.Series(list(values), dtype=object)


def test_whole_numbers() -> None:
    """This function checks that integers, their text, whole floats and booleans are read exactly."""
    sent = [_LONG, None, str(-_LONG), 2.0, True, float("nan")]
    column = whole_numbers(_column(*sent))
    assert column.dtype == "Int64"
    assert column.dropna().tolist() == [_LONG, -_LONG, 2, 1]
    assert column.isna().tolist() == [False, True, False, False, False, True]


@pytest.mark.parametrize("value", ["2.5", 2.5, "many", {"a": 1}, 2**63, float("inf")])
def test_whole_numbers_refuses_other_values(value: object) -> None:
    """This function checks that a value that is not a whole number of 64 bits is refused."""
    with pytest.raises((TypeError, ValueError, OverflowError)):
        whole_numbers(_column(value, None))


def test_decimals_round_text_as_numbers() -> None:
    """This function checks that whole numbers sent as text are the nearest float, also beside a null."""
    draw = random.Random(0)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - numbers for a test
    sent = [draw.randrange(2**53, 2**63) for _ in range(500)]
    column = decimals(_column(*map(str, sent), None))
    assert column.tolist()[:-1] == [float(n) for n in sent]
    assert pd.isna(column.iloc[-1])
    assert decimals(_column()).dtype == "float64"


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([_LONG, None], "Int64"),
        ([_LONG, float("nan")], "Int64"),
        ([2**63 + 5, None], "object"),
        ([2**64, None], "object"),
        ([_LONG, 1], "int64"),
        ([5, None], "float64"),
        ([_LONG, 2.5, None], "float64"),
        ([1e17, None], "float64"),
    ],
)
def test_keep_long_numbers_changes_only_rounded_columns(
    values: list[Any], dtype: str
) -> None:
    """This function checks that only a column of whole numbers that floats round gets another type."""
    rows = [{"n": v, "text": "a"} for v in values]
    built = pd.DataFrame(rows)
    text = built["text"].dtype
    frame = keep_long_numbers(built, rows)
    assert frame["n"].dtype == dtype
    assert frame["text"].dtype == text
    if dtype != "float64":
        assert frame["n"].iloc[0] == values[0]


def test_read_dates_keeps_the_unit_of_ordinary_dates() -> None:
    """This function checks that a column without a far date is what pandas makes of it."""
    column = _column("2024-06-01", None, "2024-06-02T10:00:00")
    pd.testing.assert_series_equal(
        read_dates(column), pd.to_datetime(column, format="ISO8601")
    )


@pytest.mark.parametrize("utc", [True, False])
@pytest.mark.parametrize("near", ["2024-06-01T00:00:00.5+01:00", None, ""])
def test_read_dates_with_a_time_zone(near: str | None, *, utc: bool) -> None:
    """This function checks far dates with an offset, alone and beside an ordinary date."""
    column = read_dates(_column(near, "9999-12-30T00:00:00+01:00"), utc=utc)
    assert column.dtype.kind == "M"
    assert column.iloc[1] == pd.Timestamp("9999-12-29T23:00:00Z")
    assert (str(column.dt.tz) == "UTC") is utc
    if near:
        assert column.iloc[0] == pd.Timestamp("2024-05-31T23:00:00.5Z")
    else:
        assert pd.isna(column.iloc[0])


@pytest.mark.parametrize("utc", [True, False])
@pytest.mark.parametrize(
    ("sent", "seconds"),
    [
        ("0001-01-01T00:00:00+01:00", -62135600400),
        ("9999-12-31T23:59:59-05:00", 253402318799),
    ],
)
def test_read_dates_keeps_an_instant_outside_the_years_of_utc(
    sent: str, seconds: int, *, utc: bool
) -> None:
    """This function checks a first and a last day whose UTC time falls in the year 0 or 10000."""
    near = f"2024-06-01T00:00:00{sent[-6:]}"
    column = read_dates(_column(sent, None, near), utc=utc)
    instants = column.dropna().dt.as_unit("us").astype("int64").tolist()
    assert instants == [seconds * 10**6, pd.Timestamp(near).value // 1000]
    assert column.isna().tolist() == [False, True, False]


def test_read_dates_cuts_a_far_date_to_microseconds() -> None:
    """This function checks .NET's last instant, whose seven decimals need nanoseconds."""
    column = read_dates(
        _column("9999-12-31T23:59:59.9999999", "2024-01-01T00:00:00.1234567")
    )
    assert [d.isoformat() for d in column] == [
        "9999-12-31T23:59:59.999999",
        "2024-01-01T00:00:00.123456",
    ]


@pytest.mark.parametrize(
    "values",
    [
        ("9999-12-31", "05/06/2024"),
        ("9999-12-31", "2024-13-45"),
        ("9999-12-31T00:00:00+00:00", "0001-01-01T00:00:00+01:00"),
        ("9999-12-31", "2024-01-01T00:00:00+00:00"),
    ],
)
def test_read_dates_refuses_other_text_beside_a_far_date(values: tuple[str]) -> None:
    """This function checks that a far date does not let through what is refused without one."""
    with pytest.raises(ValueError, match=r"ISO8601|offsets|timezones|format"):
        read_dates(_column(*values))


@pytest.mark.filterwarnings("ignore:In a future version of pandas:FutureWarning")
def test_read_dates_refuses_offsets_that_differ_beside_a_far_date() -> None:
    """This function checks that ordinary dates of two offsets and a far one are refused, not left as objects."""
    column = _column(
        "9999-12-31T00:00:00+01:00",
        "2024-01-01T00:00:00+01:00",
        "2024-06-01T00:00:00+02:00",
    )
    with pytest.raises(ValueError, match=r"offsets|timezones"):
        read_dates(column)
    assert read_dates(column, utc=True).iloc[2] == pd.Timestamp("2024-05-31T22:00:00Z")
