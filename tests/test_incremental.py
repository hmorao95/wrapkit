"""This module tests :mod:`wrapkit.incremental`."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For date vintages and the days of a time zone
import hashlib  # For checking the run log's file hash
import logging  # For the level of the captured warnings
import re  # For the values named in error messages
import warnings  # For turning pandas warnings into errors
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
)  # For type hints and the invalid-mode cast
from zoneinfo import ZoneInfo  # For the days of a time zone

import numpy as np  # For NaN and the random floats
import pandas as pd  # For the fetched and stored frames
import pytest  # For raises

from wrapkit import incremental, io  # For the module under test and a failing write
from wrapkit.provenance import (
    attach,
    read_record,
    record_path,
    retrieval,
)  # For the requests behind a stored file

if TYPE_CHECKING:
    from pathlib import Path  # For the tmp_path type hints

    from wrapkit.provenance import Retrieval  # For the type of a request


def _fresh() -> pd.DataFrame:
    """
    This function returns a small fetched frame.

    Returns:
        pd.DataFrame: Keys ``period``/``code``, value ``v``.
    """
    return pd.DataFrame(
        {
            "period": ["2024-01", "2024-02", "2024-03"],
            "code": ["01", "01", "02"],
            "v": [1.0, np.nan, 3.0],
        }
    )


def test_key_strings_normalises_dates_and_missing() -> None:
    """This function checks that dates become one ISO format and missing values ""."""
    frame = pd.DataFrame(
        {"date": ["2024-01-01", "2024-01-02T00:00:00"], "k": [1, None]}
    )
    out = incremental.key_strings(frame, ["date", "k"])
    assert out["date"].tolist() == ["2024-01-01T00:00:00", "2024-01-02T00:00:00"]
    assert out["k"].tolist() == ["1", ""]


def test_key_strings_writes_whole_decimals_as_integers() -> None:
    """This function checks that ``110.0`` and ``110`` give one key while codes and real decimals are kept."""
    floats = pd.DataFrame({"k": [110.0, -3.0, 2.5, np.nan]})
    text = pd.DataFrame({"k": ["110.0", "-3.00", "2.50", "01", "1e3", "A.0"]})
    assert incremental.key_strings(floats, ["k"])["k"].tolist() == [
        "110",
        "-3",
        "2.5",
        "",
    ]
    assert incremental.key_strings(text, ["k"])["k"].tolist() == [
        "110",
        "-3",
        "2.50",
        "01",
        "1e3",
        "A.0",
    ]


def test_key_strings_writes_out_large_whole_numbers() -> None:
    """This test checks that a number of 10**16 or more has one key, however pandas spells it."""
    gap = pd.DataFrame({"k": [20892376000000000, None]})
    whole = pd.DataFrame({"k": [20892376000000000, -(10**17)]})
    stored = pd.DataFrame({"k": ["2.0892376e+16", "-1e+17"]})
    codes = pd.DataFrame({"k": ["1e5", "1e+5", "x1e+17", "2.5e-10"]})
    digits = "20892376000000000"
    assert incremental.key_strings(gap, ["k"])["k"].tolist() == [digits, ""]
    for frame in (whole, stored):
        assert incremental.key_strings(frame, ["k"])["k"].tolist() == [
            digits,
            "-100000000000000000",
        ]
    assert incremental.key_strings(codes, ["k"])["k"].tolist() == codes["k"].tolist()
    kept = incremental.key_strings(stored, ["k"], text_cols=["k"])
    assert kept["k"].tolist() == stored["k"].tolist()


def test_a_negative_zero_is_no_revision_of_zero(tmp_path: Path) -> None:
    """This test checks ``-0.0``, which rounding a small loss gives and which equals ``0``."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([0.0, -0.4]))
    for revisions in ("replace", "keep"):
        result = _update(path, _gdp([-0.0, -0.4]), revisions=revisions)
        assert (result.new, result.revised, result.written) == (0, 0, False)
    keys = pd.DataFrame({"k": ["-0.0", "-0", "-0.40", "-10.0"]})
    assert incremental.key_strings(keys, ["k"])["k"].tolist() == [
        "0",
        "-0",
        "-0.40",
        "-10",
    ]


def test_int_and_float_keys_match_across_runs(tmp_path: Path) -> None:
    """This function checks that a revision is not added as a new row when the key's dtype flips."""
    path = tmp_path / "s.csv"
    # First run: the key column had a gap, so it was float and stored as 110.0.
    pd.DataFrame({"k": [110.0, np.nan], "v": [1.0, 2.0]}).to_csv(path, index=False)
    # Next run: no gap, so the key is int; the value for 110 was revised.
    fresh = pd.DataFrame({"k": [110], "v": [5.0]})
    existing = incremental.read_existing(path, fresh, ["v"])
    new = incremental.select_new(fresh, existing, ["k"], ["v"])
    assert new["v"].tolist() == [5.0]
    merged = incremental.upsert(existing, new, ["k"])
    assert len(merged) == 2  # 110 replaced, the blank-key row kept
    assert sorted(merged["v"].tolist()) == [2.0, 5.0]


def test_key_strings_keeps_text_columns_as_spelled() -> None:
    """This function checks that ``text_cols`` keep ``12``, ``12.0`` and ``12.00`` apart."""
    frame = pd.DataFrame({"k": ["12", "12.0", "12.00", None], "n": [1.0, 2.0, 3.0, 4]})
    out = incremental.key_strings(frame, ["k", "n"], text_cols=["k"])
    assert out["k"].tolist() == ["12", "12.0", "12.00", ""]
    assert out["n"].tolist() == ["1", "2", "3", "4"]


_LEVELS = ("12", "12.0", "12.00", "12.000", "13")


def _industries(values: list[float], codes: tuple[str, ...] = _LEVELS) -> pd.DataFrame:
    """
    This function returns one value per industry code of a classification with decimal levels.

    Args:
        values (list[float]): One value per code, for 2024-01-01.
        codes (tuple[str, ...]): The codes.

    Returns:
        pd.DataFrame: ``date``, ``code``, ``value``.
    """
    return pd.DataFrame({"date": "2024-01-01", "code": codes, "value": values})


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_update_frame_keeps_codes_that_differ_in_trailing_zeros(
    tmp_path: Path, dtype: str
) -> None:
    """This function checks that no level of a classification replaces another, on the first run or later."""
    path = tmp_path / "s.csv"
    keys = ["code", "date"]
    first = _industries([1.0, 2.0, 3.0, 4.0, 5.0]).astype({"code": dtype})
    created = incremental.update_frame(path, first, keys, number_cols=["value"])
    assert (created.new, created.rows) == (5, 5)
    again = incremental.update_frame(path, first, keys, number_cols=["value"])
    assert not again.written

    # One level alone is revised, and one the file lacks is added.
    later = _industries([9.0, 6.0], ("12.0", "13.0")).astype({"code": dtype})
    result = incremental.update_frame(path, later, keys, number_cols=["value"])
    assert (result.new, result.revised, result.rows) == (1, 1, 6)
    stored = pd.read_csv(path, dtype={"code": str})
    assert dict(zip(stored["code"], stored["value"], strict=True)) == {
        "12": 1.0,
        "12.0": 9.0,
        "12.00": 3.0,
        "12.000": 4.0,
        "13": 5.0,
        "13.0": 6.0,
    }


def test_select_new_and_upsert_keep_text_codes_apart() -> None:
    """This function checks that a new code is not taken for a stored one with fewer zeros."""
    stored = _industries([1.0], ("12",))
    fresh = _industries([1.0, 2.0], ("12", "12.0"))
    new = incremental.select_new(fresh, stored, ["code", "date"], ["value"])
    assert new["code"].tolist() == ["12.0"]
    merged = incremental.upsert(stored, new, ["code", "date"])
    assert merged["code"].tolist() == ["12", "12.0"]


def test_vintages_keep_text_codes_apart() -> None:
    """This function checks that kept and published vintages, ``as_of`` and the report hold every code."""
    keys = ["code", "date"]
    codes = ("12", "12.0")
    kept = incremental.upsert(
        _industries([], ()),
        _industries([1.0, 2.0], codes),
        keys,
        revisions="keep",
        vintage="2024-04-30",
    )
    kept = incremental.upsert(
        kept,
        _industries([1.0, 2.5], codes),
        keys,
        revisions="keep",
        vintage="2024-05-31",
    )
    assert kept["value"].tolist() == [1.0, 2.0, 2.5]
    assert incremental.as_of(kept, keys)["value"].tolist() == [1.0, 2.5]
    report = incremental.revision_report(kept, keys)
    assert report[["code", "previous", "revised"]].to_numpy().tolist() == [
        ["12.0", 2.0, 2.5]
    ]
    published = _industries([0.5, 0.6], codes).assign(vintage="2024-03-31")
    merged = incremental.import_vintages(kept, published, keys)
    assert merged["value"].tolist() == [0.5, 1.0, 0.6, 2.0, 2.5]


def test_float32_keys_match_across_runs(tmp_path: Path) -> None:
    """This test checks a key that a CSV may spell as ``float32`` or as ``float64``."""
    path = tmp_path / "s.csv"
    fresh = pd.DataFrame({"k": np.array([0.1, 0.2], "float32"), "v": [1.0, 2.0]})
    options: dict[str, Any] = {"number_cols": ["v"], "date_cols": ()}
    # wrapkit 0.11.9 and earlier wrote the second spelling once rows were added.
    for spelled in ("0.1", "0.10000000149011612"):
        path.write_text(f"k,v\n{spelled},1.0\n0.2,2.0\n", encoding="utf-8")
        again = incremental.update_frame(path, fresh, ["k"], **options)
        assert (again.new, again.revised, again.rows) == (0, 0, 2)
    # A stored key that only comes near is another key.
    path.write_text("k,v\n0.1000000001,9.0\n", encoding="utf-8")
    assert incremental.update_frame(path, fresh, ["k"], **options).rows == 3


@pytest.mark.parametrize("number_cols", [["v"], ["v", "k"]])
def test_long_whole_number_keys_stay_apart(
    tmp_path: Path, number_cols: list[str]
) -> None:
    """This test checks ids that a float cannot tell apart, also beside a missing one."""
    path = tmp_path / "s.csv"
    ids = pd.Series([571313174000000017, 571313174000000018, None], dtype="Int64")
    fresh = pd.DataFrame({"k": ids, "v": [1.0, 2.0, 3.0]})
    options: dict[str, Any] = {"number_cols": number_cols, "date_cols": ()}
    for rows, new in ((fresh.iloc[:2], 2), (fresh, 1), (fresh, 0)):
        result = incremental.update_frame(path, rows, ["k"], **options)
        assert (result.new, result.revised) == (new, 0)
    stored = pd.read_csv(path, dtype=str)["k"].dropna()
    assert stored.tolist() == ["571313174000000017", "571313174000000018"]


def test_mixed_number_and_text_keys_match_across_runs(tmp_path: Path) -> None:
    """This function checks that numbers among text still match their stored spelling."""
    path = tmp_path / "s.csv"
    pd.DataFrame({"k": [110.0, np.nan], "v": [1.0, 2.0]}).to_csv(path, index=False)
    fresh = pd.DataFrame({"k": [110, "A"], "v": [5.0, 6.0]})
    result = incremental.update_frame(path, fresh, ["k"], number_cols=["v"])
    assert (result.new, result.revised, result.rows) == (1, 1, 3)


def test_kept_vintages_spell_a_number_key_one_way(tmp_path: Path) -> None:
    """This function checks that ``as_of`` on the stored text finds one key when its dtype flipped between runs."""
    path = tmp_path / "s.csv"
    runs = [
        (pd.DataFrame({"k": [110.0, np.nan], "v": [1.0, 2.0]}), "2024-04-30"),
        (pd.DataFrame({"k": [110], "v": [5.0]}), "2024-05-31"),
    ]
    for fresh, vintage in runs:
        incremental.update_frame(
            path,
            fresh,
            ["k"],
            number_cols=["v"],
            revisions="keep",
            vintage=vintage,
            log=False,
        )
    stored = incremental.read_existing(path, runs[0][0], ["v"])
    assert stored["k"].isna().sum() == 1
    assert stored["k"].dropna().tolist() == ["110", "110"]
    latest = incremental.as_of(stored, ["k"])
    assert sorted(latest["v"].tolist()) == [2.0, 5.0]


_TIME = dt.datetime(2024, 3, 10, 9, 30)  # ruff: ignore[call-datetime-without-tzinfo] - naive on purpose
_LARGE = 20892376000000000


def _column(values: list[Any], dtype: Any = object) -> pd.Series:
    """
    This function builds a column for the tests of the comparison rule.

    Args:
        values (list[Any]): The values.
        dtype (Any): Their dtype.

    Returns:
        pd.Series: The column.
    """
    column: pd.Series = pd.Series(values, dtype=dtype)
    return column


# A stored column, a fetched one, and whether each fetched value is the same.
_SAME_VALUES: dict[str, tuple[pd.Series, pd.Series, list[bool]]] = {
    "missing is one value": (
        _column([None, np.nan, pd.NA, pd.NaT, "", None]),
        _column(["", None, np.nan, "", pd.NA, "a"]),
        [True, True, True, True, True, False],
    ),
    "a missing number": (
        _column([np.nan, np.nan, 1.0], "float64"),
        _column([pd.NA, 1, pd.NA], "Int64"),
        [True, False, False],
    ),
    "a missing date": (
        _column([None, "2024-03-10"]),
        _column([pd.NaT, pd.NaT], "datetime64[ns]"),
        [True, False],
    ),
    "numbers read as text": (
        _column(["110.0", "110", "2.50", "-0.0", "1e-05", "3", None]),
        _column([110, 110, 2.5, 0, 0.00001, 4, 0], "float64"),
        [True, True, True, True, True, False, False],
    ),
    "numbers of two dtypes": (
        _column([1, 2, 3], "int64"),
        _column([1.0, 2.5, np.nan], "float64"),
        [True, False, False],
    ),
    "large numbers with a gap": (
        _column([_LARGE, _LARGE, np.nan], "float64"),
        _column([_LARGE, _LARGE + 8, _LARGE], "int64"),
        [True, False, False],
    ),
    "large numbers read as text": (
        _column(["2.0892376e+16", "20892376000000000", "20892376000000001"]),
        _column([_LARGE, _LARGE, _LARGE], "int64"),
        [True, True, False],
    ),
    "large numbers a float rounds": (
        _column(["9007199254740993", "9007199254740995"]),
        _column([9007199254740993, 9007199254740993], "float64"),
        [True, False],
    ),
    "float32 numbers": (
        _column([0.30000001192092896, 0.3, 0.31, np.nan], "float64"),
        _column([0.3, 0.3, 0.3, 0.3], "float32"),
        [True, True, False, False],
    ),
    "float32 numbers read as text": (
        _column(["0.30000001192092896", "0.3", "0.31", "123456789", ":"]),
        _column([0.3, 0.3, 0.3, 123456789, 0.3], "float32"),
        [True, True, False, True, False],
    ),
    "a marker among numbers": (
        _column([5.0, ":", ":", "c", 5.0]),
        _column([5, ":", "c", 1.0, ":"]),
        [True, True, False, False, False],
    ),
    "a code among numbers": (
        _column(["01", "007", "+1", 1]),
        _column([1, 7, 1, 1]),
        [False, False, False, True],
    ),
    "text": (
        _column(["007", "1e5", "1.10", "2", "PT", "PT", " a"]),
        _column(["007", "1e5", "1.10", "2", "PT", "ES", "a"]),
        [True, True, True, True, True, False, False],
    ),
    "text that looks like a number": (
        _column(["007", "1e5", "+1", "-0", "1.10"]),
        _column(["7", "100000", "1", "0", "1.100"]),
        [False, False, False, False, False],
    ),
    "categories": (
        _column(["a", "b", None], "category"),
        _column(["a", "c", "c"], "category"),
        [True, False, False],
    ),
    "dates read as text": (
        _column(["2024-03-10", "2024-03-10 00:00:00", "2024-03-10T09:30:00", "2024"]),
        _column(["2024-03-10", "2024-03-10", _TIME, _TIME], "datetime64[ns]"),
        [True, True, True, False],
    ),
    "times with a zone": (
        _column(["2024-03-10 01:30:00+01:00", "2024-03-10T00:30:00Z", None]),
        _column(["2024-03-10T00:30:00Z"] * 3, "datetime64[ns, UTC]"),
        [True, True, False],
    ),
    "a time with a zone beside one without": (
        _column(["2024-03-10 00:30:00"]),
        _column(["2024-03-10T00:30:00Z"], "datetime64[ns, UTC]"),
        [False],
    ),
    "a column that is not all dates": (
        _column(["2024-03-11 00:00:00", "n/a"]),
        _column(["2024-03-10", "2024-03-11"], "datetime64[ns]"),
        [False, False],
    ),
    "true and false": (
        _column(["True", "False", "True", "1", None]),
        _column([True, False, False, True, False], "bool"),
        [True, True, False, False, False],
    ),
    "true and false are no numbers": (
        _column([1, 0, 1], "int64"),
        _column([True, False, pd.NA], "boolean"),
        [False, False, False],
    ),
}


@pytest.mark.parametrize("case", _SAME_VALUES)
def test_when_two_values_are_the_same(case: str) -> None:
    """This test checks the comparison rule for each kind of column, in the functions that share it."""
    then, now, same = _SAME_VALUES[case]
    keys = [f"k{i}" for i in range(len(then))]
    differ = [key for key, equal in zip(keys, same, strict=True) if not equal]
    stored = pd.DataFrame({"k": keys, "v": then})
    fresh = pd.DataFrame({"k": keys, "v": now})
    # The rule does not depend on which of the two is the stored one.
    for old, new in ((stored, fresh), (fresh, stored)):
        selected = incremental.select_new(new, old, ["k"], ["v"], date_cols=())
        assert selected["k"].tolist() == differ
        kept = incremental.upsert(
            old, new, ["k"], date_cols=(), revisions="keep", vintage="2024-05-31"
        )
        assert kept["k"][kept["vintage"].notna()].tolist() == differ


def test_new_text_beside_a_number_pandas_wrote() -> None:
    """This test checks that only the stored spelling may be the one pandas gives a number."""
    pairs = {"100.0": "100", "2.5": "2.50", "1e+16": "10000000000000000"}
    for stored, new in pairs.items():
        for old, fresh, revised in ((stored, new, []), (new, stored, ["a"])):
            rows = [pd.DataFrame({"k": ["a"], "v": [v]}) for v in (old, fresh)]
            changed = incremental.select_new(rows[1], rows[0], ["k"], ["v"])
            assert changed["k"].tolist() == revised


@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_a_marker_that_turns_a_column_into_text_is_one_revision(
    tmp_path: Path, revisions: Any
) -> None:
    """This test checks a column of numbers that a source sends as text once a cell holds a marker."""
    path = tmp_path / "gdp.csv"
    options: dict[str, Any] = {"date_cols": (), "revisions": revisions}

    def update(values: list[Any]) -> list[str]:
        """
        This function updates the file.

        Args:
            values (list[Any]): The values of the four keys.

        Returns:
            list[str]: The keys whose value was new or revised.
        """
        fresh = pd.DataFrame({"k": list("abcd"), "v": values})
        return list(
            incremental.update_frame(path, fresh, ["k"], **options).changes["k"]
        )

    assert update([100.0, 200.0, 2.5, None]) == list("abcd")
    marked = ["100", ":", "2.50", None]
    assert update(marked) == ["b"]
    assert update(marked) == []
    assert update(["100", ":", "2.60", "410"]) == ["c", "d"]
    assert update(["100", ":", "2.60", "410"]) == []
    assert update([100.0, 200.0, 2.6, 410.0]) == ["b"]


_NAIVE = pd.to_datetime(
    ["2024-02-10 09:30", "2024-03-10 00:00", "2024-04-10 00:00", "2024-05-10 00:00"]
)

# One column of each kind, as a fetch may give it: four rows, some with a gap.
_KINDS: dict[str, pd.Series] = {
    "float64": _column([0.1, 1 / 3, 1e16, 5], "float64"),
    "float64 with a gap": _column([0.1, None, 1e-7, 5], "float64"),
    "float32": _column([0.1, 0.2, 0.3, 123456789], "float32"),
    "float32 with a gap": _column([0.1, None, 0.3, 1e10], "float32"),
    "int64": _column([1, 2, 3, _LARGE], "int64"),
    "long int64": _column([2**60 + 1, 2**60 + 2, 2**60 + 3, 1], "int64"),
    "Int64 with a gap": _column([2**60 + 1, None, 2**60 + 3, 1], "Int64"),
    "whole floats with a gap": _column([_LARGE, None, 3, 4], "float64"),
    "numbers and markers": _column([1.5, ":", 2.0, "c"]),
    "whole numbers and markers": _column([2**60 + 1, "..", None, 7]),
    "only markers": _column([":", ":", "c", None]),
    "text": _column(["007", "1.10", "1e5", "2.0"]),
    "text with a gap": _column(["007", None, "NA", "nan"]),
    "categories": _column(["a", "b", None, "a"], "category"),
    "bool": _column([True, False, True, False], "bool"),
    "bool with a gap": _column([True, None, False, True], "boolean"),
    "times": pd.Series(_NAIVE),
    "times with a zone": pd.Series(_NAIVE.tz_localize("Europe/Lisbon")),
    "times with a gap": pd.Series([_NAIVE[0], pd.NaT, *_NAIVE[2:]]),
    "dates": _column([dt.date(2024, 1, day) for day in (1, 2, 3, 4)]),
    "durations": pd.Series(pd.to_timedelta([1, 2, None, 36], unit="h")),
    "nothing": _column([None, None, None, None]),
}


@pytest.mark.parametrize("revisions", ["replace", "keep"])
@pytest.mark.parametrize("number_cols", [("value",), ("value", "extra")])
@pytest.mark.parametrize("kind", _KINDS)
def test_a_csv_round_trip_is_no_revision(
    tmp_path: Path, kind: str, number_cols: tuple[str, ...], revisions: Any
) -> None:
    """This test updates a file with rows it already holds, for each kind of column."""
    path = tmp_path / "s.csv"
    rows = pd.DataFrame({"code": ["a", "b", "c", "d"], "extra": _KINDS[kind]})
    rows["value"] = 1.0

    def update(fresh: pd.DataFrame, day: int) -> incremental.UpdateResult:
        """
        This function stores rows as the update of one day.

        Args:
            fresh (pd.DataFrame): The rows.
            day (int): The day.

        Returns:
            incremental.UpdateResult: The outcome.
        """
        return incremental.update_frame(
            path, fresh, ["code"], number_cols=number_cols, date_cols=(),
            revisions=revisions, vintage=f"2024-05-0{day}",
        )  # fmt: skip

    update(rows.iloc[:2], 1)
    added = update(rows, 2)
    assert (added.new, added.revised) == (2, 0)
    before = path.read_bytes()
    windows = (rows, rows.iloc[2:], rows.iloc[[1]], rows.iloc[[3]])
    for day, window in enumerate(windows, start=3):
        result = update(window.reset_index(drop=True), day)
        assert (result.new, result.revised, result.written) == (0, 0, False)
        assert path.read_bytes() == before


def test_select_new_without_history_returns_all() -> None:
    """This function checks that every row is new when nothing is stored."""
    fresh = _fresh()
    assert (
        incremental.select_new(fresh, fresh.iloc[0:0], ["period", "code"], ["v"])
        is fresh
    )


def test_select_new_finds_new_and_revised(tmp_path: Path) -> None:
    """This function checks that new keys and changed values are selected and that NaN equals NaN."""
    stored = _fresh().iloc[:2].copy()
    stored.loc[0, "v"] = 0.5  # revised since
    path = tmp_path / "s.csv"
    stored.to_csv(path, index=False)
    existing = incremental.read_existing(path, _fresh(), ["v"], text_cols=["period"])
    assert existing["code"].tolist() == ["01", "01"]  # leading zero kept
    new = incremental.select_new(_fresh(), existing, ["period", "code"], ["v"])
    assert new["period"].tolist() == ["2024-01", "2024-03"]
    only_new = incremental.select_new(
        _fresh(), existing, ["period", "code"], ["v"], include_revisions=False
    )
    assert only_new["period"].tolist() == ["2024-03"]


def test_read_existing_frame_and_missing_file(tmp_path: Path) -> None:
    """This function checks that a frame is copied and a missing file is an empty frame shaped like fresh."""
    fresh = _fresh()
    copy = incremental.read_existing(fresh, fresh, text_cols=["period", "nope"])
    assert copy is not fresh
    assert copy.equals(fresh)
    empty = incremental.read_existing(tmp_path / "none.csv", fresh)
    assert empty.empty
    assert list(empty.columns) == list(fresh.columns)


def test_upsert_fresh_wins_and_history_kept(tmp_path: Path) -> None:
    """This function checks that clashing keys take the fresh row, old rows stay, dates unify and the result is sorted."""
    stored = pd.DataFrame(
        {"date": ["2023-12-01", "2024-01-01"], "k": ["a", "a"], "value": [9.0, 1.0]}
    )
    fresh = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "k": ["a", "a"],
            "value": [1.5, 2.0],
        }
    )
    out = incremental.upsert(stored, fresh, ["k", "date"], ["k", "date"])
    assert out["value"].tolist() == [9.0, 1.5, 2.0]
    assert str(out["date"].dtype).startswith("datetime64")
    plain = incremental.upsert(
        pd.DataFrame({"p": ["2"], "v": [1]}),
        pd.DataFrame({"p": ["1"], "v": [2]}),
        ["p"],
    )
    assert plain["p"].tolist() == ["1", "2"]


def test_read_existing_empty_file(tmp_path: Path) -> None:
    """This function checks that a zero-byte CSV counts as no prior extract instead of crashing."""
    path = tmp_path / "empty.csv"
    path.touch()
    out = incremental.read_existing(path, _fresh(), ["v"])
    assert out.empty
    assert list(out.columns) == list(_fresh().columns)


def test_select_new_wide_frame_does_not_fragment(tmp_path: Path) -> None:
    """This function checks that hundreds of value columns, read back from a CSV, compare without a warning."""
    values = [f"m{i}" for i in range(200)]
    stored = pd.DataFrame({"k": ["a", "b"], **{c: [1.0, 2.0] for c in values}})
    path = tmp_path / "wide.csv"
    stored.to_csv(path, index=False)
    fresh = stored.copy()
    fresh.loc[1, "m150"] = 9.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        existing = incremental.read_existing(path, fresh, values)
        new = incremental.select_new(fresh, existing, ["k"], values)
        existing["extra"] = 1  # the returned frame is consolidated too
    assert new["k"].tolist() == ["b"]


def test_upsert_numeric_sort() -> None:
    """This function checks that ``numeric_cols`` sort as numbers, text from a CSV included."""
    stored = pd.DataFrame({"code": ["10", "9"], "year": ["2024", "2024"]})
    fresh = pd.DataFrame({"code": [100, 2], "year": ["2024", "2024"]})
    by_text = incremental.upsert(stored, fresh, ["code", "year"], date_cols=())
    assert [str(c) for c in by_text["code"]] == ["10", "100", "2", "9"]
    by_number = incremental.upsert(
        stored, fresh, ["code", "year"], date_cols=(), numeric_cols=["code"]
    )
    assert [str(c) for c in by_number["code"]] == ["2", "9", "10", "100"]


def test_upsert_joins_columns_without_changing_a_value() -> None:
    """This test checks parts of a column that pandas would convert, or warn about, when it joins them."""
    long = 9007199254740993
    stored = pd.DataFrame({"k": ["a"], "own": [long]})
    fresh = pd.DataFrame({"k": ["b"], "new": [long]})
    columns: dict[str, tuple[Any, Any]] = {
        "whole": (_column([None]), _column([1], "int64")),
        "time": (_column([np.nan], "float64"), pd.Series(_NAIVE[:1])),
        "long": (_column([long], "int64"), _column([0.5], "float64")),
        "single": (_column([0.3], "float32"), _column([0.7], "float64")),
        "zone": (pd.Series(_NAIVE[:1]), pd.Series(_NAIVE[:1].tz_localize("UTC"))),
    }
    for name, (then, now) in columns.items():
        stored[name], fresh[name] = then, now
    merged = incremental.upsert(stored, fresh, ["k"], date_cols=())
    assert merged["whole"].isna().tolist() == [True, False]
    assert merged["whole"].iloc[1] == 1
    assert merged["time"].dropna().tolist() == [_NAIVE[0]]
    assert merged["long"].tolist() == [long, 0.5]
    assert merged["single"].tolist() == [0.3, 0.7]
    assert merged["zone"].tolist() == [_NAIVE[0], _NAIVE[0].tz_localize("UTC")]
    assert merged["own"].dropna().tolist() == [long]
    assert merged["new"].dropna().tolist() == [long]
    # Columns of one name are joined by position, as pandas does.
    twice = pd.DataFrame([["a", 1.0, 2.0]], columns=["k", "v", "v"])
    again = incremental.upsert(twice, twice.assign(k="b"), ["k"], date_cols=())
    assert again.to_numpy().tolist() == [["a", 1.0, 2.0], ["b", 1.0, 2.0]]


def test_read_existing_reads_floats_back_exactly(tmp_path: Path) -> None:
    """This function checks that full-precision floats survive the CSV round trip bit for bit."""
    values = np.random.default_rng(0).random(2000) * 1000
    fresh = pd.DataFrame({"k": [str(i) for i in range(len(values))], "v": values})
    fresh.loc[0, "v"] = np.nan
    path = tmp_path / "s.csv"
    fresh.to_csv(path, index=False)
    existing = incremental.read_existing(path, fresh, ["v"])
    assert existing["v"].dtype == "float64"
    assert existing["v"].isna().tolist() == fresh["v"].isna().tolist()
    assert (existing["v"].iloc[1:].to_numpy() == values[1:]).all()
    assert incremental.select_new(fresh, existing, ["k"], ["v"]).empty


def test_read_existing_number_parse_keeps_ints_and_junk(tmp_path: Path) -> None:
    """This function checks that whole numbers stay integers and text that is not a number is missing."""
    path = tmp_path / "s.csv"
    path.write_text("k,n,v\na,1,x\nb,2,1.5\n", encoding="utf-8")
    existing = incremental.read_existing(path, pd.DataFrame(), ["n", "v"])
    assert existing["n"].tolist() == [1, 2]
    assert pd.api.types.is_integer_dtype(existing["n"])
    assert existing["v"].isna().tolist() == [True, False]
    assert existing["v"].iloc[1] == 1.5


def test_read_existing_does_not_round_long_whole_numbers(tmp_path: Path) -> None:
    """This test checks numbers above 2**53 in a column with a gap, a decimal or a marker."""
    path = tmp_path / "s.csv"
    columns = {
        "gap": ["9007199254740993", "", "6"],
        "decimal": ["9007199254740993", "", "0.5"],
        "marker": ["9007199254740993", ":", "6"],
        "huge": ["36893488147419103233", "", "6"],
        "short": ["9007199254740992", "", "6"],
    }
    pd.DataFrame(columns).to_csv(path, index=False)
    read = incremental.read_existing(path, pd.DataFrame(), list(columns))
    assert read["gap"].dtype == "Int64"
    assert read["marker"].dtype == "Int64"
    assert read["short"].dtype == "float64"
    for col, exact in (
        ("gap", [9007199254740993, 6]),
        ("decimal", [9007199254740993, 0.5]),
        ("marker", [9007199254740993, 6]),
        ("huge", [36893488147419103233, 6]),
    ):
        assert read[col].dropna().tolist() == exact
        assert read[col].isna().tolist() == [False, True, False]


def test_read_existing_keeps_na_like_codes(tmp_path: Path) -> None:
    """This function checks that codes such as "NA" (Namibia) survive a CSV round trip and blanks stay NaN."""
    fresh = pd.DataFrame(
        {
            "date": ["2024-01-01"] * 4,
            "country": ["NA", "None", "null", "US"],
            "v": [1.0, 2.0, 3.0, np.nan],
        }
    )
    path = tmp_path / "s.csv"
    fresh.to_csv(path, index=False)
    existing = incremental.read_existing(path, fresh, ["v"])
    assert existing["country"].tolist() == ["NA", "None", "null", "US"]
    assert existing["v"].isna().tolist() == [False, False, False, True]
    new = incremental.select_new(fresh, existing, ["date", "country"], ["v"])
    assert new.empty
    merged = incremental.upsert(existing, fresh, ["date", "country"])
    assert len(merged) == 4


def test_select_new_compares_nullable_missing_values() -> None:
    """This function checks that a value going between <NA> and text counts as a revision, not a crash."""
    existing = pd.DataFrame(
        {"date": ["2024-01-01", "2024-01-02"], "v": [1.0, 2.0], "unit": ["TWh", None]}
    )
    fresh = existing.copy()
    fresh["unit"] = pd.array([pd.NA, pd.NA], dtype="string")
    new = incremental.select_new(fresh, existing, ["date"], ["v", "unit"])
    assert new["date"].tolist() == ["2024-01-01"]
    back = incremental.select_new(existing, fresh, ["date"], ["v", "unit"])
    assert back["date"].tolist() == ["2024-01-01"]


def test_select_new_sees_no_revision_in_a_csv_round_trip(tmp_path: Path) -> None:
    """This test checks values that a CSV gives back as text, with ``read_existing`` and ``read_csv``."""
    path = tmp_path / "s.csv"
    fresh = _gdp([1.0, 2.0]).assign(note=["", "x"], final=[True, False], rank=[7, 8])
    fresh.to_csv(path, index=False)
    compared = ["value", "note", "final", "rank"]
    for stored in (
        incremental.read_existing(path, fresh, ["value"]),
        pd.read_csv(path),
    ):
        assert incremental.select_new(fresh, stored, KEYS, compared).empty
        changed = fresh.assign(final=[True, True])
        selected = incremental.select_new(changed, stored, KEYS, compared)
        assert selected["code"].tolist() == ["ES"]


@pytest.mark.parametrize(
    "value_cols", [["Value"], ["value", "Flag"], ["values"], ["value", "flags"]]
)
def test_a_misspelt_value_column_is_refused(
    tmp_path: Path, value_cols: list[str]
) -> None:
    """This test checks that a name no table has is reported, before any file is written."""
    path = tmp_path / "gdp.csv"
    fresh = _gdp([1.0, 2.0]).assign(flag="p")
    wrong = [name for name in value_cols if name not in fresh.columns]
    match = rf"value_cols names \['{wrong[0]}'\].* or leave it out"
    with pytest.raises(ValueError, match=match):
        _update(path, fresh, value_cols=value_cols)
    assert not path.exists()
    _update(path, fresh)
    for dry_run in (True, False):
        with pytest.raises(ValueError, match=match):
            _update(path, fresh, value_cols=value_cols, dry_run=dry_run)
    with pytest.raises(ValueError, match=match):
        incremental.select_new(fresh, fresh, KEYS, value_cols)
    with pytest.raises(ValueError, match=match):
        incremental.upsert(fresh, fresh, KEYS, value_cols=value_cols, revisions="keep")


def test_a_value_column_the_source_does_not_always_send(tmp_path: Path) -> None:
    """This test checks a name such as a flag, which a source leaves out when no value has one."""
    path = tmp_path / "gdp.csv"
    options: dict[str, Any] = {"value_cols": ["value", "flag"]}
    plain = _gdp([1.0, 2.0])
    _update(path, plain, **options)
    assert not _update(path, plain, **options).written
    stored = incremental.read_existing(path, plain, ["value"])
    assert incremental.select_new(plain, stored, KEYS, ["value", "flag"]).empty
    flagged = plain.assign(flag=["p", ""])
    result = _update(path, flagged, allow_schema_change=True, **options)
    assert result.changes["code"].tolist() == ["PT"]
    # Nothing is compared, so there is nothing to misspell.
    assert not _update(path, flagged.assign(value=9.0), value_cols=[]).written


def test_key_strings_keeps_dst_hours_and_fractions_apart() -> None:
    """This function checks that aware times key in UTC and a fraction of a second is part of the key."""
    stamps = pd.to_datetime(
        ["2024-10-27T02:00:00+02:00", "2024-10-27T02:00:00+01:00"], utc=True
    ).tz_convert("Europe/Berlin")
    aware = incremental.key_strings(pd.DataFrame({"date": stamps}), ["date"])
    assert aware["date"].tolist() == ["2024-10-27T00:00:00", "2024-10-27T01:00:00"]
    naive = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01 00:00:00.1", "2024-01-01 00:00:00.9"])}
    )
    assert incremental.key_strings(naive, ["date"])["date"].tolist() == [
        "2024-01-01T00:00:00.1",
        "2024-01-01T00:00:00.9",
    ]
    whole = pd.DataFrame({"date": ["2024-01-01", None]})
    assert incremental.key_strings(whole, ["date"])["date"].tolist() == [
        "2024-01-01T00:00:00",
        "",
    ]


def test_dst_hours_survive_a_csv_round_trip(tmp_path: Path) -> None:
    """This function checks that both 02:00 hours of the DST change are kept and match on the next run."""
    stamps = pd.to_datetime(
        [
            "2024-10-27T01:00:00+02:00",
            "2024-10-27T02:00:00+02:00",
            "2024-10-27T02:00:00+01:00",
            "2024-10-27T03:00:00+01:00",
        ],
        utc=True,
    ).tz_convert("Europe/Berlin")
    fresh = pd.DataFrame({"date": stamps, "v": [1.0, 2.0, 3.0, 4.0]})
    path = tmp_path / "x.csv"
    first = incremental.upsert(fresh.iloc[0:0], fresh, ["date"])
    assert len(first) == 4
    first.to_csv(path, index=False)
    stored = incremental.read_existing(path, fresh, ["v"])
    assert incremental.select_new(fresh, stored, ["date"], ["v"]).empty
    merged = incremental.upsert(stored, fresh, ["date"])
    assert len(merged) == 4
    assert str(merged["date"].dt.tz) == "Europe/Berlin"
    assert merged["date"].tolist() == stamps.tolist()


_LOCAL_TIMES = [
    "2024-10-27T01:30:00+01:00",
    "2024-10-27T01:30:00+00:00",
    "2024-10-27T02:30:00+00:00",
]


def test_local_times_across_a_clock_change_keep_their_offsets(tmp_path: Path) -> None:
    """This test checks times kept as text whose offset from UTC changes, as local times do."""
    path = tmp_path / "price.csv"
    fresh = pd.DataFrame({"date": _LOCAL_TIMES, "v": [1.0, 2.0, 3.0]})
    fresh.to_csv(path, index=False)
    stored = incremental.read_existing(path, fresh, ["v"])
    merged = incremental.upsert(stored, fresh.assign(v=[1.0, 2.5, 3.0]), ["date"])
    assert merged["v"].tolist() == [1.0, 2.5, 3.0]
    merged.to_csv(path, index=False)
    assert pd.read_csv(path)["date"].tolist() == [
        time.replace("T", " ") for time in _LOCAL_TIMES
    ]
    vintages = fresh.assign(vintage="2024-11-01")
    published = incremental.import_vintages(stored, vintages, ["date"])
    assert len(incremental.as_of(published, ["date"])) == 3


@pytest.mark.parametrize(
    ("times", "utc"),
    [
        # A time without an offset counts as UTC, whatever stands before it.
        (
            ["2024-10-27T01:30:00+01:00", "2024-10-27T01:30:00", None],
            ["2024-10-27T00:30:00", "2024-10-27T01:30:00", ""],
        ),
        # Before 1911 clocks in Paris were 9 minutes and 21 seconds ahead.
        (
            ["1905-01-01T00:00:00+00:09:21", "1920-01-01T00:00:00+00:00"],
            ["1904-12-31T23:50:39", "1920-01-01T00:00:00"],
        ),
        # Days nanoseconds cannot hold, beside times of one offset and of two.
        (["1600-01-01T00:00:00+01:00"], ["1599-12-31T23:00:00"]),
        (
            ["9999-12-31T00:00:00+00:00", *_LOCAL_TIMES[:2]],
            ["9999-12-31T00:00:00", "2024-10-27T00:30:00", "2024-10-27T01:30:00"],
        ),
        # The first and last hour of the calendar, before it and after it in UTC.
        (
            ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-05:00"],
            ["0000-12-31T23:00:00", "10000-01-01T04:59:59"],
        ),
        (["0001-01-01T00:00:00+00:09:21"], ["0000-12-31T23:50:39"]),
        # A year or a month stands for its first day, however early or late.
        (["1600", "2024"], ["1600-01-01T00:00:00", "2024-01-01T00:00:00"]),
        (["9999-12", "2024-05"], ["9999-12-01T00:00:00", "2024-05-01T00:00:00"]),
        (["0900-01-01", "900-01-02"], ["0900-01-01T00:00:00", "0900-01-02T00:00:00"]),
    ],
)
def test_dates_of_every_form_are_read(times: list[str | None], utc: list[str]) -> None:
    """This test checks columns that :func:`pandas.to_datetime` cannot read, or not on every version."""
    frame = pd.DataFrame({"date": times, "v": range(len(times))})
    assert incremental.key_strings(frame, ["date"])["date"].tolist() == utc
    merged = incremental.upsert(frame, frame.assign(v=9), ["date"])
    assert merged["v"].tolist() == [9] * len(times)
    # The merged dates are the same times, held as timestamps.
    assert incremental.key_strings(merged, ["date"])["date"].tolist() == sorted(utc)


def test_read_existing_text_cols_keep_missing(tmp_path: Path) -> None:
    """This function checks that a blank stored label stays missing, so it matches the fresh row again."""
    path = tmp_path / "x.csv"
    pd.DataFrame({"period": ["2024-01", None], "v": [1.0, 2.0]}).to_csv(
        path, index=False
    )
    fresh = pd.DataFrame({"period": ["2024-01", None], "v": [1.0, 2.0]})
    stored = incremental.read_existing(path, fresh, ["v"], text_cols=["period"])
    assert stored["period"].isna().tolist() == [False, True]
    assert stored["period"].iloc[0] == "2024-01"
    assert incremental.select_new(fresh, stored, ["period"], ["v"]).empty


# --------------------------------------------------------------------------- #
# Revisions kept: upsert(revisions="keep"), as_of, revision_report
# --------------------------------------------------------------------------- #

KEYS = ["date", "code"]


def _gdp(values: list[float], codes: tuple[str, ...] = ("PT", "ES")) -> pd.DataFrame:
    """
    This function returns one fetch of a two-country quarterly series.

    Args:
        values (list[float]): One value per code, for 2024-01-01.
        codes (tuple[str, ...]): The codes.

    Returns:
        pd.DataFrame: Columns ``date``, ``code``, ``value``.
    """
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"] * len(codes)),
            "code": list(codes),
            "value": values,
        }
    )


def _keep(existing: pd.DataFrame, fresh: pd.DataFrame, vintage: str) -> pd.DataFrame:
    """
    This function upserts with revisions kept.

    Args:
        existing (pd.DataFrame): Stored rows.
        fresh (pd.DataFrame): Fetched rows.
        vintage (str): When ``fresh`` was fetched.

    Returns:
        pd.DataFrame: The merged rows.
    """
    return incremental.upsert(existing, fresh, KEYS, revisions="keep", vintage=vintage)


def test_keep_adds_only_new_or_revised_rows() -> None:
    """This function checks that unchanged rows add nothing and revisions are appended."""
    first = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30")
    assert first["vintage"].tolist() == ["2024-04-30"] * 2
    assert first["vintage_kind"].tolist() == ["backfilled"] * 2
    same = _keep(first, _gdp([1.0, 2.0]), "2024-05-31")
    assert len(same) == 2
    revised = _keep(same, _gdp([1.5, 2.0]), "2024-06-30T12:00:00+02:00")
    assert len(revised) == 3
    pt = revised[revised["code"] == "PT"]
    assert pt["value"].tolist() == [1.0, 1.5]
    assert pt["vintage"].tolist() == ["2024-04-30", "2024-06-30T10:00:00Z"]
    assert pt["vintage_kind"].tolist() == ["backfilled", "fetched"]


def test_keep_survives_a_csv_round_trip(tmp_path: Path) -> None:
    """This function checks that a stored CSV re-read as text adds no false revisions."""
    path = tmp_path / "gdp.csv"
    stored = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([110.0, 0.1 + 0.2]), "2024-04-30")
    stored.to_csv(path, index=False)
    again = incremental.read_existing(path, _gdp([1.0, 2.0]), ["value"])
    merged = _keep(again, _gdp([110.0, 0.1 + 0.2]), "2024-05-31")
    assert len(merged) == 2
    revised = _keep(again, _gdp([111.0, 0.1 + 0.2]), "2024-05-31")
    assert len(revised) == 3


def test_keep_treats_rows_without_vintage_as_oldest() -> None:
    """This function checks an extract stored before revisions were kept."""
    old = _gdp([1.0, 2.0])
    merged = _keep(old, _gdp([1.0, 3.0]), "2024-05-31")
    assert len(merged) == 3
    assert merged["vintage"].isna().sum() == 2
    known = incremental.as_of(merged, KEYS, "2024-01-01")
    assert known["value"].tolist() == [2.0, 1.0]


def test_keep_new_column_and_repeated_fresh_keys() -> None:
    """This function checks a column the store lacks and a key repeated in one fetch."""
    stored = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30")
    fresh = _gdp([1.0, 2.0]).assign(flag="p")
    flagged = _keep(stored, fresh, "2024-05-31")
    assert len(flagged) == 4
    twice = pd.concat([_gdp([9.0], ("PT",)), _gdp([1.0], ("PT",))])
    assert len(_keep(stored, twice, "2024-05-31")) == 2


def test_keep_refuses_bad_settings() -> None:
    """This function checks the errors of the revisions options."""
    stored = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30")
    with pytest.raises(ValueError, match="vintage 2024-04-30, later than 2024-01-01;"):
        _keep(stored, _gdp([3.0, 2.0]), "2024-01-01")
    with pytest.raises(ValueError, match="vintage must be a time"):
        _keep(stored, _gdp([3.0, 2.0]), "not a time")
    with pytest.raises(ValueError, match="vintage must be a time"):
        _keep(stored, _gdp([3.0, 2.0]), "NaT")
    with pytest.raises(ValueError, match="cannot be a key column"):
        incremental.upsert(
            stored, _gdp([1.0, 2.0]), KEYS, revisions="keep", vintage_col="code"
        )
    with pytest.raises(ValueError, match="revisions must be"):
        incremental.upsert(stored, _gdp([1.0, 2.0]), KEYS, revisions=cast("Any", "all"))


def test_keep_refuses_several_vintages_of_one_key(tmp_path: Path) -> None:
    """This test checks a provider's history passed to an update, which kept its last row only."""
    path = tmp_path / "gdp.csv"
    for dry_run in (True, False):
        with pytest.raises(ValueError, match=r"several vintages of one key .*import_"):
            _update(path, _alfred(), revisions="keep", dry_run=dry_run)
    assert not path.exists()
    with pytest.raises(ValueError, match="several vintages of one key"):
        _keep(_gdp([1.0, 2.0]).iloc[0:0], _alfred(), "2024-05-31")
    # One vintage for each key is replaced by the time of the fetch.
    latest = incremental.as_of(_alfred(), KEYS)
    kept = _keep(latest.iloc[0:0], latest, "2024-05-31")
    assert kept["vintage"].tolist() == ["2024-05-31"]


def test_keep_default_vintage_is_now() -> None:
    """This function checks that the vintage defaults to the current UTC time."""
    merged = incremental.upsert(
        _gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), KEYS, revisions="keep"
    )
    stamp = pd.Timestamp(merged["vintage"].iloc[0])
    assert abs(pd.Timestamp.now(tz="UTC") - stamp) < pd.Timedelta(minutes=1)


def test_replace_is_unchanged_by_default() -> None:
    """This function checks that the default still overwrites a revised row."""
    merged = incremental.upsert(_gdp([1.0, 2.0]), _gdp([1.5, 2.0]), KEYS)
    assert merged["value"].tolist() == [2.0, 1.5]
    assert "vintage" not in merged.columns


def test_as_of_rebuilds_each_vintage() -> None:
    """This function checks the data as known at, between and before vintages."""
    rows = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0], ("PT",)), "2024-04-30")
    rows = _keep(rows, _gdp([1.5, 7.0]), "2024-06-30")
    assert incremental.as_of(rows, KEYS, "2024-05-15")["value"].tolist() == [1.0]
    latest = incremental.as_of(rows, KEYS)
    assert sorted(latest["value"].tolist()) == [1.5, 7.0]
    assert incremental.as_of(rows, KEYS, "2024-01-01").empty
    with pytest.raises(ValueError, match="vintage must be a time"):
        incremental.as_of(rows, KEYS, "soon")


def test_revision_report_lists_each_revision() -> None:
    """This function checks previous and revised values and the change."""
    rows = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30")
    rows = _keep(rows, _gdp([1.5, 2.0]), "2024-05-31")
    rows = _keep(rows, _gdp([1.25, 2.5]), "2024-06-30")
    report = incremental.revision_report(rows, KEYS)
    assert report.columns.tolist() == [
        *KEYS,
        "vintage",
        "previous",
        "revised",
        "change",
    ]
    assert report["code"].tolist() == ["ES", "PT", "PT"]
    assert report["previous"].tolist() == [2.0, 1.0, 1.5]
    assert report["revised"].tolist() == [2.5, 1.5, 1.25]
    assert report["change"].tolist() == [0.5, 0.5, -0.25]


def test_revision_report_ignores_other_columns_and_text_values() -> None:
    """This function checks rows changed elsewhere, text values, and no revisions."""
    rows = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30")
    flagged = _keep(rows, _gdp([1.0, 2.0]).assign(flag="p"), "2024-05-31")
    assert incremental.revision_report(flagged, KEYS).empty
    labels = _gdp([0.0], ("PT",)).assign(value=["low"])
    text = _keep(labels.iloc[0:0], labels, "2024-04-30")
    text = _keep(text, labels.assign(value=["high"]), "2024-05-31")
    report = incremental.revision_report(text, KEYS)
    assert report["revised"].tolist() == ["high"]
    assert report["change"].isna().all()


# --------------------------------------------------------------------------- #
# 0.11: value columns, vintage kinds and dates, provider vintages
# --------------------------------------------------------------------------- #


def _flagged(value: float, flag: str) -> pd.DataFrame:
    """
    This function returns one Portuguese observation with a status flag.

    Args:
        value (float): The value.
        flag (str): The status flag, such as ``"p"`` (provisional).

    Returns:
        pd.DataFrame: Columns ``date``, ``code``, ``value``, ``flag``.
    """
    return _gdp([value], ("PT",)).assign(flag=[flag])


def test_keep_value_cols_ignores_flag_only_changes() -> None:
    """This function checks that a flag change alone is no revision when value_cols is set."""
    stored = incremental.upsert(
        _flagged(1.0, "p").iloc[0:0],
        _flagged(1.0, "p"),
        KEYS,
        revisions="keep",
        value_cols=["value"],
        vintage="2024-04-30",
    )
    same = incremental.upsert(
        stored, _flagged(1.0, ""), KEYS, revisions="keep", value_cols=["value"]
    )
    assert len(same) == 1
    assert same["flag"].tolist() == ["p"]
    revised = incremental.upsert(
        stored,
        _flagged(1.2, ""),
        KEYS,
        revisions="keep",
        value_cols=["value"],
        vintage="2024-05-31",
    )
    assert revised["value"].tolist() == [1.0, 1.2]
    every_column = incremental.upsert(
        stored, _flagged(1.0, ""), KEYS, revisions="keep", vintage="2024-05-31"
    )
    assert len(every_column) == 2


def test_keep_vintage_dates_and_old_files() -> None:
    """This function checks date vintages and rows stored before the kind column existed."""
    old = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30T08:00:00")
    old = old.drop(columns=["vintage_kind"])
    merged = incremental.upsert(
        old, _gdp([1.5, 2.0]), KEYS, revisions="keep", vintage=dt.date(2024, 5, 31)
    )
    added = merged[merged["vintage"] == "2024-05-31"]
    assert added["vintage_kind"].tolist() == ["fetched"]
    assert merged["vintage_kind"].isna().sum() == 2


def _alfred() -> pd.DataFrame:
    """
    This function returns three published vintages of one value, as ALFRED gives them.

    Returns:
        pd.DataFrame: Columns ``date``, ``code``, ``value``, ``vintage``.
    """
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"] * 3),
            "code": ["PT"] * 3,
            "value": [1.0, 1.0, 1.4],
            "vintage": ["2024-02-15", "2024-03-15", dt.date(2024, 4, 15)],
        }
    )


def test_import_vintages_merges_published_history_in_order() -> None:
    """This function checks provider vintages older than a stored fetch."""
    stored = _keep(_gdp([1.0], ("PT",)).iloc[0:0], _gdp([1.4], ("PT",)), "2024-05-31")
    merged = incremental.import_vintages(stored, _alfred(), KEYS)
    assert merged["vintage"].tolist() == [
        "2024-02-15",
        "2024-03-15",
        "2024-04-15",
        "2024-05-31",
    ]
    assert merged["vintage_kind"].tolist() == ["published"] * 3 + ["backfilled"]
    report = incremental.revision_report(merged, KEYS)
    assert report["change"].round(6).tolist() == [0.4]
    known = incremental.as_of(merged, KEYS, "2024-03-31")
    assert known["value"].tolist() == [1.0]


def test_import_vintages_replaces_a_stored_vintage() -> None:
    """This function checks that a re-imported vintage replaces the stored row of that vintage."""
    first = incremental.import_vintages(_alfred().iloc[0:0], _alfred(), KEYS)
    fixed = _alfred().iloc[[2]].assign(value=[1.5])
    again = incremental.import_vintages(first, fixed, KEYS, value_cols=["value"])
    assert again["value"].tolist() == [1.0, 1.0, 1.5]


def test_import_vintages_in_two_calls_or_one() -> None:
    """This test corrects an early vintage after a later one, or a fetch, repeated its value."""
    history, fix = _alfred(), _alfred().iloc[[0]].assign(value=[0.9])
    none = history.iloc[0:0]
    first = incremental.import_vintages(none, history, KEYS)
    twice = incremental.import_vintages(first, fix, KEYS)
    once = incremental.import_vintages(none, pd.concat([history, fix]), KEYS)
    pd.testing.assert_frame_equal(twice, once)
    known = incremental.as_of(twice, KEYS, "2024-03-31")
    assert known["value"].tolist() == [1.0]
    fetched = _keep(none, _gdp([1.0], ("PT",)), "2024-03-01T10:00:00Z")
    both = incremental.import_vintages(fetched, history.iloc[[0]], KEYS)
    fixed = incremental.import_vintages(both, fix, KEYS)
    assert incremental.as_of(fixed, KEYS, "2024-03-31")["value"].tolist() == [1.0]
    report = incremental.revision_report(fixed, KEYS)
    assert report["change"].round(6).tolist() == [0.1]


def test_import_vintages_compares_keys_as_an_update_does() -> None:
    """This test checks keys and values that one table holds in another type than the other."""
    long = 9007199254740993
    fetched = pd.DataFrame({"k": [0.1], "day": ["2024-01-31"], "v": [long]})
    stored = incremental.upsert(
        fetched.iloc[0:0],
        fetched,
        ["k", "day"],
        revisions="keep",
        vintage="2024-05-31",
    )
    published = pd.DataFrame(
        {
            "k": pd.Series([0.1, 0.1], dtype="float32"),
            "day": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "v": [0.5, 1.5],
            "vintage": ["2024-05-31", "2024-03-31"],
        }
    )
    replaced = incremental.import_vintages(stored, published, ["k", "day"])
    assert replaced["v"].tolist() == [0.5, 1.5]
    added = incremental.import_vintages(stored, published[1:], ["k", "day"])
    assert added["v"].tolist() == [long, 1.5]
    assert added["k"].tolist() == [0.1, 0.1]
    # A column the source does not always send, such as a flag, may be named.
    named = incremental.import_vintages(
        stored, published, ["k", "day"], value_cols=["v", "flag"]
    )
    pd.testing.assert_frame_equal(named, replaced)


def test_import_vintages_refuses_value_columns_it_cannot_find() -> None:
    """This test checks a value column neither table has, which made every row look like a repeat."""
    stored = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0], ("PT",)), "2024-05-31")
    with pytest.raises(ValueError, match=r"value_cols names \['price'\]"):
        incremental.import_vintages(stored, _alfred(), KEYS, value_cols=["price"])
    names = _alfred()[[*KEYS, "vintage"]]
    assert len(incremental.import_vintages(names.iloc[0:0], names, KEYS)) == 3


@pytest.mark.parametrize(
    "vintage",
    [
        20240531,
        2024,
        1717149600,
        np.float64(1717149600),
        True,
        "2024",
        "2024-05",
        "201201",
        "05/06/2024",
        "1717149600",
        "now",
        "2024Q2",
        "2024-02-30",
        b"2024-05-31",
    ],
)
def test_unclear_vintages_are_refused_by_name(vintage: Any) -> None:
    """This test checks numbers and texts that pandas takes for another time, such as 1970."""
    named = f"vintage must be a time, got .*{re.escape(str(vintage))}"
    with pytest.raises(ValueError, match=named):
        incremental.import_vintages(
            _alfred().iloc[0:0], _alfred().assign(vintage=vintage), KEYS
        )
    with pytest.raises(ValueError, match=named):
        _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0], ("PT",)), vintage)
    with pytest.raises(ValueError, match=named):
        incremental.as_of(_alfred(), KEYS, vintage)


def test_a_vintage_before_the_year_1_in_utc_is_refused() -> None:
    """This test checks the first day of the calendar in a zone ahead of UTC, an empty date in some systems."""
    first = dt.datetime(1, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=5)))
    with pytest.raises(ValueError, match="vintage must be a time, got"):
        incremental.as_of(_alfred(), KEYS, first)


@pytest.mark.parametrize("missing", [None, pd.NaT, pd.NA, float("nan")])
def test_import_vintages_refuses_a_missing_vintage(missing: Any) -> None:
    """This test checks that a row without a date of publication is not stored as published now."""
    vintages = _alfred().assign(vintage=["2024-02-15", missing, "2024-04-15"])
    with pytest.raises(ValueError, match="vintage must be a time, got nan"):
        incremental.import_vintages(_alfred().iloc[0:0], vintages, KEYS)


@pytest.mark.parametrize("unit", ["ns", "us", "s"])
def test_import_vintages_reads_columns_of_dates(unit: str) -> None:
    """This test checks dates held as ``datetime64``, pandas' only column type for them, and as text."""
    days = pd.Series(pd.to_datetime(["2024-02-15", "2024-03-15", "2024-04-15"]))
    none = _alfred().iloc[0:0]
    for column in (
        days.dt.as_unit(cast("Any", unit)),
        days.dt.strftime("%Y%m%d"),
        days.dt.strftime("%d %b %Y"),
    ):
        rows = incremental.import_vintages(none, _alfred().assign(vintage=column), KEYS)
        assert rows["vintage"].tolist() == ["2024-02-15", "2024-03-15", "2024-04-15"]
    # The day begins in Chicago five hours after midnight UTC, the time stored
    # before.
    early = incremental.as_of(rows, KEYS, "2024-04-15T03:00:00Z", tz="America/Chicago")
    assert early["value"].tolist() == [1.0]
    timed = _alfred().assign(vintage=days + pd.to_timedelta([0, 0, 1], unit="h"))
    assert incremental.import_vintages(none, timed, KEYS)["vintage"].tolist() == [
        "2024-02-15T00:00:00Z",
        "2024-03-15T00:00:00Z",
        "2024-04-15T01:00:00Z",
    ]


def test_importing_again_corrects_dates_stored_as_midnight() -> None:
    """This test repairs a table of wrapkit 0.11.9, which stored a column of dates as midnight UTC."""
    stored = incremental.import_vintages(_alfred().iloc[0:0], _alfred(), KEYS)
    stored["vintage"] += "T00:00:00Z"
    stored = _keep(stored, _gdp([1.6], ("PT",)), "2024-05-15T00:00:00Z")
    dates = _alfred().assign(vintage=pd.to_datetime(_alfred()["vintage"]))
    repaired = incremental.import_vintages(stored, dates, KEYS)
    assert repaired["vintage"].tolist() == [
        "2024-02-15",
        "2024-03-15",
        "2024-04-15",
        "2024-05-15T00:00:00Z",
    ]
    # A time the provider gives stays apart from the date.
    times = _alfred().iloc[[2]].assign(vintage="2024-04-15T00:00:00Z")
    assert len(incremental.import_vintages(repaired, times, KEYS)) == 5


def test_import_vintages_refuses_bad_input() -> None:
    """This function checks the errors of import_vintages."""
    with pytest.raises(ValueError, match="has no 'vintage' column"):
        incremental.import_vintages(_gdp([1.0, 2.0]), _gdp([1.0, 2.0]), KEYS)
    with pytest.raises(ValueError, match="cannot be a key column"):
        incremental.import_vintages(_alfred(), _alfred(), [*KEYS, "vintage"])
    with pytest.raises(ValueError, match="vintage must be a time"):
        incremental.import_vintages(_alfred(), _alfred().assign(vintage="later"), KEYS)


def test_as_of_dates_cover_the_day_in_the_zone() -> None:
    """This function checks date cut-offs and date vintages in a provider's time zone."""
    rows = incremental.import_vintages(_alfred().iloc[0:0], _alfred(), KEYS)
    rows = _keep(rows, _gdp([2.0], ("PT",)), "2024-04-20T23:30:00Z")
    assert incremental.as_of(rows, KEYS, "2024-04-20")["value"].tolist() == [2.0]
    assert incremental.as_of(rows, KEYS, dt.date(2024, 4, 19))["value"].tolist() == [
        1.4
    ]
    chicago = "America/Chicago"
    # 03:00 UTC on 15 April is still 14 April in Chicago: not yet published.
    early = incremental.as_of(rows, KEYS, "2024-04-15T03:00:00Z", tz=chicago)
    late = incremental.as_of(rows, KEYS, "2024-04-15T06:00:00Z", tz=chicago)
    assert early["value"].tolist() == [1.0]
    assert late["value"].tolist() == [1.4]


@pytest.mark.parametrize(
    ("zone", "day", "start"),
    [
        ("UTC", "2024-05-31", "2024-05-31T00:00:00"),
        ("America/Chicago", "2024-03-10", "2024-03-10T06:00:00"),
        # The clocks go from midnight to 01:00: the day has no midnight.
        ("America/Sao_Paulo", "2018-11-04", "2018-11-04T03:00:00"),
        ("Africa/Cairo", "2024-04-26", "2024-04-25T22:00:00"),
        ("Asia/Beirut", "2024-03-31", "2024-03-30T22:00:00"),
        ("America/Havana", "2024-03-10", "2024-03-10T05:00:00"),
        # They go from 00:01 to 01:01: the day begins at midnight.
        ("America/St_Johns", "1990-04-01", "1990-04-01T03:30:00"),
        # They go from midnight back to 23:00: the day begins an hour later.
        ("America/Sao_Paulo", "2018-02-18", "2018-02-18T03:00:00"),
        ("Asia/Beirut", "2024-10-27", "2024-10-26T22:00:00"),
        # They go from 01:00 back to midnight: the day begins the first time.
        ("America/Havana", "2024-11-03", "2024-11-03T04:00:00"),
        # Samoa left 30 December 2011 out: that day ends as it begins.
        ("Pacific/Apia", "2011-12-30", "2011-12-30T10:00:00"),
        ("Pacific/Apia", "2011-12-31", "2011-12-30T10:00:00"),
        # Local mean time, 9 minutes and 21 seconds ahead of UTC.
        ("Europe/Paris", "1905-01-01", "1904-12-31T23:50:39"),
        ("+05:30", "2024-05-31", "2024-05-30T18:30:00"),
    ],
)
def test_a_day_begins_when_the_clocks_first_show_it(
    zone: str, day: str, start: str
) -> None:
    """This test checks the first second of a day, for a date vintage and for a date cut-off."""
    first = pd.Timestamp(start)
    row = _alfred().iloc[[0]]
    day_before = dt.date.fromisoformat(day) - dt.timedelta(days=1)
    for moment, begun in ((first - pd.Timedelta(seconds=1), False), (first, True)):
        time = moment.isoformat() + "Z"
        published = incremental.as_of(row.assign(vintage=day), KEYS, time, tz=zone)
        assert len(published) == begun
        fetched = incremental.as_of(row.assign(vintage=time), KEYS, day_before, tz=zone)
        assert len(fetched) != begun


@pytest.mark.parametrize("zone", ["America/Sao_Paulo", "Pacific/Apia", "Asia/Beirut"])
def test_the_days_of_a_zone_are_those_its_clocks_show(zone: str) -> None:
    """This test compares the days of 2011 to 2019 with a look at the clocks every hour."""
    clock = ZoneInfo(zone)
    hour = dt.datetime(2011, 1, 1, tzinfo=dt.UTC)
    shown: dict[dt.date, dt.datetime] = {}
    while hour.year < 2020:
        shown.setdefault(hour.astimezone(clock).date(), hour)
        hour += dt.timedelta(hours=1)
    days = list(shown)[1:]
    found = [incremental._day_start(day, clock) for day in days]
    assert found == [shown[day] for day in days]


def test_the_first_and_last_day_of_the_calendar() -> None:
    """This test checks ``0001-01-01`` and ``9999-12-31``, which providers write for "still current"."""
    rows = _alfred().assign(vintage=["0001-01-01", "2024-03-15", "9999-12-31"])
    for zone in ("UTC", "Asia/Tokyo", "America/Chicago"):
        known = incremental.as_of(rows, KEYS, "9999-12-31", tz=zone)
        assert known["value"].tolist() == [1.4]
        known = incremental.as_of(rows, KEYS, "2024-12-31", tz=zone)
        assert known["value"].tolist() == [1.0]
        assert len(incremental.as_of(rows, KEYS, "0001-01-01", tz=zone)) == 1


def test_a_published_date_and_a_fetch_of_one_day_are_ordered_in_the_zone(
    tmp_path: Path,
) -> None:
    """This test checks a fetch made in the evening in Chicago, already the next day in UTC."""
    chicago = "America/Chicago"
    none, value = _gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0], ("PT",))
    fetched = _keep(none, value, "2024-04-15T03:00:00Z")
    rows = incremental.import_vintages(fetched, _alfred().iloc[[2]], KEYS)
    report = incremental.revision_report(rows, KEYS, tz=chicago)
    assert report["change"].round(6).tolist() == [0.4]
    path = tmp_path / "gdp.csv"
    rows.to_csv(path, index=False)
    # The value goes back to 1.0. In UTC the first fetch is the latest vintage.
    keep: dict[str, Any] = {"revisions": "keep", "vintage": "2024-04-15T12:00:00Z"}
    assert _update(path, value, **keep, dry_run=True).revised == 0
    assert _update(path, value, **keep, tz=chicago).revised == 1
    assert len(pd.read_csv(path)) == 3
    # A date counts from its start in the zone, two hours after the fetch.
    revised = _gdp([1.2], ("PT",))
    keep["vintage"] = dt.date(2024, 4, 15)
    later = incremental.upsert(fetched, revised, KEYS, **keep, tz=chicago)
    assert incremental.as_of(later, KEYS, tz=chicago)["value"].tolist() == [1.2]
    with pytest.raises(ValueError, match="later than 2024-04-15"):
        incremental.upsert(fetched, revised, KEYS, **keep)


# --------------------------------------------------------------------------- #
# 0.11: update_frame, the run log, look-back windows
# --------------------------------------------------------------------------- #


def _update(
    path: Path, fresh: pd.DataFrame, **options: Any
) -> incremental.UpdateResult:
    """
    This function updates ``path`` keyed by date and code, reading ``value`` as numbers.

    Args:
        path (Path): The CSV.
        fresh (pd.DataFrame): The fetched rows.
        **options (Any): Further :func:`incremental.update_frame` options.

    Returns:
        incremental.UpdateResult: The outcome.
    """
    return incremental.update_frame(path, fresh, KEYS, number_cols=["value"], **options)


def test_update_frame_creates_then_skips_an_unchanged_file(tmp_path: Path) -> None:
    """This function checks the first run, an unchanged run and the status lines."""
    path = tmp_path / "gdp.csv"
    path.write_text("date,code,value\n", encoding="utf-8")
    first = _update(path, _gdp([1.0, 2.0]))
    assert (first.created, first.written, first.rows, first.new) == (True, True, 2, 2)
    assert first.summary() == f"Created {path} with 2 rows"
    before = path.read_bytes()
    second = _update(path, _gdp([1.0, 2.0]))
    assert (second.written, second.new, second.revised) == (False, 0, 0)
    assert second.summary() == f"{path} is up to date (2 rows)"
    assert path.read_bytes() == before
    assert not path.with_name("gdp.csv.updates.jsonl").exists()


def test_update_frame_counts_new_and_revised_rows(tmp_path: Path) -> None:
    """This function checks the counts, the summary and the replace mode's file."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0], ("PT",)))
    result = _update(path, _gdp([1.5, 2.0]))
    assert (result.new, result.revised, result.rows) == (1, 1, 2)
    assert result.changes["code"].tolist() == ["PT", "ES"]
    assert result.summary() == f"Added 1 new and 1 revised rows -> {path} (2 rows)"
    stored = pd.read_csv(path)
    assert sorted(stored["value"].tolist()) == [1.5, 2.0]


def test_update_frame_keeps_revisions_and_logs_every_run(tmp_path: Path) -> None:
    """This function checks keep mode: vintages, the run log and its reader."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]), revisions="keep", vintage="2024-04-30")
    _update(path, _gdp([1.0, 2.0]), revisions="keep", vintage="2024-05-31")
    third = _update(path, _gdp([1.5, 2.0]), revisions="keep", vintage="2024-06-30")
    assert (third.revised, third.rows, third.vintage) == (1, 3, "2024-06-30")
    log = incremental.read_update_log(path)
    assert log["vintage"].tolist() == ["2024-04-30", "2024-05-31", "2024-06-30"]
    assert log["written"].tolist() == [True, False, True]
    assert log["rows"].tolist() == [2, 2, 3]
    assert log["sha256"].iloc[-1] == hashlib.sha256(path.read_bytes()).hexdigest()
    same = incremental.read_update_log(tmp_path / "gdp.csv.updates.jsonl")
    assert len(same) == 3
    stored = incremental.read_existing(path, _gdp([1.0, 2.0]), ["value"])
    assert incremental.as_of(stored, KEYS, "2024-06-01")["value"].tolist() == [2.0, 1.0]


def test_update_frame_dry_run_writes_nothing(tmp_path: Path) -> None:
    """This function checks a dry run on a new and on an existing file."""
    path = tmp_path / "gdp.csv"
    plan = _update(path, _gdp([1.0, 2.0]), dry_run=True, log=True)
    assert (
        plan.summary() == f"Would add 2 new and 0 revised rows to {path} (a new file)"
    )
    assert not path.exists()
    assert incremental.read_update_log(path).empty
    _update(path, _gdp([1.0, 2.0]))
    plan = _update(path, _gdp([1.0, 3.0]), dry_run=True)
    assert plan.summary() == f"Would add 0 new and 1 revised rows to {path}"
    assert pd.read_csv(path)["value"].tolist() == [2.0, 1.0]


@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_codes_once_written_with_decimals_are_not_stored_twice(
    tmp_path: Path, revisions: str
) -> None:
    """This test checks a file with ``110.0`` where ``tidy_frame`` now gives ``110``, and the advice for it."""
    path = tmp_path / "trade.csv"
    options: dict[str, Any] = {"number_cols": ["value"], "revisions": revisions}
    keys = ["date", "code"]

    def fetch(codes: list[str | None], values: list[float]) -> pd.DataFrame:
        """This function returns one fetch."""
        codes_text = pd.Series(codes, dtype="string")
        return pd.DataFrame({"date": "2024-01-01", "code": codes_text, "value": values})

    old = ["110.0", "-20.0", "2.5", "1.2.0", "A.0", None]
    new = ["110", "-20", "2.5", "1.2.0x", "A", None]
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for day, value in ((1, 0.5), (2, 1.0)):
        rows = fetch(old, [value, *values[1:]])
        incremental.update_frame(path, rows, keys, vintage=f"2024-05-0{day}", **options)
    before = path.read_bytes()
    fresh = fetch(new, values)
    for dry_run in (True, False):
        with pytest.raises(
            ValueError, match=r"'-20\.0' in column 'code'.* have '-20'"
        ) as raised:
            incremental.update_frame(path, fresh, keys, dry_run=dry_run, **options)
        assert "keep_default_na=False" in str(raised.value)
    assert path.read_bytes() == before
    # The advice: the rows are then the ones stored, with every vintage.
    text = pd.read_csv(path, dtype=str, keep_default_na=False)
    text["code"] = text["code"].str.replace(r"^(-?\d+)\.0$", r"\1", regex=True)
    io.write_frame(text, path)
    assert path.read_bytes() == before.replace(b"110.0", b"110").replace(
        b"-20.0", b"-20"
    )
    known = fetch(["110", "-20", "2.5", None], [1.0, 2.0, 3.0, 6.0])
    result = incremental.update_frame(path, known, keys, **options)
    assert (result.new, result.revised, result.written) == (0, 0, False)
    result = incremental.update_frame(
        path, known.assign(value=[9.0, 2.0, 3.0, 6.0]), keys, **options
    )
    assert (result.new, result.revised) == (0, 1)
    codes = incremental.read_existing(path, fresh)["code"]
    assert (codes == "110").sum() == (3 if revisions == "keep" else 1)


@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_rows_already_stored_under_both_spellings(
    tmp_path: Path, revisions: str
) -> None:
    """This test checks that no repair is advised that could bring an older value back."""
    path = tmp_path / "trade.csv"
    options: dict[str, Any] = {"number_cols": ["value"], "revisions": revisions}

    def fetch(codes: list[str], values: list[float]) -> pd.DataFrame:
        """This function returns one fetch."""
        return pd.DataFrame({"code": codes, "value": values})

    for day, rows in (
        (1, fetch(["110.0", "120.0"], [1.0, 5.0])),
        (2, fetch(["110", "9.0"], [1.5, 7.0])),
    ):
        incremental.update_frame(
            path, rows, ["code"], vintage=f"2024-05-0{day}", **options
        )
    advice = "into a new file" if revisions == "replace" else "stored vintages are kept"
    with pytest.raises(ValueError, match=rf"'120\.0' in column 'code'.*{advice}"):
        incremental.update_frame(path, fetch(["120"], [5.0]), ["code"], **options)


def test_old_spellings_are_noticed_in_rows_the_caller_read(tmp_path: Path) -> None:
    """This test checks the functions a wrapper calls itself, on a file with ``110.0``."""
    path = tmp_path / "trade.csv"
    old = pd.DataFrame({"code": ["110.0", "120.0"], "value": [1.0, 2.0]})
    incremental.update_frame(path, old, ["code"], number_cols=["value"])
    fresh = old.assign(code=["110", "120"])
    stored = incremental.read_existing(path, fresh, ["value"])
    match = r"The stored table has the code '110\.0'.*removesuffix"
    with pytest.raises(ValueError, match=match):
        incremental.select_new(fresh, stored, ["code"], ["value"])
    with pytest.raises(ValueError, match=match):
        incremental.import_vintages(
            stored, fresh.assign(vintage="2024-05-31"), ["code"]
        )
    # upsert is the way to store them as different codes.
    assert len(incremental.upsert(stored, fresh, ["code"])) == 4
    stored["code"] = stored["code"].str.removesuffix(".0")
    assert incremental.select_new(fresh, stored, ["code"], ["value"]).empty


@pytest.mark.parametrize(
    ("stored", "fresh", "new"),
    [
        (["12", "12.0"], ["12"], 0),
        (["12.0", "12.1"], ["12", "12.0"], 1),
        (["12.0"], ["12", "3.0"], 2),
        (["A.0", "1.2.0"], ["A", "1.2"], 2),
        (["12.0"], ["012", "120"], 2),
        ([12.0, 2.5], ["12", "2.5"], 0),
        (["12.0"], [12], 0),
    ],
)
def test_text_codes_with_and_without_decimals_pass(
    tmp_path: Path, stored: list[Any], fresh: list[Any], new: int
) -> None:
    """This test checks codes that a source tells apart by their decimals, and numbers."""
    path = tmp_path / "codes.csv"
    for codes in (stored, fresh):
        frame = pd.DataFrame({"code": codes, "value": 1.0})
        numbers = ["value"] if isinstance(stored[0], str) else ["value", "code"]
        result = incremental.update_frame(
            path, frame, ["code"], number_cols=numbers, date_cols=()
        )
    assert result.new == new


@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_two_codes_the_update_takes_for_one_can_be_merged(
    tmp_path: Path, revisions: Any
) -> None:
    """This test checks the other advice: ``12`` first comes alone, to a file that has ``12.0``."""
    path = tmp_path / "codes.csv"
    old = pd.DataFrame({"code": ["12.0"], "value": [1.0]})
    fresh = old.assign(code="12")
    options: dict[str, Any] = {"number_cols": ["value"], "revisions": revisions}
    incremental.update_frame(path, old, ["code"], **options)
    with pytest.raises(ValueError, match="merge with upsert, with the same rev"):
        incremental.update_frame(path, fresh, ["code"], **options)
    stored = incremental.read_existing(path, fresh, ["value"])
    merged = incremental.upsert(stored, fresh, ["code"], revisions=revisions)
    io.write_frame(merged, path)
    # From then on the file has both, and updates pass.
    result = incremental.update_frame(path, fresh, ["code"], **options)
    assert (result.new, result.revised, result.rows) == (0, 0, 2)


@pytest.mark.parametrize("values", [[1.0, 2.0], [1.0, 3.0]])
@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"revisions": "kept"}, "revisions must be"),
        ({"vintage": "2024-04-30"}, "later than 2024-04-30"),
        ({"vintage": "soon"}, "vintage must be a time"),
        ({"vintage_col": "code"}, "cannot be a key column"),
        ({"value_cols": ["Value"]}, "value_cols names"),
    ],
)
def test_update_frame_checks_its_options_before_it_compares(
    tmp_path: Path, values: list[float], options: dict[str, Any], match: str
) -> None:
    """This test checks that a dry run and an unchanged run raise what an update that writes would."""
    path = tmp_path / "gdp.csv"
    log = path.with_name("gdp.csv.updates.jsonl")
    _update(path, _gdp([1.0, 2.0]), revisions="keep", vintage="2024-05-31")
    before = path.read_bytes(), log.read_bytes()
    options = {"revisions": "keep", "vintage": "2024-06-30", **options}
    for dry_run in (True, False):
        with pytest.raises(ValueError, match=match):
            _update(path, _gdp(values), dry_run=dry_run, **options)
    assert (path.read_bytes(), log.read_bytes()) == before


def test_update_frame_dry_run_raises_what_the_write_would(tmp_path: Path) -> None:
    """This test checks a missing folder and, with a record, two names that a CSV cannot tell apart."""
    path = tmp_path / "missing" / "gdp.csv"
    twice = _gdp([1.0, 2.0]).assign(a=1, b=2).rename(columns={"a": 2024, "b": "2024"})
    for dry_run in (True, False):
        with pytest.raises(OSError, match="non-existent directory"):
            _update(path, _gdp([1.0, 2.0]), dry_run=dry_run)
        with pytest.raises(ValueError, match="unique column names"):
            _update(tmp_path / "gdp.csv", twice, dry_run=dry_run, record=[])
    assert list(tmp_path.iterdir()) == []


def test_update_frame_orders_vintages_in_the_zone(tmp_path: Path) -> None:
    """This test checks an update made on the evening before in UTC-6, on a dry run and when nothing changed."""
    path = tmp_path / "gdp.csv"
    keep: dict[str, Any] = {"revisions": "keep", "tz": "America/Chicago"}
    _update(path, _gdp([1.0], ("PT",)), vintage="2024-02-01", **keep)
    before = path.read_bytes()
    for value, dry_run in ((2.0, True), (2.0, False), (1.0, True), (1.0, False)):
        with pytest.raises(ValueError, match="hold vintage 2024-02-01, later than"):
            _update(
                path,
                _gdp([value], ("PT",)),
                vintage="2024-02-01T03:00:00Z",
                dry_run=dry_run,
                **keep,
            )
    assert path.read_bytes() == before
    fresh = _gdp([2.0], ("PT",))
    result = _update(path, fresh, vintage="2024-02-01T07:00:00Z", **keep)
    assert result.revised == 1


def test_update_frame_dry_run_counts_the_rows_of_the_update(tmp_path: Path) -> None:
    """This test checks ``rows`` when the update also merges stored rows that repeat a key."""
    path = tmp_path / "gdp.csv"
    pd.concat([_gdp([1.0, 2.0]), _gdp([1.5, 2.0])]).to_csv(path, index=False)
    fresh = _gdp([1.7, 3.0], ("PT", "FR"))
    plan = _update(path, fresh, dry_run=True)
    done = _update(path, fresh)
    assert (plan.new, plan.revised, plan.rows) == (done.new, done.revised, done.rows)
    assert done.rows == 3


@pytest.mark.parametrize("revisions", ["replace", "keep"])
@pytest.mark.parametrize("marker", ["..", ":", "c", "n/a", "NA"])
def test_update_frame_keeps_text_markers_among_numbers(
    tmp_path: Path, marker: str, revisions: Any
) -> None:
    """This test checks that a marker stays in rows the fetch does not cover, and is no revision."""
    path = tmp_path / "gdp.csv"
    first = _gdp([5.0, 6.0]).astype({"value": object})
    first.loc[1, "value"] = marker
    options = {"revisions": revisions}
    _update(path, first, vintage="2024-04-30", **options)
    before = path.read_bytes()
    assert not _update(path, first, vintage="2024-05-31", **options).written
    assert path.read_bytes() == before
    added = _update(path, _gdp([7.0], ("FR",)), vintage="2024-06-30", **options)
    assert (added.new, added.revised) == (1, 0)
    stored = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert stored.set_index("code")["value"].to_dict() == {
        "ES": marker, "FR": "7.0", "PT": "5.0"
    }  # fmt: skip
    # A number in the marker's place, or a marker in a number's, is a revision.
    revised = _update(path, _gdp([5.0, 6.0]), vintage="2024-07-31", **options)
    assert revised.changes["code"].tolist() == ["ES"]


def test_update_frame_reads_text_in_number_cols_as_numbers(tmp_path: Path) -> None:
    """This test checks a source that sends its numbers as text."""
    path = tmp_path / "gdp.csv"
    fresh = _gdp([0.0, 0.0]).assign(value=["1.10", "007"])
    _update(path, fresh)
    assert not _update(path, fresh).written
    assert not _update(path, _gdp([1.1, 7.0])).written
    assert _update(path, _gdp([1.1, 7.5])).revised == 1


def test_update_frame_sees_text_that_changes_its_zeros(tmp_path: Path) -> None:
    """This test checks that a text value going from ``2`` to ``2.0`` is stored."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]).assign(version="2"))
    result = _update(path, _gdp([1.0, 2.0]).assign(version=["2.0", "2"]))
    assert result.changes["code"].tolist() == ["PT"]
    stored = pd.read_csv(path, dtype=str)
    assert stored.set_index("code")["version"].to_dict() == {"ES": "2", "PT": "2.0"}


def test_update_frame_stores_a_label_with_the_next_change(tmp_path: Path) -> None:
    """This test checks replace mode when a column outside ``value_cols`` changes."""
    path = tmp_path / "gdp.csv"
    options: dict[str, Any] = {"value_cols": ["value"]}
    _update(path, _gdp([1.0, 2.0]).assign(status="p"), **options)
    final = _gdp([1.0, 2.0]).assign(status=["final", "p"])
    assert not _update(path, final, **options).written
    result = _update(path, final.assign(value=[1.0, 2.5]), **options)
    assert result.changes["code"].tolist() == ["ES"]
    stored = pd.read_csv(path).set_index("code")["status"]
    assert stored.to_dict() == {"ES": "p", "PT": "final"}


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
def test_update_frame_writes_float32_as_the_source_spells_it(
    tmp_path: Path, dtype: Any
) -> None:
    """This test checks that rows added below do not turn 0.3 into 0.30000001192092896."""
    path = tmp_path / "gdp.csv"
    values = _gdp([0.3, 1e10]).astype({"value": dtype})
    _update(path, values.iloc[:1])
    _update(path, values)
    assert pd.read_csv(path, dtype=str)["value"].tolist() == ["10000000000.0", "0.3"]
    # A file that an earlier version wrote is left as it is.
    path.write_text(
        path.read_text("utf-8").replace("0.3", "0.30000001192092896"), encoding="utf-8"
    )
    before = path.read_bytes()
    assert not _update(path, values).written
    assert path.read_bytes() == before


@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_update_frame_finds_datetime_columns_that_are_not_named(
    tmp_path: Path, revisions: Any
) -> None:
    """This test checks a release time, as a value and as a key, beside the column in ``date_cols``."""
    full = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
            "released": _NAIVE[:3],
            "value": [1.0, 2.0, 3.0],
        }
    )
    for keys in (["date"], ["date", "released"]):
        path = tmp_path / f"{len(keys)}.csv"
        for day, rows in enumerate((full.iloc[1:], full, full.iloc[1:]), start=1):
            result = incremental.update_frame(
                path, rows, keys, number_cols=["value"], revisions=revisions,
                vintage=f"2024-05-0{day}",
            )  # fmt: skip
            assert (result.revised, result.rows) == (0, 2 if day == 1 else 3)
        assert not result.written


def test_fetched_rows_with_a_vintage_column_of_timestamps(tmp_path: Path) -> None:
    """This test checks that the vintages stored are not taken for a date column of the fresh rows."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0], ("PT",)), revisions="keep", vintage="2024-02-01")
    fresh = _gdp([2.0], ("PT",)).assign(vintage=pd.to_datetime(["2024-02-01"]))
    result = _update(path, fresh, revisions="keep", vintage="2024-02-02T10:00:00Z")
    assert (result.new, result.revised) == (0, 1)
    stored = incremental.read_existing(path, fresh, ["value"])
    assert stored["vintage"].tolist() == ["2024-02-01", "2024-02-02T10:00:00Z"]
    # With "replace" such a column is data like any other.
    path.unlink()
    _update(path, fresh)
    later = fresh.assign(vintage=pd.to_datetime(["2024-03-01"]))
    assert (_update(path, fresh).written, _update(path, later).revised) == (False, 1)


def test_update_frame_joins_rows_an_undeclared_date_key_stored_twice(
    tmp_path: Path,
) -> None:
    """This test checks a file where wrapkit 0.11.9 and earlier stored one key in two spellings."""
    path = tmp_path / "s.csv"
    path.write_text(
        "released,value\n2024-03-10,1.0\n2024-03-10 00:00:00,1.0\n", encoding="utf-8"
    )
    fresh = pd.DataFrame({"released": pd.to_datetime(["2024-03-10"]), "value": 1.0})
    options: dict[str, Any] = {"number_cols": ["value"], "date_cols": ()}
    before = path.read_bytes()
    assert not incremental.update_frame(path, fresh, ["released"], **options).written
    assert path.read_bytes() == before
    fresh["value"] = 2.0
    result = incremental.update_frame(path, fresh, ["released"], **options)
    assert (result.new, result.revised, result.rows) == (0, 1, 1)


def test_update_frame_guards_the_columns(tmp_path: Path) -> None:
    """This function checks the schema guard and its override."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]))
    with pytest.raises(incremental.SchemaChangeError, match=r"add \['flag'\]"):
        _update(path, _gdp([1.0, 2.0]).assign(flag="p"))
    with pytest.raises(incremental.SchemaChangeError, match=r"lack \['value'\]"):
        _update(path, _gdp([1.0, 2.0]).drop(columns="value"))
    merged = _update(path, _gdp([1.0, 2.0]).assign(flag="p"), allow_schema_change=True)
    assert merged.revised == 2


@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_update_frame_accepts_a_new_or_a_lost_key_column(
    tmp_path: Path, revisions: Any
) -> None:
    """This test checks ``allow_schema_change`` when the source adds or drops a dimension."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]), revisions=revisions, vintage="2024-04-30")
    by_sex = _gdp([1.5, 2.0]).assign(sex="F")
    options: dict[str, Any] = {
        "number_cols": ["value"], "allow_schema_change": True, "revisions": revisions
    }  # fmt: skip
    keys = [*KEYS, "sex"]
    for dry_run in (True, False):
        result = incremental.update_frame(
            path, by_sex, keys, vintage="2024-05-31", dry_run=dry_run, **options
        )
        assert (result.new, result.revised, result.rows) == (2, 0, 4)
    stored = pd.read_csv(path)
    assert stored["sex"].isna().sum() == 2
    # Without the dimension again: the rows without a sex are the ones meant.
    result = incremental.update_frame(
        path, _gdp([1.0, 2.5]), keys, vintage="2024-06-30", **options
    )
    assert (result.new, result.revised) == (0, 1)
    with pytest.raises(KeyError, match="gender"):
        incremental.update_frame(path, by_sex, [*KEYS, "gender"], **options)


def test_update_frame_matches_column_names_that_are_numbers(tmp_path: Path) -> None:
    """This test updates a wide table whose columns are the years, as numbers."""
    path = tmp_path / "wide.csv"
    wide = pd.DataFrame({"code": ["a", "b"], 2023: [1.0, 2.0], 2024: [3.0, 4.0]})
    options: dict[str, Any] = {
        "value_cols": [2023, 2024], "number_cols": [2023, 2024], "date_cols": ()
    }  # fmt: skip
    incremental.update_frame(path, wide, ["code"], **options)
    before = path.read_bytes()
    assert not incremental.update_frame(path, wide, ["code"], **options).written
    assert path.read_bytes() == before
    with pytest.raises(incremental.SchemaChangeError, match=r"add \[2025\]"):
        incremental.update_frame(
            path,
            wide.assign(x=1).rename(columns={"x": 2025}),
            ["code"],
            **options,
        )
    wide.loc[0, 2024] = 3.5
    for allow in (True, False):
        incremental.update_frame(
            path, wide.iloc[[0]], ["code"], allow_schema_change=allow, **options
        )
        assert path.read_text("utf-8") == "code,2023,2024\na,1.0,3.5\nb,2.0,4.0\n"


def test_update_frame_guards_the_columns_of_a_header_only_file(tmp_path: Path) -> None:
    """This function checks a file with a header and no rows, in other columns than fresh."""
    path = tmp_path / "gdp.csv"
    path.write_text("period,country,obs\n", encoding="utf-8")
    with pytest.raises(incremental.SchemaChangeError, match=r"lack \['period'"):
        _update(path, _gdp([1.0, 2.0]))
    assert path.read_text(encoding="utf-8") == "period,country,obs\n"
    result = _update(path, _gdp([1.0, 2.0]), allow_schema_change=True)
    assert (result.created, result.new, result.rows) == (True, 2, 2)
    stored = pd.read_csv(path)
    assert set(stored.columns) == {"date", "code", "value", "period", "country", "obs"}
    assert sorted(stored["value"].tolist()) == [1.0, 2.0]


def test_update_frame_options(tmp_path: Path) -> None:
    """This function checks a log in replace mode, a provenance record and the CSV-only rule."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]), log=True, record=[])
    log = incremental.read_update_log(path)
    assert log.columns.tolist() == [
        "time", "file", "revisions", "vintage", "created", "written", "new",
        "revised", "rows", "sha256",
    ]  # fmt: skip
    assert log["revisions"].tolist() == ["replace"]
    assert log["vintage"].isna().all()
    assert path.with_name("gdp.csv.provenance.json").exists()
    with pytest.raises(ValueError, match="updates CSV files"):
        _update(tmp_path / "gdp.parquet", _gdp([1.0, 2.0]))


def _request(name: str) -> Retrieval:
    """
    This function describes a request made for a test.

    Args:
        name (str): The last part of its address.

    Returns:
        Retrieval: The request.
    """
    return retrieval(
        "GET", f"https://api.test/{name}", None, status=200, headers={},
        content=name.encode(), retrieved_at="2026-12-01T00:00:00Z",
    )  # fmt: skip


def _requests_of(path: Path) -> list[str]:
    """
    This function lists the requests in the record of a file, after checking that it describes the file.

    Args:
        path (Path): The CSV.

    Returns:
        list[str]: The last part of each address.
    """
    record = read_record(path)
    assert record.file_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record.rows == len(pd.read_csv(path))
    return [request.url.rsplit("/", 1)[1] for request in record.retrievals]


@pytest.mark.parametrize("attached", [True, False])
def test_update_frame_adds_its_requests_to_the_record(
    tmp_path: Path, attached: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """This test checks that the record lists the requests behind every row, however they are given."""
    path = tmp_path / "gdp.csv"
    for name, fresh in (
        ("history", _gdp([1.0, 2.0])),
        ("january", _gdp([3.0], ("FR",))),
        ("again", _gdp([3.0], ("FR",))),
        ("february", _gdp([3.5], ("FR",))),
    ):
        requests = [_request(name)]
        if attached:
            _update(path, attach(fresh, requests), record=True)
        else:
            _update(path, fresh, record=iter(requests))
    # "again" brought no row, so none of the stored ones comes from it.
    assert _requests_of(path) == ["history", "january", "february"]
    assert not caplog.records


def test_update_frame_repairs_a_record_that_does_not_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This test checks the run after one that stored the rows but not the record."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0], ("PT",)), record=[_request("history")])

    def fail(*_: object, **__: object) -> None:
        """
        This function stands for a full disk.

        Args:
            *_ (object): Ignored.
            **__ (object): Ignored.

        Raises:
            OSError: Always.
        """
        msg = "disk full"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(io, "write_record", fail)
        with pytest.raises(OSError, match="disk full"):
            _update(path, _gdp([1.0, 2.0]), record=[_request("january")])
    before = path.read_bytes()
    assert not caplog.records
    plan = _update(path, _gdp([1.0, 2.0]), record=[_request("again")], dry_run=True)
    assert (plan.written, read_record(path).rows) == (False, 1)
    result = _update(path, _gdp([1.0, 2.0]), record=[_request("again")])
    assert not result.written
    assert path.read_bytes() == before
    assert _requests_of(path) == ["history", "again"]
    assert "did not match the file" in caplog.text
    # The record matches now: nothing is written, nothing is said.
    caplog.clear()
    record = record_path(path)
    settled = record.read_bytes()
    _update(path, _gdp([1.0, 2.0]), record=[_request("later")])
    assert record.read_bytes() == settled
    assert not caplog.records


def test_the_record_of_a_file_with_early_dates(tmp_path: Path) -> None:
    """This test checks a year before 1000, which pandas 2 writes with three digits."""
    path = tmp_path / "rainfall.csv"
    days = pd.Series(np.array(["0900-01-01", "1950-01-01"], "datetime64[us]"))
    fresh = pd.DataFrame({"date": days, "value": [1.0, 2.0]})

    def update() -> tuple[str | None, dict[str, str]]:
        """This function updates the file and returns what its record says."""
        incremental.update_frame(
            path, fresh, ["date"], number_cols=["value"], record=[]
        )
        record = read_record(path)
        return record.data_sha256, dict(record.columns or {})

    written = update()
    assert path.read_text(encoding="utf-8").split()[1] == "0900-01-01,1.0"
    record_path(path).unlink()
    assert update() == written


def test_a_record_written_later_describes_the_same_data(tmp_path: Path) -> None:
    """This test checks the hash of the data in a record that an unchanged run writes."""
    path = tmp_path / "gdp.csv"
    # Columns that number_cols does not name are read back as text.
    fresh = _gdp([1.0, 2.0]).assign(
        final=[True, False], weight=[0.5, 2.0], rank=[1, 2], note=["1", "x"]
    )
    _update(path, fresh, record=[])
    first = read_record(path)
    record_path(path).unlink()
    _update(path, fresh, record=[])
    again = read_record(path)
    assert (again.data_sha256, again.rows) == (first.data_sha256, first.rows)
    assert again.columns == first.columns


@pytest.mark.parametrize("damaged", [None, "{", "[]"])
def test_update_frame_says_when_earlier_rows_have_no_record(
    tmp_path: Path, damaged: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    """This test checks a file that was updated without a record, or whose record cannot be read."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0], ("PT",)))
    if damaged is not None:
        record_path(path).write_text(damaged, encoding="utf-8")
    _update(path, _gdp([1.0, 2.0]), record=[_request("january")])
    assert _requests_of(path) == ["january"]
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "had no provenance record that can be read" in caplog.text


def test_update_frame_says_when_it_leaves_an_old_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This test checks an update without ``record`` of a file that has one."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]), record=[_request("history")])
    _update(path, _gdp([1.0, 2.0]))
    assert not caplog.records  # The file was not written: the record holds.
    _update(path, _gdp([1.0, 3.0]))
    warned = [entry.getMessage() for entry in caplog.records]
    assert len(warned) == 1
    assert "does not describe gdp.csv as it is now" in warned[0]
    # A later update with a record takes up the earlier requests, and says so.
    caplog.clear()
    _update(path, _gdp([1.0, 4.0]), record=[_request("march")])
    assert _requests_of(path) == ["history", "march"]
    assert "did not match the file" in caplog.text


def test_a_file_created_again_starts_a_new_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This test checks a CSV that was deleted while its record stayed."""
    path = tmp_path / "gdp.csv"
    _update(path, _gdp([1.0, 2.0]), record=[_request("old")])
    path.unlink()
    _update(path, _gdp([1.0, 2.0]), record=[_request("new")])
    assert _requests_of(path) == ["new"]
    assert not caplog.records


@pytest.mark.parametrize("cut", [1, 30, 10_000])
def test_a_cut_line_does_not_damage_the_run_log(
    tmp_path: Path, cut: int, caplog: pytest.LogCaptureFixture
) -> None:
    """This test cuts the log's last line, as a full disk does, before and after another run."""
    path = tmp_path / "gdp.csv"
    for value in (1.0, 2.0):
        _update(path, _gdp([value, 9.0]), log=True)
    log = path.with_name("gdp.csv.updates.jsonl")
    whole = log.read_bytes()
    first = whole.index(b"\n") + 1
    log.write_bytes(whole[: max(len(whole) - cut, first)])
    # Without its line end alone the entry is still whole.
    lost = cut == 30
    kept = 2 if cut == 1 else 1
    assert len(incremental.read_update_log(path)) == kept
    assert ("has damaged lines (2);" in caplog.text) == lost
    _update(path, _gdp([3.0, 9.0]), log=True)
    assert log.read_bytes().count(b"\n") == (3 if cut < 10_000 else 2)
    assert len(incremental.read_update_log(path)) == kept + 1


def test_the_run_log_reads_an_entry_written_behind_a_cut_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This test checks a log that wrapkit 0.11.9 and earlier continued on a cut line."""
    path = tmp_path / "gdp.csv"
    for value in (1.0, 2.0, 3.0):
        _update(path, _gdp([value, 9.0]), log=True)
    log = path.with_name("gdp.csv.updates.jsonl")
    lines = log.read_bytes().splitlines(keepends=True)
    # The cut falls inside a character of two bytes.
    log.write_bytes(lines[0] + lines[1][:-30] + b"\xc3" + lines[2] + b"\n7\n")
    entries = incremental.read_update_log(path)
    assert entries["sha256"].iloc[-1] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(entries) == 2
    assert "has damaged lines (2, 4);" in caplog.text


@pytest.mark.parametrize(
    ("spec", "start"),
    [
        (730, "2022-07-01"),
        ("730", "2022-07-01"),
        ("730d", "2022-07-01"),
        ("8w", "2024-05-05"),
        ("18m", "2022-12-30"),
        ("8Q", "2022-06-30"),
        ("2y", "2022-06-30"),
    ],
)
def test_lookback_start_reads_the_window(spec: int | str, start: str) -> None:
    """This function checks the look-back units."""
    assert incremental.lookback_start("2024-06-30", spec) == pd.Timestamp(start)


@pytest.mark.parametrize("spec", ["two years", "-5d", "8x", True])
def test_lookback_start_refuses_other_windows(spec: object) -> None:
    """This function checks the look-back error."""
    with pytest.raises(ValueError, match="lookback must be"):
        incremental.lookback_start("2024-06-30", cast("Any", spec))


def test_last_date_takes_the_series_that_lags_most(tmp_path: Path) -> None:
    """This function checks last_date on missing, empty and filled files."""
    path = tmp_path / "rates.csv"
    assert incremental.last_date(path) is None
    path.write_text("", encoding="utf-8")
    assert incremental.last_date(path) is None
    path.write_text("series_id,date,value\n", encoding="utf-8")
    assert incremental.last_date(path, by=["series_id"]) is None
    path.write_text(
        "series_id,date,value\nA,2024-03-01,1\nA,2024-06-01,2\nB,2024-04-01,3\n",
        encoding="utf-8",
    )
    assert incremental.last_date(path) == pd.Timestamp("2024-06-01")
    assert incremental.last_date(path, by=["series_id"]) == pd.Timestamp("2024-04-01")


def test_last_date_counts_series_with_a_blank_key(tmp_path: Path) -> None:
    """This test checks a total, whose sector is blank, that lags behind its parts."""
    path = tmp_path / "x.csv"
    path.write_text(
        "date,area,sector\n2024-01-01,PT,\n2024-06-01,PT,A\n,ES,A\n",
        encoding="utf-8",
    )
    for by in (["area", "sector"], ["sector"]):
        assert incremental.last_date(path, by=by) == pd.Timestamp("2024-01-01")
    # A series without any date does not count.
    assert incremental.last_date(path, by=["area"]) == pd.Timestamp("2024-06-01")


@pytest.mark.parametrize(
    ("times", "last"),
    [
        (["2024-06-14 23:00:00-02:00"], "2024-06-15T01:00:00Z"),
        (_LOCAL_TIMES, "2024-10-27T02:30:00Z"),
        (["2024-06-14 23:00:00"], "2024-06-14T23:00:00"),
        (["2024-06-14", "1600-01-01"], "2024-06-14"),
    ],
)
def test_last_date_marks_times_with_an_offset_as_utc(
    tmp_path: Path, times: list[str], last: str
) -> None:
    """This test checks that a time in UTC is not taken for a local one, here of another day."""
    path = tmp_path / "x.csv"
    pd.DataFrame({"date": times, "code": "PT"}).to_csv(path, index=False)
    for by in ([], ["code"]):
        found = incremental.last_date(path, by=by)
        assert found is not None
        assert found.isoformat() == pd.Timestamp(last).isoformat()


@pytest.mark.parametrize("unit", ["ns", "us"])
@pytest.mark.parametrize("zone", [None, "UTC"])
def test_update_frame_reads_dates_nanoseconds_cannot_hold(
    tmp_path: Path, unit: Literal["ns", "us"], zone: str | None
) -> None:
    """This test updates a CSV whose first date is before 1677 with recent rows."""
    path = tmp_path / "old.csv"
    old = pd.DataFrame(
        {
            "code": "A",
            "date": pd.Series(
                [dt.datetime(1209, 1, 1), dt.datetime(2015, 1, 1), None],  # ruff: ignore[call-datetime-without-tzinfo] - naive on purpose
                dtype="datetime64[us]",
            ),
            "v": [1.0, 2.0, 0.0],
        }
    )
    recent = pd.DataFrame(
        {
            "code": "A",
            "date": pd.to_datetime(["2015-01-01", "2016-01-01"]).as_unit(unit),
            "v": [2.5, 3.0],
        }
    )
    if zone:
        old["date"] = old["date"].dt.tz_localize(zone)
        recent["date"] = recent["date"].dt.tz_localize(zone)
    keys = ["code", "date"]
    incremental.update_frame(path, old, keys, number_cols=["v"])
    result = incremental.update_frame(path, recent, keys, number_cols=["v"])
    assert (result.new, result.revised, result.rows) == (1, 1, 4)
    stored = pd.read_csv(path)
    assert sorted(stored["v"]) == [0.0, 1.0, 2.5, 3.0]
    dated = stored.dropna(subset=["date"])
    assert [text[:4] for text in dated["date"]] == ["1209", "2015", "2016"]
    # A second run finds nothing new, and the last date can be read.
    again = incremental.update_frame(path, recent, keys, number_cols=["v"])
    assert not again.written
    last = incremental.last_date(path)
    assert last is not None
    assert last.year == 2016


def test_a_last_day_in_a_zone_keeps_the_zone() -> None:
    """This test checks ``9999-12-31`` held as a timestamp beside times of summer and winter."""
    days = ["2024-01-01", "2024-07-01", "9999-12-31"]
    stamps = [pd.Timestamp(day, tz="Europe/Lisbon") for day in days]
    frame = pd.DataFrame({"date": pd.Series(stamps, dtype=object), "v": 1.0})
    merged = incremental.upsert(frame, frame, ["date"])
    assert str(merged["date"].dt.tz) == "Europe/Lisbon"
    assert merged["date"].tolist() == stamps
    assert incremental.key_strings(frame, ["date"])["date"].tolist() == [
        "2024-01-01T00:00:00",
        "2024-06-30T23:00:00",
        "9999-12-31T00:00:00",
    ]


@pytest.mark.parametrize("day", ["1600-01-01", "9999-12-31", "0900-01-01"])
@pytest.mark.parametrize("zone", [None, "Europe/Lisbon"])
def test_far_dates_join_a_table_in_nanoseconds(day: str, zone: str | None) -> None:
    """This test checks date columns of another unit, one of them no key, with a day nanoseconds cannot hold."""
    tables = []
    for first, unit in (("2024-01-01", "ns"), (day, "us")):
        stamps: pd.Series = pd.Series(np.array([first], dtype="datetime64[us]"))
        stamps = stamps.dt.tz_localize("UTC").dt.tz_convert(zone)
        stamps = stamps.dt.as_unit(cast("Any", unit))
        tables.append(pd.DataFrame({"date": stamps, "ends": stamps, "code": "PT"}))
    near, far = tables
    published = far.assign(vintage="2024-05-31")
    for merged in (
        incremental.upsert(near, far, KEYS),
        incremental.upsert(near, far, KEYS, revisions="keep"),
        incremental.import_vintages(near, published, KEYS),
    ):
        found = incremental.key_strings(merged, KEYS[:1])["date"].tolist()
        assert sorted(found) == sorted(["2024-01-01T00:00:00", f"{day}T00:00:00"])
        ends = merged[["ends"]].rename(columns={"ends": "date"})
        assert incremental.key_strings(ends, ["date"])["date"].tolist() == found


def test_years_before_1000_are_written_with_four_digits(tmp_path: Path) -> None:
    """This test checks a file that pandas 2 wrote with ``900-01-01``, which is no ISO 8601 date."""
    path = tmp_path / "gdp.csv"
    path.write_text("date,code,value\n900-01-01,PT,1.0\n", encoding="utf-8")
    dates = np.array(["0900-01-01", "0014-08-19"], dtype="datetime64[us]")
    fresh = pd.DataFrame({"date": dates, "code": "PT", "value": [1.0, 2.0]})
    assert _update(path, fresh).new == 1
    assert pd.read_csv(path)["date"].tolist() == ["0014-08-19", "0900-01-01"]
    assert not _update(path, fresh).written


def test_dates_nanoseconds_cannot_hold_must_be_valid() -> None:
    """This test checks that an invalid date still raises next to an early one."""
    frame = pd.DataFrame({"date": ["1209-01-01", "not a date"]})
    with pytest.raises(ValueError, match="not a date"):
        incremental.key_strings(frame, ["date"])


# --------------------------------------------------------------------------- #
# A file of kept vintages updated without revisions="keep"
# --------------------------------------------------------------------------- #


def _kept_file(path: Path, **options: Any) -> None:
    """
    This function writes a CSV that holds two vintages of Portugal and one of Spain.

    Args:
        path (Path): The CSV.
        **options (Any): Further :func:`incremental.update_frame` options.
    """
    for values, vintage in (([1.0, 2.0], "2024-04-30"), ([1.5, 2.0], "2024-05-31")):
        _update(path, _gdp(values), revisions="keep", vintage=vintage, **options)


@pytest.mark.parametrize("values", [[1.5, 2.0], [1.7, 2.0]])
@pytest.mark.parametrize("dry_run", [True, False])
def test_update_frame_refuses_to_replace_kept_vintages(
    tmp_path: Path, values: list[float], dry_run: bool
) -> None:
    """This test checks that an update without ``revisions="keep"`` raises and leaves the file and its log alone."""
    path = tmp_path / "gdp.csv"
    _kept_file(path)
    log = path.with_name("gdp.csv.updates.jsonl")
    before = path.read_bytes(), log.read_bytes()
    with pytest.raises(ValueError, match=r"'vintage'.*would delete.*revisions='keep'"):
        _update(path, _gdp(values), dry_run=dry_run, log=True, record=True)
    assert (path.read_bytes(), log.read_bytes()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name, log.name]


def test_update_frame_names_kept_vintages_before_other_columns(tmp_path: Path) -> None:
    """This test checks that kept vintages are reported even when the columns differ too."""
    path = tmp_path / "gdp.csv"
    _kept_file(path, vintage_col="fetched_on")
    fresh = _gdp([1.5, 2.0]).assign(flag="p")
    for allow in (True, False):
        with pytest.raises(ValueError, match="'fetched_on'") as caught:
            _update(path, fresh, vintage_col="fetched_on", allow_schema_change=allow)
        assert not isinstance(caught.value, incremental.SchemaChangeError)


@pytest.mark.parametrize("allow", [True, False])
def test_kept_vintages_under_a_forgotten_name_are_refused(
    tmp_path: Path, allow: bool
) -> None:
    """This test checks an update that names neither ``revisions="keep"`` nor the file's own vintage column."""
    path = tmp_path / "gdp.csv"
    _kept_file(path, vintage_col="known_at")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="vintage_col='known_at'") as caught:
        _update(path, _gdp([1.7, 2.0]), allow_schema_change=allow)
    assert not isinstance(caught.value, incremental.SchemaChangeError)
    assert path.read_bytes() == before
    stored = pd.read_csv(path)
    with pytest.raises(ValueError, match="vintage_col='known_at'"):
        incremental.upsert(stored, _gdp([1.7, 2.0]), KEYS)
    # The source may have started to send a column of that name.
    named = _gdp([1.7, 2.0]).assign(known_at="2024-06-30")
    with pytest.raises(ValueError, match="vintage_col='known_at'"):
        incremental.upsert(stored, named, KEYS)
    # With the kind column among them they are the source's own.
    own = named.assign(known_at_kind="published")
    assert len(incremental.upsert(stored, own, KEYS)) == 2


def test_a_kind_column_with_other_words_is_the_source_s_own() -> None:
    """This test checks a source that stops sending its ``status`` and ``status_kind`` columns."""
    stored = _gdp([1.0, 2.0]).assign(status="x", status_kind=["published", "draft"])
    assert len(incremental.upsert(stored, _gdp([1.5, 2.0]), KEYS)) == 2


def test_kept_vintages_without_a_kind_column_are_refused(tmp_path: Path) -> None:
    """This test checks a file of wrapkit 0.10.1, which marked vintages by the ``vintage`` column alone."""
    path = tmp_path / "gdp.csv"
    _kept_file(path)
    old = pd.read_csv(path).drop(columns="vintage_kind")
    old.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"drop\(columns=\['vintage'\]\)"):
        _update(path, _gdp([1.7, 2.0]))
    # One row for each key has no older vintage to lose.
    single = old.drop_duplicates(KEYS, keep="last")
    assert len(incremental.upsert(single, _gdp([1.7, 2.0]), KEYS)) == 2
    # A key column the stored rows lack does not tell their vintages apart.
    fresh = _gdp([1.7, 2.0]).assign(unit="EUR")
    with pytest.raises(ValueError, match="would delete"):
        incremental.upsert(old, fresh, [*KEYS, "unit"])
    assert len(incremental.upsert(single, fresh, [*KEYS, "unit"])) == 4
    assert len(incremental.upsert(old[["value", "vintage"]], fresh, KEYS)) == 3


def test_the_advice_names_the_date_columns_of_the_update() -> None:
    """This test checks the advice for periods stored as text, which ``as_of`` would refuse as dates."""
    first = _gdp([1.0, 2.0]).assign(date="2024Q1")
    stored = incremental.upsert(
        first.iloc[0:0], first, KEYS, date_cols=(), revisions="keep"
    )
    with pytest.raises(ValueError, match=r"vintage_col='vintage', date_cols=\(\)\)"):
        incremental.upsert(stored, first, KEYS, date_cols=())
    assert (
        len(incremental.as_of(stored, KEYS, vintage_col="vintage", date_cols=())) == 2
    )


def test_import_vintages_keeps_two_updates_of_one_day(tmp_path: Path) -> None:
    """This test checks that only an imported row replaces stored rows of its key and vintage."""
    path = tmp_path / "gdp.csv"
    for value in (1.0, 1.5, 1.7):
        _update(path, _gdp([value, 2.0]), revisions="keep", vintage="2024-05-31")
    stored = incremental.read_existing(path, _gdp([1.0, 2.0]), ["value"])
    repaired = incremental.import_vintages(stored, stored.iloc[:0], KEYS)
    assert repaired["value"].tolist() == [2.0, 1.0, 1.5, 1.7]
    # Of imported rows with one key and vintage the last counts.
    published = _gdp([1.9, 1.8], ("PT", "PT")).assign(vintage="2024-05-31")
    merged = incremental.import_vintages(stored, published, KEYS)
    assert merged["value"].tolist() == [2.0, 1.8]


def test_kept_vintages_can_be_reduced_to_the_latest_values(tmp_path: Path) -> None:
    """This test follows the error's advice: another file from ``as_of``, without the vintage columns."""
    path = tmp_path / "gdp.csv"
    _kept_file(path)
    stored = incremental.read_existing(path, _gdp([1.0, 2.0]), ["value"])
    latest = incremental.as_of(stored, KEYS, vintage_col="vintage")
    with pytest.raises(ValueError, match="would delete"):
        incremental.upsert(latest, _gdp([1.5, 3.0]), KEYS)
    other = tmp_path / "latest.csv"
    latest.drop(columns=["vintage", "vintage_kind"]).to_csv(other, index=False)
    assert not _update(other, _gdp([1.5, 2.0])).written
    result = _update(other, _gdp([1.5, 3.0]))
    assert (result.new, result.revised, result.rows) == (0, 1, 2)


def test_upsert_refuses_to_replace_kept_vintages() -> None:
    """This test checks ``upsert``, and that vintages used as a key are merged."""
    stored = _keep(_gdp([1.0, 2.0]).iloc[0:0], _gdp([1.0, 2.0]), "2024-04-30")
    stored = _keep(stored, _gdp([1.5, 2.0]), "2024-05-31")
    with pytest.raises(ValueError, match=r"'vintage'.*would delete.*revisions='keep'"):
        incremental.upsert(stored, _gdp([1.5, 2.0]), KEYS)
    # With the vintage among the keys every vintage is a row of its own.
    later = _gdp([1.6], ("PT",)).assign(vintage="2024-06-30", vintage_kind="fetched")
    merged = incremental.upsert(stored, later, [*KEYS, "vintage"])
    assert merged["value"].tolist() == [2.0, 1.0, 1.5, 1.6]


@pytest.mark.parametrize("kind", [None, "", pd.NA, np.nan])
def test_replace_accepts_a_data_column_called_vintage(kind: Any) -> None:
    """This test checks that a source's own ``vintage`` column is no kept history."""
    stored = _gdp([1.0, 2.0]).assign(vintage="2023")
    fresh = _gdp([1.5, 2.0]).assign(vintage="2024")
    merged = incremental.upsert(stored, fresh, KEYS)
    assert merged["vintage"].tolist() == ["2024", "2024"]
    # An empty kind column marks no vintage either.
    blank = stored.assign(vintage_kind=kind)
    assert incremental.upsert(blank, fresh, KEYS)["value"].tolist() == [2.0, 1.5]


# --------------------------------------------------------------------------- #
# Row labels and column names of the frames passed in
# --------------------------------------------------------------------------- #

# Row labels for the four rows of ``_panel``. Only the values of the columns
# count, so each must give what the labels 0, 1, 2, 3 give.
_ROW_LABELS = {
    "repeated": pd.Index([0, 1, 0, 1]),
    "shuffled": pd.Index([2, 0, 3, 1]),
    "named": pd.RangeIndex(4, name="row"),
    "named as a column": pd.RangeIndex(4, name="date"),
    "named with a number": pd.RangeIndex(4, name=0),
    "repeated dates": pd.DatetimeIndex(["2024-01-01", "2024-02-01"] * 2, name="date"),
    "two levels": pd.MultiIndex.from_tuples(
        [("PT", 1), ("PT", 1), ("ES", 1), ("ES", 2)], names=["code", "value"]
    ),
}
_row_labels = pytest.mark.parametrize(
    "labels", _ROW_LABELS.values(), ids=list(_ROW_LABELS)
)


@pytest.mark.parametrize("name", ["vintage", "vintage_kind"])
def test_replace_compares_a_data_column_called_vintage(
    tmp_path: Path, name: str
) -> None:
    """This test checks wine of another year, sold at the same price."""
    path = tmp_path / "wine.csv"
    wine = _gdp([9.5, 8.0]).assign(**{name: ["2019", "2020"]})
    _update(path, wine, text_cols=[name])
    assert not _update(path, wine, text_cols=[name]).written
    other = wine.assign(**{name: ["2019", "2021"]})
    result = _update(path, other, text_cols=[name])
    assert (result.new, result.revised, result.written) == (0, 1, True)
    assert result.changes[name].tolist() == ["2021"]
    assert sorted(pd.read_csv(path)[name]) == [2019, 2021]
    with pytest.raises(incremental.SchemaChangeError, match=name):
        _update(path, _gdp([9.5, 8.0]), allow_schema_change=False)


def _panel(values: list[float], labels: pd.Index | None = None) -> pd.DataFrame:
    """
    This function returns two dates of two countries.

    Args:
        values (list[float]): Four values: Portugal's two, then Spain's two.
        labels (pd.Index | None): The row labels; 0 to 3 when ``None``.

    Returns:
        pd.DataFrame: Columns ``date``, ``code``, ``value``.
    """
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-02-01"] * 2),
            "code": ["PT", "PT", "ES", "ES"],
            "value": values,
        },
        index=labels,
    )


@_row_labels
@pytest.mark.parametrize("revisions", ["replace", "keep"])
def test_update_frame_ignores_row_labels(
    tmp_path: Path, labels: pd.Index, revisions: Literal["replace", "keep"]
) -> None:
    """This test updates two files with the same rows, labelled 0 to 3 and otherwise."""
    results = []
    for name, index in (("plain.csv", None), ("labelled.csv", labels)):
        path = tmp_path / name
        for values, vintage in (
            ([1.0, 2.0, 10.0, 20.0], "2024-03-01"),
            ([1.0, 2.5, 10.0, 20.0], "2024-04-01"),
            ([1.0, 2.5, 10.0, 20.0], "2024-05-01"),
        ):
            fresh = _panel(values, index)
            passed = fresh.copy()
            result = _update(path, fresh, revisions=revisions, vintage=vintage)
            pd.testing.assert_frame_equal(fresh, passed)
            results.append(result)
    counts = [(r.new, r.revised, r.rows, r.written) for r in results]
    rows = 5 if revisions == "keep" else 4
    assert counts[:3] == [(4, 0, 4, True), (0, 1, rows, True), (0, 0, rows, False)]
    assert counts[3:] == counts[:3]
    for plain, labelled in zip(results[:3], results[3:], strict=True):
        pd.testing.assert_frame_equal(plain.changes, labelled.changes)
    assert results[0].path.read_bytes() == results[-1].path.read_bytes()


@_row_labels
def test_other_functions_ignore_row_labels(labels: pd.Index) -> None:
    """This test checks every function that takes a frame against the same rows labelled 0 to 3."""
    keys = ["code", "date"]
    first: Any = ["2024-03-01", None, "2024-03-01", "2024-03-01T12:00:00Z"]

    def outcome(index: pd.Index | None) -> list[pd.DataFrame]:
        stored = _panel([1.0, 2.0, 10.0, 20.0], index).assign(vintage=first)
        revised = _panel([1.0, 2.5, 10.0, 21.0], index).assign(vintage="2024-04-01")
        two = pd.concat([stored, revised])
        passed = [stored.copy(), revised.copy(), two.copy()]
        results = [
            incremental.as_of(two, keys),
            incremental.as_of(two, keys, "2024-03-15"),
            incremental.revision_report(two, keys),
            incremental.import_vintages(stored, revised, keys),
            incremental.upsert(stored, revised, keys, revisions="keep"),
            incremental.upsert(stored, revised, keys),
            incremental.select_new(revised, stored, keys, ["value"]),
            incremental.read_existing(two, two, text_cols=["vintage"]),
        ]
        for frame, copy in zip([stored, revised, two], passed, strict=True):
            pd.testing.assert_frame_equal(frame, copy)
        return results

    plain, labelled = outcome(None), outcome(labels)
    assert plain[0]["value"].tolist() == [1.0, 2.5, 10.0, 21.0]
    assert plain[1]["value"].tolist() == [1.0, 2.0, 10.0, 20.0]
    assert plain[2]["change"].tolist() == [1.0, 0.5]
    assert plain[6]["value"].tolist() == [2.5, 21.0]
    for expected, got in zip(plain[:-1], labelled[:-1], strict=True):
        columns = [c for c in expected if c != "vintage"]  # the time of the test
        pd.testing.assert_frame_equal(expected[columns], got[columns])
    # A stored frame comes back with the labels it had.
    pd.testing.assert_index_equal(labelled[-1].index, labels.append(labels))


@_row_labels
def test_functions_accept_labelled_frames_without_rows(labels: pd.Index) -> None:
    """This test checks frames of zero rows, stored or fresh, that keep their kind of labels."""
    rows = _panel([1.0, 2.0, 10.0, 20.0], labels).assign(vintage="2024-04-01")
    none = rows.iloc[0:0]
    for revisions in ("replace", "keep"):
        for stored, fresh, count in ((none, rows, 4), (rows, none, 4), (none, none, 0)):
            merged = incremental.upsert(stored, fresh, KEYS, revisions=revisions)
            assert len(merged) == count
    assert incremental.as_of(none, KEYS).empty
    assert incremental.as_of(rows, KEYS, "2024-03-01").empty
    assert incremental.revision_report(none, KEYS).empty
    assert incremental.select_new(none, rows, KEYS, ["value"]).empty
    assert len(incremental.import_vintages(rows, none, KEYS)) == 4


def test_key_strings_reads_fractions_and_early_dates_under_repeated_labels() -> None:
    """This test checks that each date keeps its own fraction when labels repeat."""
    dates = ["2024-01-01T00:00:00.5", "2024-01-01T00:00:00.25", "1209-01-01", None]
    frame = pd.DataFrame({"date": dates}, index=[0, 0, 1, 1])
    out = incremental.key_strings(frame, ["date"])
    assert out["date"].tolist() == [
        "2024-01-01T00:00:00.5",
        "2024-01-01T00:00:00.25",
        "1209-01-01T00:00:00",
        "",
    ]
    assert out.index.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("is_key", [True, False])
@pytest.mark.parametrize(
    "name", ["index", "level_0", "_merge", "_then_value", "_prev_value", "_v", "key0"]
)
def test_columns_may_have_any_name(tmp_path: Path, name: str, is_key: bool) -> None:
    """This test checks that no column name clashes with one used inside the module."""
    keys = ["date", name] if is_key else ["date"]
    first = pd.DataFrame(
        {"date": ["2024-01-01", "2024-02-01"], name: ["a", "b"], "value": [1.0, 2.0]}
    )
    if is_key:  # one date, so that only this column tells the rows apart
        first["date"] = "2024-01-01"
    revised = first.assign(value=[1.0, 2.5])
    if not is_key:
        revised[name] = ["c", "b"]
    changed = [2.5] if is_key else [1.0, 2.5]
    values = ["value"] if is_key else ["value", name]
    new = incremental.select_new(revised, first, keys, values)
    assert new["value"].tolist() == changed
    for revisions in ("replace", "keep"):
        path = tmp_path / f"{revisions}.csv"
        for fresh in (first, revised):
            result = incremental.update_frame(
                path, fresh, keys, number_cols=["value"], revisions=revisions
            )
        assert result.changes["value"].tolist() == changed
        assert result.rows == 2 + (len(changed) if revisions == "keep" else 0)
    published = incremental.import_vintages(
        first.iloc[0:0], first.assign(vintage="2024-03-01"), keys
    )
    assert published["value"].tolist() == [1.0, 2.0]


def test_a_new_key_with_the_values_of_the_last_stored_row_is_new(
    tmp_path: Path,
) -> None:
    """This test checks that a row is new by its key, whatever its values are."""
    # The stored rows are sorted by code, so the last one is Portugal's.
    stored = _gdp([2.0, 1.0], ("ES", "PT"))
    fresh = _gdp([2.0, 1.0, 1.0], ("ES", "PT", "FR"))
    selected = incremental.select_new(fresh, stored, KEYS, ["value"])
    assert selected["code"].tolist() == ["FR"]
    path = tmp_path / "gdp.csv"
    _update(path, stored)
    assert _update(path, fresh).new == 1


def test_select_new_compares_with_the_last_stored_row_of_a_key() -> None:
    """This test checks stored rows that repeat a key: the last one holds the current value."""
    stored = pd.concat([_gdp([1.0, 2.0]), _gdp([1.5, 2.0])])
    selected = incremental.select_new(_gdp([1.5, 2.0]), stored, KEYS, ["value"])
    assert selected.empty


def test_keys_that_differ_after_a_nul_character() -> None:
    """This test checks codes that a comparison of C strings would take for one."""
    stored = _gdp([1.0], ("a\x00b",))
    fresh = _gdp([1.0, 1.0], ("a\x00b", "a\x00c"))
    selected = incremental.select_new(fresh, stored, KEYS, ["value"])
    assert selected["code"].tolist() == ["a\x00c"]
    merged = _keep(stored, fresh, "2024-05-31")
    assert merged["code"].tolist() == ["a\x00b", "a\x00c"]


def test_fractions_of_a_second_keep_their_leading_zeros() -> None:
    """This test checks that .05 and .5 seconds are different keys."""
    times = ["2024-01-01T00:00:00.05", "2024-01-01T00:00:00.5", "2024-01-01T00:00:00"]
    frame = pd.DataFrame({"date": pd.to_datetime(times, format="ISO8601")})
    assert incremental.key_strings(frame, ["date"])["date"].tolist() == [
        "2024-01-01T00:00:00.05",
        "2024-01-01T00:00:00.5",
        "2024-01-01T00:00:00",
    ]


def test_select_new_accepts_a_key_among_the_value_columns() -> None:
    """This test checks that a key named in ``value_cols`` too is matched as a key."""
    stored = _gdp([1.0, 2.0])
    fresh = _gdp([1.0, 2.5])
    new = incremental.select_new(fresh, stored, KEYS, ["date", "code", "value"])
    assert new["value"].tolist() == [2.5]
