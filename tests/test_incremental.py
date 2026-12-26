"""This module tests :mod:`wrapkit.incremental`."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For date vintages
import hashlib  # For checking the run log's file hash
import warnings  # For turning pandas warnings into errors
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
)  # For type hints and the invalid-mode cast

import numpy as np  # For NaN and the random floats
import pandas as pd  # For the fetched and stored frames
import pytest  # For raises

from wrapkit import incremental  # For the module under test

if TYPE_CHECKING:
    from pathlib import Path  # For the tmp_path type hints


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
    assert merged["vintage"].tolist() == ["2024-02-15", "2024-04-15"]
    assert merged["vintage_kind"].tolist() == ["published", "published"]
    report = incremental.revision_report(merged, KEYS)
    assert report["change"].round(6).tolist() == [0.4]
    known = incremental.as_of(merged, KEYS, "2024-03-31")
    assert known["value"].tolist() == [1.0]


def test_import_vintages_replaces_a_stored_vintage() -> None:
    """This function checks that a re-imported vintage replaces the stored row of that vintage."""
    first = incremental.import_vintages(_alfred().iloc[0:0], _alfred(), KEYS)
    fixed = _alfred().iloc[[2]].assign(value=[1.5])
    again = incremental.import_vintages(first, fixed, KEYS, value_cols=["value"])
    assert again["value"].tolist() == [1.0, 1.5]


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
