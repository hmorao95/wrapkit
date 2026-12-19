"""This module tests :mod:`wrapkit.incremental`."""

from __future__ import annotations  # For postponed evaluation of annotations

import warnings  # For turning pandas warnings into errors
from typing import TYPE_CHECKING, Any, cast  # For type hints and the invalid-mode cast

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
    assert first["vintage"].tolist() == ["2024-04-30T00:00:00Z"] * 2
    same = _keep(first, _gdp([1.0, 2.0]), "2024-05-31")
    assert len(same) == 2
    revised = _keep(same, _gdp([1.5, 2.0]), "2024-06-30T12:00:00+02:00")
    assert len(revised) == 3
    pt = revised[revised["code"] == "PT"]
    assert pt["value"].tolist() == [1.0, 1.5]
    assert pt["vintage"].tolist() == ["2024-04-30T00:00:00Z", "2024-06-30T10:00:00Z"]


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
    with pytest.raises(ValueError, match="later than 2024-01-01T00:00:00Z"):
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
