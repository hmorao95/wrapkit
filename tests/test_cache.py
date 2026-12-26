"""This module tests :mod:`wrapkit.cache`."""

from __future__ import annotations  # For postponed evaluation of annotations

import collections  # For a text whose items are of its own kind
import datetime as dt  # For a date in a list
import enum  # For flags, whose items are of their own kind
import logging  # For the test loggers and caplog levels
import os  # For utime, getpid, mkfifo and the OS name
import shutil  # For deleting a cache folder
import stat  # For checking file modes and regular files
import sys  # For skipping the FIFO test on Windows
import time  # For dating entries in the past and the future
from pathlib import Path  # For the cache paths and the real Path.replace
from typing import TYPE_CHECKING, Any  # For parameter values and type-only imports

import numpy as np  # For arrays as parameter values
import pandas as pd  # For Series and indexes as parameter values
import pytest  # For fixtures, parametrize, skips and raises

from wrapkit import cache  # For the module under test

if TYPE_CHECKING:
    from collections.abc import Iterator  # For the type of a value's items


def _temp_files(directory: Path) -> list[str]:
    """
    This function lists the temp files in a cache directory.

    Args:
        directory (Path): The cache directory.

    Returns:
        list[str]: Sorted names of its ``*.tmp`` files.
    """
    return sorted(p.name for p in directory.iterdir() if p.suffix == ".tmp")


def _link_or_skip(kind: str, link: Path, target: Path) -> None:
    """
    This function creates a hard or symbolic link, or skips the test where the OS refuses.

    Creating a symlink on Windows needs a privilege (or Developer Mode).

    Args:
        kind (str): ``"hard"`` or ``"symbolic"``.
        link (Path): Where the link goes.
        target (Path): The file it points to.
    """
    try:
        if kind == "hard":
            link.hardlink_to(target)
        else:
            link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a {kind} link here: {exc}")


def test_default_sentinel_repr() -> None:
    """This function checks that the sentinel reads as its public name."""
    assert repr(cache.DEFAULT_CACHE_DIR) == "DEFAULT_CACHE_DIR"


def test_resolve_default_uses_current_home(home: Path) -> None:
    """This function checks that the default resolves under the home directory at call time."""
    assert cache.resolve_cache_dir(cache.DEFAULT_CACHE_DIR, "pkg") == (
        home / ".cache" / "pkg"
    )


@pytest.mark.parametrize("value", [None, ""])
def test_resolve_falsy_disables(value: str | None) -> None:
    """This function checks that None and "" mean no cache."""
    assert cache.resolve_cache_dir(value, "pkg") is None


def test_resolve_path(tmp_path: Path) -> None:
    """This function checks that any other value is the directory."""
    assert cache.resolve_cache_dir(str(tmp_path), "pkg") == tmp_path


def test_cache_path_hides_secrets_and_ignores_order(tmp_path: Path) -> None:
    """This function checks that secret parameters and parameter order do not change the name."""
    a = cache.cache_path(
        tmp_path, "e", [("api_key", "1"), ("x", "a"), ("y", 2)], hidden=["api_key"]
    )
    b = cache.cache_path(
        tmp_path, "e", [("y", "2"), ("x", "a"), ("api_key", "9")], hidden=["api_key"]
    )
    assert a == b
    assert a is not None
    assert a.suffix == ".json"
    assert cache.cache_path(tmp_path, "other", [("x", "a")]) != a


def test_cache_path_off() -> None:
    """This function checks that no directory means no path."""
    assert cache.cache_path(None, "e", None) is None


def test_disk_cache_round_trip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a stored answer is a hit while fresh and a miss once expired."""
    lg = logging.getLogger("wrapkit_cache_test")
    store = cache.DiskCache(tmp_path / "c", 60.0, hidden=["k"], logger=lg)
    assert (tmp_path / "c").is_dir()
    assert store.get("e", [("k", "s")]) == (False, None)
    store.put("e", [("k", "s")], None)
    with caplog.at_level(logging.DEBUG, logger="wrapkit_cache_test"):
        assert store.get("e", [("k", "other")]) == (True, None)
        file = store.path("e", [])
        assert file is not None
        old = time.time() - 120
        os.utime(file, (old, old))
        assert store.get("e", []) == (False, None)
    assert "Cache hit" in caplog.text
    assert "Cache expired" in caplog.text


def test_disk_cache_off_never_stores() -> None:
    """This function checks that a cache with no directory never hits and never writes."""
    store = cache.DiskCache(None, 60.0)
    store.put("e", [], {"a": 1})
    assert store.get("e", []) == (False, None)


def test_disk_cache_without_logger(tmp_path: Path) -> None:
    """This function checks that a hit works with no logger configured."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", None, {"a": [1, 2]})
    assert store.get("e", None) == (True, {"a": [1, 2]})


def test_disk_cache_unreadable_entry_is_a_miss(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a truncated entry (say, an interrupted write) is a miss, not an error."""
    lg = logging.getLogger("wrapkit_cache_test")
    store = cache.DiskCache(tmp_path, 60.0, logger=lg)
    file = store.path("e", [])
    assert file is not None
    file.write_text('{"a": [1, 2', encoding="utf-8")
    with caplog.at_level(logging.DEBUG, logger="wrapkit_cache_test"):
        assert store.get("e", []) == (False, None)
    assert "unreadable" in caplog.text
    store.put("e", [], {"a": [1, 2]})
    assert store.get("e", []) == (True, {"a": [1, 2]})


def test_disk_cache_entry_nested_too_deeply_is_a_miss(tmp_path: Path) -> None:
    """This function checks that a file JSON cannot read for its depth is a miss, not a RecursionError."""
    store = cache.DiskCache(tmp_path, 60.0)
    file = store.path("e", [])
    assert file is not None
    file.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    assert store.get("e", []) == (False, None)


def test_disk_cache_folder_deleted_in_use_is_made_again(tmp_path: Path) -> None:
    """This function checks that a cache cleared by deleting its folder stores answers again."""
    folder = tmp_path / "a" / "cache"
    store = cache.DiskCache(folder, 60.0)
    store.put("e", [], {"a": 1})
    shutil.rmtree(tmp_path / "a")
    assert store.get("e", []) == (False, None)
    store.put("e", [], {"a": 2})
    assert store.get("e", []) == (True, {"a": 2})
    # Something else in its place is an error, and is left alone.
    shutil.rmtree(folder)
    folder.write_text("a file", encoding="utf-8")
    with pytest.raises(OSError, match="cache"):
        store.put("e", [], {"a": 3})
    assert folder.read_text("utf-8") == "a file"


def test_disk_cache_put_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a write that fails part way leaves the old entry and no temp file."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", [], {"a": 1})

    def _fail(*_a: object, **_k: object) -> None:
        """This function simulates the swap failing (disk full, killed process)."""
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr("pathlib.Path.replace", _fail)
    with pytest.raises(OSError, match="disk full"):
        store.put("e", [], {"a": 2})
    assert store.get("e", []) == (True, {"a": 1})
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_disk_cache_put_interrupted_with_the_temp_file_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a cleanup that fails does not hide the Ctrl+C that stopped the write."""
    store = cache.DiskCache(tmp_path, 60.0)

    def _interrupted(*_a: object, **_k: object) -> None:
        """This function simulates Ctrl+C during the swap."""
        raise KeyboardInterrupt

    def _in_use(*_a: object, **_k: object) -> None:
        """This function simulates another program holding the temp file open."""
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: None)
    monkeypatch.setattr("pathlib.Path.replace", _interrupted)
    monkeypatch.setattr("pathlib.Path.unlink", _in_use)
    with pytest.raises(KeyboardInterrupt):
        store.put("e", [], {"a": 1})


def test_disk_cache_put_waits_for_an_entry_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that put tries again while Windows refuses to replace the entry."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", [], {"a": 1})
    real_replace = Path.replace
    refusals = [PermissionError(13, "Access is denied")] * 3
    waits: list[float] = []

    def _replace(self: Path, target: Path) -> Path:
        """This function refuses three times, as Windows does while another thread reads the entry."""
        if refusals:
            raise refusals.pop()
        return real_replace(self, target)

    monkeypatch.setattr("wrapkit._files._WINDOWS", True)
    monkeypatch.setattr("wrapkit._files.time.sleep", waits.append)
    monkeypatch.setattr("pathlib.Path.replace", _replace)
    store.put("e", [], {"a": 2})
    assert len(waits) == 3
    assert store.get("e", []) == (True, {"a": 2})
    assert _temp_files(tmp_path) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_disk_cache_put_while_a_reader_holds_the_entry_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks a real reader: put waits until it closes the entry, or raises and changes nothing."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", [], {"a": 1})
    file = store.path("e", [])
    assert file is not None
    waits: list[float] = []
    monkeypatch.setattr("wrapkit._files.time.sleep", waits.append)
    with file.open("rb"):
        with pytest.raises(PermissionError):
            store.put("e", [], {"a": 2})
        assert waits
        assert store.get("e", []) == (True, {"a": 1})
        assert _temp_files(tmp_path) == []
    with file.open("rb") as reader:
        # The reader closes the entry while put waits for the first time.
        monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: reader.close())
        store.put("e", [], {"a": 3})
    assert store.get("e", []) == (True, {"a": 3})
    assert _temp_files(tmp_path) == []


@pytest.mark.parametrize("kind", ["hard", "symbolic"])
def test_disk_cache_put_never_writes_through_a_planted_temp_name(
    tmp_path: Path, kind: str
) -> None:
    """This function checks that a link planted at the old guessable temp name, and its target, stay as they were."""
    directory = tmp_path / "c"
    store = cache.DiskCache(directory, 60.0)
    file = store.path("e", [("x", "1")])
    assert file is not None
    canary = tmp_path / "canary.txt"
    canary.write_text("CANARY", encoding="utf-8")
    # The name put used to write, <entry>.<pid>.tmp: anyone who can write the
    # directory could guess it and plant a link there first.
    planted = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    _link_or_skip(kind, planted, canary)
    store.put("e", [("x", "1")], {"a": 1})
    assert canary.read_text(encoding="utf-8") == "CANARY"
    assert _temp_files(directory) == [planted.name]
    assert stat.S_ISREG(file.lstat().st_mode)
    assert not file.samefile(canary)
    assert file.read_bytes() == b'{"a": 1}'
    assert store.get("e", [("x", "1")]) == (True, {"a": 1})


def test_disk_cache_puts_never_share_a_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a second put of the same key, landing mid-put, writes its own temp file."""
    store = cache.DiskCache(tmp_path, 60.0)
    file = store.path("e", [])
    assert file is not None
    real_replace = Path.replace
    temps: list[Path] = []

    def _replace(self: Path, target: Path) -> Path:
        """This function runs a whole second put between the first one's write and its swap."""
        temps.append(self)
        if len(temps) == 1:
            store.put("e", [], {"by": "second"})
        return real_replace(self, target)

    monkeypatch.setattr("pathlib.Path.replace", _replace)
    store.put("e", [], {"by": "first"})
    first, second = temps
    assert first != second
    for temp in temps:
        assert temp.parent == tmp_path
        assert temp.name.startswith(f"{file.name}.")
        assert temp.name.endswith(".tmp")
        assert temp.name != f"{file.name}.{os.getpid()}.tmp"
    # Each put swapped in its own complete file, so the last swap wins.
    assert store.get("e", []) == (True, {"by": "first"})
    assert _temp_files(tmp_path) == []


def test_disk_cache_put_unserialisable_creates_nothing(tmp_path: Path) -> None:
    """This function checks that an answer JSON cannot encode raises before any file is created."""
    store = cache.DiskCache(tmp_path, 60.0)
    with pytest.raises(TypeError, match="not JSON serializable"):
        store.put("e", [], {1, 2})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_disk_cache_entry_is_owner_only(tmp_path: Path) -> None:
    """This function checks that on POSIX an entry is created readable and writable by its owner only."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", [], {"a": 1})
    file = store.path("e", [])
    assert file is not None
    assert stat.S_IMODE(file.stat().st_mode) == 0o600


def test_disk_cache_symlinked_entry_is_a_miss(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a symlink at the entry name is a miss and that put replaces the link itself."""
    lg = logging.getLogger("wrapkit_cache_test")
    store = cache.DiskCache(tmp_path / "c", 60.0, logger=lg)
    file = store.path("e", [])
    assert file is not None
    target = tmp_path / "elsewhere.json"
    target.write_text('{"a": 1}', encoding="utf-8")
    _link_or_skip("symbolic", file, target)
    with caplog.at_level(logging.DEBUG, logger="wrapkit_cache_test"):
        assert store.get("e", []) == (False, None)
    assert "unreadable" in caplog.text
    store.put("e", [], {"a": 2})
    assert target.read_text(encoding="utf-8") == '{"a": 1}'
    assert not file.is_symlink()
    assert store.get("e", []) == (True, {"a": 2})


def test_disk_cache_entry_that_is_not_a_file_is_never_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a directory at the entry name is a miss, decided without opening it."""
    lg = logging.getLogger("wrapkit_cache_test")
    store = cache.DiskCache(tmp_path, 60.0, logger=lg)
    file = store.path("e", [])
    assert file is not None
    file.mkdir()

    def _no_read(*_a: object, **_k: object) -> str:
        """This function fails the test if get opens the entry."""
        msg = "get opened an entry that is not a regular file"
        raise AssertionError(msg)

    monkeypatch.setattr("pathlib.Path.read_text", _no_read)
    with caplog.at_level(logging.DEBUG, logger="wrapkit_cache_test"):
        assert store.get("e", []) == (False, None)
    assert "unreadable" in caplog.text


def test_disk_cache_fifo_entry_is_a_miss(tmp_path: Path) -> None:
    """This function checks that a FIFO at the entry name is a miss instead of blocking the read forever."""
    if sys.platform == "win32":
        pytest.skip("FIFOs are POSIX only")
    store = cache.DiskCache(tmp_path, 60.0)
    file = store.path("e", [])
    assert file is not None
    os.mkfifo(file)
    assert store.get("e", []) == (False, None)


def test_disk_cache_zero_ttl_never_hits(tmp_path: Path) -> None:
    """This function checks that a zero TTL refetches even when the file's time is ahead of the clock."""
    store = cache.DiskCache(tmp_path, 0)
    store.put("e", [("a", "1")], {"x": 1})
    file = store.path("e", [("a", "1")])
    assert file is not None
    assert store.get("e", [("a", "1")]) == (False, None)
    ahead = time.time() + 5
    os.utime(file, (ahead, ahead))
    assert store.get("e", [("a", "1")]) == (False, None)


def test_disk_cache_future_entry_is_expired(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that an entry dated ahead of the clock is expired, not fresh until then."""
    lg = logging.getLogger("wrapkit_cache_future_test")
    store = cache.DiskCache(tmp_path, 3600, logger=lg)
    store.put("e", [("a", "1")], {"x": 1})
    file = store.path("e", [("a", "1")])
    assert file is not None
    # A day ahead: the old check served this for a day plus the TTL.
    ahead = time.time() + 86_400
    os.utime(file, (ahead, ahead))
    with caplog.at_level(logging.DEBUG, logger="wrapkit_cache_future_test"):
        assert store.get("e", [("a", "1")]) == (False, None)
    assert "Cache expired" in caplog.text
    # The next put dates the entry now, and it is fresh again.
    store.put("e", [("a", "1")], {"x": 2})
    assert store.get("e", [("a", "1")]) == (True, {"x": 2})


def test_disk_cache_just_written_entry_is_a_hit(tmp_path: Path) -> None:
    """This function checks that an entry read right after it is written is never taken as future-dated."""
    store = cache.DiskCache(tmp_path, 60)
    # In float seconds, about 1 write in 130 looked a hair ahead of the clock;
    # whole nanoseconds never do, so every one of these must hit.
    for i in range(500):
        store.put("e", [("i", str(i))], i)
        assert store.get("e", [("i", str(i))]) == (True, i)


def test_cache_key_names_the_default_file(tmp_path: Path) -> None:
    """This function checks that cache_key is the stem of cache_path's file, and pinned since 0.6."""
    key = cache.cache_key("e", [("a", "1"), ("k", "s")], hidden=["k"])
    assert key == "b05411dc85d4f235447dcdea082b070333f1c0a4fdb095e5a8af11ecd4d8eea3"
    assert cache.cache_path(tmp_path, "e", [("a", 1)]) == tmp_path / f"{key}.json"
    store = cache.DiskCache(tmp_path, 60.0, hidden=["k"])
    assert store.key("e", [("k", "x"), ("a", "1")]) == key


class Codes:
    """This class holds codes and has no text of its own, so it prints as its memory address."""

    def __init__(self, *codes: str) -> None:
        """
        This method keeps the codes.

        Args:
            *codes (str): The codes.
        """
        self.codes = codes

    def __iter__(self) -> Iterator[str]:
        """
        This method goes through the codes.

        Returns:
            Iterator[str]: The codes.
        """
        return iter(self.codes)


class Scope(enum.Flag):
    """This class is a flag: its members are made of members."""

    READ = 1
    WRITE = 2


class Mode(enum.IntFlag):
    """This class is a flag that is a number too."""

    A = 1
    B = 2


def _key(value: Any) -> str:
    """
    This function returns the key of a request with one parameter.

    Args:
        value (Any): The parameter's value.

    Returns:
        str: The key.
    """
    return cache.cache_key("e", [("id", value)])


# Two arrays that differ in the middle, which str() leaves out.
LONG = np.arange(1100)
LONG_CHANGED = np.where(LONG == 550, 0, LONG)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (LONG, LONG_CHANGED),
        (LONG.reshape(1, 1100), LONG_CHANGED.reshape(1, 1100)),
        ([LONG], [LONG_CHANGED]),
        ({"a": LONG}.values(), {"a": LONG_CHANGED}.values()),
        (pd.Series(LONG[:100]), pd.Series(np.where(LONG[:100] == 50, 0, LONG[:100]))),
        (pd.Index(LONG.astype(str)), pd.Index(LONG_CHANGED.astype(str))),
        (pd.Series(["a" * 60 + "b"]), pd.Series(["a" * 60 + "c"])),
        (np.array([0.123456789012]), np.array([0.123456789013])),
        (pd.Series([0.12345678]), pd.Series([0.12345679])),
        (pd.Series([1234567890.1]), pd.Series([1234567890.2])),
        (np.array([[0.1], [12345678.25]]), np.array([[0.1], [12345678.24]])),
        (pd.Series(["K1", "K10", " K1"]), pd.Series(["K1", "K10", "K1"])),
        (pd.Series([None, "a"], dtype=object), pd.Series(["None", "a"], dtype=object)),
        (Codes("a", "b"), Codes("a", "c")),
        (
            pd.Series([pd.Series([1, 2]), *range(99)]),
            pd.Series([pd.Series([1, 2]), *range(50), 0, *range(51, 99)]),
        ),
    ],
    ids=[
        "array",
        "two dimensions",
        "array in a list",
        "array in a view",
        "Series",
        "Index",
        "long text",
        "rounded array",
        "rounded Series",
        "large number in a Series",
        "rounded in two dimensions",
        "leading blank",
        "None and its name",
        "no text",
        "Series in a Series",
    ],
)
def test_values_whose_text_is_cut_have_their_own_key(one: Any, other: Any) -> None:
    """This function checks that two values differ in the key where str() cuts, rounds or gives an address."""
    assert _key(one) != _key(other)


@pytest.mark.parametrize("length", [2, 1100])
def test_array_has_the_key_of_its_items(length: int) -> None:
    """This function checks that an array, a Series and an index have the key of the texts they are sent as."""
    numbers = np.arange(length)
    sent = [str(item) for item in range(length)]
    for value in (
        numbers,
        numbers.astype(str),
        numbers.astype(object),
        pd.Series(numbers, name="n", index=numbers + 5),
        pd.Index(numbers),
        pd.RangeIndex(length),
        pd.Categorical(sent),
    ):
        assert _key(value) == _key(sent)
    assert _key(np.array([0.1, 2.0], dtype="float32")) == _key(["0.1", "2.0"])
    assert _key(Codes("a", "b")) == _key(["a", "b"])


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        1.5,
        "a",
        b"a",
        [1, "a", None],
        [["a"], ["b"]],
        ("a", 2),
        range(5),
        {"a": 1}.keys(),
        {"a": 1},
        {3, 1, 2},
        {"a"},
        frozenset({"a"}),
        np.array(5),
        [np.float64(1.5), dt.date(2026, 1, 1)],
        collections.deque(["a", "b"]),
        list(range(5000)),
        # Their items are of their own kind, without end.
        Scope.READ,
        Scope.READ | Scope.WRITE,
        [Scope.READ],
        Mode.A,
        Mode.A | Mode.B,
        collections.UserString("ab"),
        [collections.UserString("ab")],
    ],
    ids=lambda value: f"{type(value).__name__} {value!r:.20}",
)
def test_value_that_is_no_array_keeps_its_key(value: Any) -> None:
    """This function checks that any value but an array, a Series or an index still has the key of str(value)."""
    assert _key(value) == _key(str(value))


@pytest.mark.filterwarnings("ignore:the matrix subclass")
def test_matrix_keeps_its_key() -> None:
    """This function checks a np.matrix, whose rows are matrices again, without end."""
    for value in (np.matrix([[1, 2], [3, 4]]), [np.matrix([[1, 2]])]):
        assert _key(value) == _key(str(value))


def test_key_of_a_set_is_the_same_in_every_run() -> None:
    """This function checks that a set of texts, whose order changes from run to run, is sorted in the key."""
    codes = {"PT", "ES", "FR"}
    assert _key(codes) == _key(frozenset(codes)) == _key(["ES", "FR", "PT"])


def test_an_iterator_is_refused_as_part_of_a_key(tmp_path: Path) -> None:
    """This function checks that an iterator raises, unread, unless it is hidden or the cache is off."""
    store = cache.DiskCache(tmp_path, 60.0, hidden=["k"])
    codes = map(str, [1, 2])
    with pytest.raises(TypeError, match=r"'id' is an iterator \(map\)"):
        store.get("e", [("id", codes)])
    assert store.get("e", [("k", codes)]) == (False, None)
    assert cache.DiskCache(None, 60.0).get("e", [("id", codes)]) == (False, None)
    assert list(codes) == ["1", "2"]


def test_disk_cache_with_a_given_key(tmp_path: Path) -> None:
    """This function checks that a caller's key names the entry instead of the endpoint and parameters."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", [], {"a": 1}, key="post-abc_1.0")
    assert (tmp_path / "post-abc_1.0.json").is_file()
    assert store.get("other", [("x", "y")], key="post-abc_1.0") == (True, {"a": 1})
    assert store.get("e", []) == (False, None)
    assert cache.DiskCache(None, 60.0).path("e", [], key="abc") is None


def test_disk_cache_keys_in_another_letter_case(tmp_path: Path) -> None:
    """This function checks that no key gets the answer of one that differs only in letter case."""
    if sys.platform == "darwin":
        pytest.skip("macOS does not tell the true name of a file")
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("series/EXR", None, "for EXR", key="EXR")
    assert store.get("series/EXR", None, key="EXR") == (True, "for EXR")
    assert store.get("series/exr", None, key="exr") == (False, None)
    store.put("series/exr", None, "for exr", key="exr")
    assert store.get("series/exr", None, key="exr") == (True, "for exr")
    assert store.get("series/EXR", None, key="EXR") != (True, "for exr")


@pytest.mark.parametrize("key", ["", "../up", ".hidden", "a/b", "a\\b", "é", "x" * 201])
def test_disk_cache_refuses_unsafe_keys(tmp_path: Path, key: str) -> None:
    """This function checks that a key that is not a plain file name is refused before any file is touched."""
    store = cache.DiskCache(tmp_path, 60.0)
    with pytest.raises(ValueError, match="cache key must be"):
        store.put("e", [], {"a": 1}, key=key)
    with pytest.raises(ValueError, match="cache key must be"):
        store.get("e", [], key=key)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("key", ["CON", "nul", "Aux.json", "com1", "LPT9.x.y", "prn"])
def test_windows_device_names_are_refused(key: str) -> None:
    """This function checks that a key Windows would open as a device is refused, in any case and with an extension."""
    with pytest.raises(ValueError, match="Windows device name"):
        cache._checked_key(key)


@pytest.mark.parametrize("key", ["CONSOLE", "nul_rates", "com10", "x.NUL", "LPT"])
def test_names_near_windows_devices_are_kept(key: str) -> None:
    """This function checks that names that only contain or extend a device name stay valid."""
    assert cache._checked_key(key) == key
