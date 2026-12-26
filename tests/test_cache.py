"""This module tests :mod:`wrapkit.cache`."""

from __future__ import annotations  # For postponed evaluation of annotations

import logging  # For the test loggers and caplog levels
import os  # For utime, getpid, mkfifo and the OS name
import stat  # For checking file modes and regular files
import sys  # For skipping the FIFO test on Windows
import time  # For dating entries in the past and the future
from pathlib import Path  # For the cache paths and the real Path.replace

import pytest  # For fixtures, parametrize, skips and raises

from wrapkit import cache  # For the module under test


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


def test_disk_cache_with_a_given_key(tmp_path: Path) -> None:
    """This function checks that a caller's key names the entry instead of the endpoint and parameters."""
    store = cache.DiskCache(tmp_path, 60.0)
    store.put("e", [], {"a": 1}, key="post-abc_1.0")
    assert (tmp_path / "post-abc_1.0.json").is_file()
    assert store.get("other", [("x", "y")], key="post-abc_1.0") == (True, {"a": 1})
    assert store.get("e", []) == (False, None)
    assert cache.DiskCache(None, 60.0).path("e", [], key="abc") is None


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
