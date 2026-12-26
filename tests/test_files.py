"""Tests for wrapkit._files: retries while Windows refuses a file operation, and whole writes."""

from __future__ import annotations  # For postponed evaluation of annotations

import contextlib  # For carrying on after a simulated Ctrl+C
import dis  # For the names of the bytecodes a simulated Ctrl+C can follow
import errno  # For the error numbers of the simulated refusals
import os  # For the name of the system
import stat  # For making a file read-only and checking modes
import sys  # For the tests of what Windows itself refuses
from typing import TYPE_CHECKING, Any  # For type hints

import pytest  # For fixtures, parametrize, skips and raises

from wrapkit import _files  # ruff: ignore[import-private-name] - tests the private module itself

if TYPE_CHECKING:
    from pathlib import Path  # For the type of the files under test
    from types import FrameType  # For the type of a trace function's argument


class _Refused:
    """This class is a file operation that fails a given number of times, then returns its arguments."""

    def __init__(self, error: OSError, times: int) -> None:
        """
        This method sets what the operation raises, and how often.

        Args:
            error (OSError): The error of the failing calls.
            times (int): How many calls fail.
        """
        self.error = error
        self.times = times
        self.calls = 0

    def __call__(self, *args: object, **kwargs: object) -> object:
        """
        This method raises the error, or returns its arguments once the failures are used up.

        Args:
            *args (object): Any arguments.
            **kwargs (object): Any keyword arguments.

        Returns:
            object: The arguments, as a tuple and a dictionary.
        """
        self.calls += 1
        if self.calls <= self.times:
            raise self.error
        return args, kwargs


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """
    This function records the waits instead of sleeping, with the Windows behaviour switched on.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patches after the test.

    Returns:
        list[float]: The waits asked for so far, in seconds.
    """
    seen: list[float] = []
    monkeypatch.setattr(_files, "_WINDOWS", True)
    monkeypatch.setattr("wrapkit._files.time.sleep", seen.append)
    return seen


def _denied() -> PermissionError:
    """
    This function returns the error Windows gives for a file that is in use.

    Returns:
        PermissionError: The error.
    """
    return PermissionError(errno.EACCES, "Access is denied")


def test_a_successful_operation_never_waits(waits: list[float]) -> None:
    """This function checks that the operation gets its arguments and its result comes back, with no wait."""
    action = _Refused(_denied(), 0)
    assert _files.retry_while_in_use(action, 1, flag=True) == ((1,), {"flag": True})
    assert action.calls == 1
    assert waits == []


def test_a_refused_operation_is_tried_again(waits: list[float]) -> None:
    """This function checks that the operation is tried until it works, after waits that grow."""
    action = _Refused(_denied(), 5)
    assert _files.retry_while_in_use(action, "x") == (("x",), {})
    assert action.calls == 6
    assert len(waits) == 5
    # Each wait is drawn between half its size and its size, and sizes double.
    assert waits == sorted(waits)
    assert 0 < waits[0] <= 0.001


def test_a_lasting_refusal_is_raised_within_a_second(waits: list[float]) -> None:
    """This function checks that the refusal itself is raised in the end, after waits of a second at most."""
    error = _denied()
    action = _Refused(error, 1_000)
    with pytest.raises(PermissionError) as caught:
        _files.retry_while_in_use(action)
    assert caught.value is error
    assert action.calls == len(waits) + 1
    assert 0.4 < sum(waits) <= 1.0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows refuses these")
@pytest.mark.parametrize(
    ("target", "attempts"), [("read-only", 1), ("folder", 1), ("open", 16)]
)
def test_only_a_refusal_that_may_pass_is_waited_for(
    tmp_path: Path, waits: list[float], target: str, attempts: int
) -> None:
    """This function checks that replacing a read-only file or a folder fails at once, and an open file does not."""
    source, file = tmp_path / "new", tmp_path / "old"
    source.write_text("new", encoding="utf-8")
    if target == "folder":
        file.mkdir()
    else:
        file.write_text("old", encoding="utf-8")
    if target == "read-only":
        file.chmod(stat.S_IREAD)
    reader = file.open(encoding="utf-8") if target == "open" else None
    try:
        with pytest.raises(PermissionError):
            _files.retry_while_in_use(source.replace, file)
    finally:
        if reader:
            reader.close()
    assert len(waits) == attempts - 1
    assert source.read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENOSPC, "No space left on device"),
        FileNotFoundError(errno.ENOENT, "No such file or directory"),
    ],
)
def test_another_error_is_raised_at_once(waits: list[float], error: OSError) -> None:
    """This function checks that only a refusal is tried again, not a full disk or a missing file."""
    action = _Refused(error, 1)
    with pytest.raises(OSError, match=str(error.strerror)) as caught:
        _files.retry_while_in_use(action)
    assert caught.value is error
    assert action.calls == 1
    assert waits == []


def test_other_systems_raise_at_once(
    waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that outside Windows, where a refusal is about access rights, nothing is tried again."""
    monkeypatch.setattr(_files, "_WINDOWS", False)
    action = _Refused(_denied(), 1)
    with pytest.raises(PermissionError):
        _files.retry_while_in_use(action)
    assert action.calls == 1
    assert waits == []


def test_write_atomic_replaces_a_file(tmp_path: Path) -> None:
    """This function checks that the bytes are stored as they are, in a private file, with no temp file left."""
    file = tmp_path / "k1.json"
    for data in (b"a\nb\r\n", b"", b"second"):
        _files.write_atomic(file, data)
        assert file.read_bytes() == data
    assert list(tmp_path.iterdir()) == [file]
    if os.name == "posix":
        assert stat.S_IMODE(file.stat().st_mode) == 0o600


# A Ctrl+C right after open returns: Python itself closes the file, and says so.
@pytest.mark.filterwarnings("ignore:unclosed file:ResourceWarning")
def test_write_atomic_interrupted_anywhere_leaves_no_temp_file(tmp_path: Path) -> None:
    """This function checks that a Ctrl+C at any moment of the write leaves the old file or the new one, and no other."""
    file = tmp_path / "k1.json"
    seen, stop = 0, -1
    before: dict[FrameType, str] = {}  # the last bytecode of each function

    def _trace(frame: FrameType, event: str, _arg: object) -> Any:
        """
        This function interrupts the module's code, or pathlib's, at one of the moments Python can.

        Python looks for a Ctrl+C when a call returns and when a function starts.
        """
        nonlocal seen
        name = frame.f_code.co_filename
        if not name.endswith("_files.py") and "pathlib" not in name:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            seen += before.get(frame, "").startswith(("CALL", "RESUME"))
            before[frame] = dis.opname[frame.f_code.co_code[frame.f_lasti]]
            if seen == stop:
                raise KeyboardInterrupt
        return _trace

    def _write(data: bytes, moment: int = -1) -> None:
        """This function writes the file under the trace function, then puts back a debugger's or coverage's own."""
        nonlocal seen, stop
        seen, stop = 0, moment
        before.clear()
        tracer = sys.gettrace()
        sys.settrace(_trace)
        try:
            _files.write_atomic(file, data)
        finally:
            sys.settrace(tracer)

    for _ in range(2):  # Python traces bytecodes from the second time on
        _write(b"old")
    moments = seen
    assert moments > 20
    for moment in range(1, moments + 1):
        with contextlib.suppress(KeyboardInterrupt):
            _write(b"new", moment)
        assert list(tmp_path.iterdir()) == [file]
        assert file.read_bytes() in {b"old", b"new"}
    assert file.read_bytes() == b"new"


def test_write_atomic_never_takes_a_name_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a file at the temp name is an error, and keeps its content."""
    monkeypatch.setattr("wrapkit._files.secrets.token_urlsafe", lambda _: "drawn")
    planted = tmp_path / "k1.json.drawn.tmp"
    planted.write_text("CANARY", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _files.write_atomic(tmp_path / "k1.json", b"x")
    assert planted.read_text(encoding="utf-8") == "CANARY"
    assert list(tmp_path.iterdir()) == [planted]


def test_write_atomic_in_a_folder_that_refuses_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    """This function checks that a refusal to create the temp file is raised, not met with name after name."""
    tried: list[str] = []

    def _denied_open(path: Path, *_a: object, **_k: object) -> Any:
        """This function refuses every new file, as Windows does in a folder without the right to write."""
        tried.append(str(path))
        raise PermissionError(errno.EACCES, "Access is denied", str(path))

    monkeypatch.setattr(_files, "open", _denied_open, raising=False)
    with pytest.raises(PermissionError):
        _files.write_atomic(tmp_path / "k1.json", b"x")
    assert len(tried) == 1
    assert waits == []
