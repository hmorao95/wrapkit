"""Tests for wrapkit._files: trying a file operation again while Windows refuses it."""

from __future__ import annotations  # For postponed evaluation of annotations

import errno  # For the error numbers of the simulated refusals

import pytest  # For fixtures, parametrize and raises

from wrapkit import _files  # ruff: ignore[import-private-name] - tests the private module itself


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
