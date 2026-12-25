"""
Author: Elko Gerville-Reache
Date Created: 2025-09-22
Date Modified: 2026-10-27
Description:
    Sequence utility functions.
"""

from collections.abc import Sequence
from itertools import cycle, islice
from typing import Any, TypeVar, overload

import numpy as np
from astropy.units import Quantity
from numpy.typing import NDArray

from visualastro.core.array_types import _is_scalar
from visualastro.core.data import _ndim

__all__ = ['match_length']


T = TypeVar('T')


@overload
def _cycle(data: list[T], i: int) -> T: ...

@overload
def _cycle(data: tuple[T, ...], i: int) -> T: ...

@overload
def _cycle(data: NDArray, i: int) -> Any: ...

@overload
def _cycle(data: Sequence[T], i: int) -> T: ...

def _cycle(data, i):
    """
    Cycle through a list continuously. When
    the bounds are reached, the index is reset
    to zero.

    This function is meant to be called inside
    of a loop, when lists of different lengths
    need to be iterated upon concurently.

    Parameters
    ----------
    data : list[T]
        Input data list.
    i : int
        Loop index.
    j : int
        Offset to add onto `i`. For internal
        cycling uses.

    Returns
    -------
    T :
        `data` element.
    """
    if not isinstance(data, (Sequence, np.ndarray)):
        raise ValueError(
            'data must be a Sequence or NDArray! '
            f'got {type(data).__name__}'
        )
    return data[int(i) % len(data)]


def match_length(lst: list, ref: list | int) -> list:
    """
    Cycle or crop a list to match the length of a reference sequence.

    Parameters
    ----------
    lst : list
        Sequence to extend or crop.
    ref : list | int
        Reference sequence whose length `lst` is matched to.
        Can also be an int.

    Returns
    -------
    list :
        `lst` cycled (if shorter) or cropped (if longer) to len(ref).
    """
    ref_len = ref if isinstance(ref, int) else len(ref)
    return list(islice(cycle(lst), ref_len))


@overload
def _unwrap_if_single(
    array: list[T]
) -> T | list[T]: ...

@overload
def _unwrap_if_single(
    array: tuple[T, ...]
) -> T | tuple[T, ...]: ...

@overload
def _unwrap_if_single(
    array: Any
) -> Any: ...

def _unwrap_if_single(
    array: Sequence[T] | NDArray[Any]
) -> T | Sequence[T] | NDArray[Any]:
    """
    Unwrap an array-like object if it contains exactly one element.

    If the input has length 1, the sole element is returned.
    Otherwise, the input is returned unchanged. This is primarily
    intended for user-facing APIs that return either a single object
    or a collection depending on the number of results.

    Parameters
    ----------
    array : Sequence[T]
        A sequence-like object supporting `len()` and indexing.
        Must have at least one element.

    Returns
    -------
    T or Sequence[T]
        The sole element if `len(array) == 1`, otherwise the original
        input sequence.
    """
    if isinstance(array, (list, tuple, np.ndarray)):
        return array[0] if len(array) == 1 else array
    return array


def _roll(items: list[T], shift: int) -> list[T]:
    """
    Roll a list by `shift` positions.

    Parameters
    ----------
    items : list
        List to roll. Not modified.
    shift : int
        Positive shifts elements right, negative shifts left.

    Returns
    -------
    list
        New rolled list. Empty input returns an empty list.
    """
    n = len(items)
    if n == 0:
        return []
    shift = int(shift) % n
    return items[-shift:] + items[:-shift] if shift else list(items)


def _broadcast(
    value: float | Sequence | Quantity | None,
    n: int,
    name: str | None = None
) -> list[float | Quantity]:
    """
    Expand a scalar or sequence into a list of length `n`.

    Parameters
    ----------
    value : float | Sequence | astropy.units.Quantity | None
        A scalar (or `None`) is repeated `n` times. A sequence or
        array is converted to a list and must have length `n`.
    n : int
        Required length of the returned list.
    name : str | None, optional, default=None
        Name of the argument, used in the error message. If `None`,
        the message refers to `value` generically.

    Returns
    -------
    list
        A list of length `n`.

    Raises
    ------
    ValueError
        If `value` is a sequence whose length is not `n`.

    Notes
    -----
    - A value is treated as a scalar if `value is None` or
      `np.ndim(value) == 0`. This includes strings and scalar
      `astropy.units.Quantity` objects.
    - Array-valued `Quantity` objects are split into a list of
      per-element `Quantity` objects.

    Examples
    --------
    >>> _broadcast(150, 3)
    [150, 150, 150]
    >>> _broadcast([1, 2, 3], 3, 'y')
    [1, 2, 3]
    >>> _broadcast([1, 2], 3, 'y')
    ValueError: len(y)=2 != number of lines=3
    >>> _broadcast([1, 2], 3)
    ValueError: len(value)=2 != number of lines=3
    """
    if value is None or _is_scalar(value):
        return [value] * n
    values = list(value)
    if len(values) != n:
        raise ValueError(
            f'len({name or "value"})={len(values)} != number of lines={n}'
        )
    return values


def _broadcast_param(
    value: Any,
    n: int,
    name: str | None = None,
) -> list:
    """
    Expand a parameter into a list of length `n`, using type-based detection.

    Only `list` and `numpy.ndarray` are treated as per-item sequences. All
    other types, including tuples, are treated as a single value and repeated.
    This keeps tuple-valued scalars (RGB(A) colors, dash patterns) intact.

    Parameters
    ----------
    value : Any
        Parameter to expand.
        - `list` | `numpy.ndarray` (ndim > 0): one entry per item.
        - Length-1 `list` | `numpy.ndarray`: its single entry is repeated `n` times.
        - Anything else (str, tuple, number, `None`, 0-d array): repeated `n` times.
    n : int
        Required length of the returned list.
    name : str | None, optional, default=None
        Parameter name used in the error message. If `None`, 'value' is used.

    Returns
    -------
    list
        List of length `n`.

    Raises
    ------
    ValueError
        If `value` is a `list` or `numpy.ndarray` whose length is neither 1
        nor `n`.

    See Also
    --------
    _broadcast : Strict variant. Any non-scalar (per `np.ndim`), including
        tuples, is treated as a sequence and must have length exactly `n`.

    Notes
    -----
    - A length-1 sequence is broadcast so that callers which wrap scalars
      into single-element lists (e.g. `color='k'` -> `['k']`) are handled.
      This can mask genuine length mismatches when `n > 1`.
    - Array-valued `astropy.units.Quantity` is a `numpy.ndarray` subclass and
      is split into per-element `Quantity` objects.
    - If `n == 0`, a length-1 input returns `[]`.

    Examples
    --------
    >>> _broadcast_param('k', 3)
    ['k', 'k', 'k']
    >>> _broadcast_param((0.1, 0.2, 0.3), 2)
    [(0.1, 0.2, 0.3), (0.1, 0.2, 0.3)]
    >>> _broadcast_param(['r', 'g', 'b'], 3, 'color')
    ['r', 'g', 'b']
    >>> _broadcast_param(['k'], 3, 'color')
    ['k', 'k', 'k']
    >>> _broadcast_param(['r', 'g'], 3, 'color')
    ValueError: len(color)=2, expected 1 or 3
    """
    if not isinstance(value, (list, np.ndarray)) or _ndim(value) == 0:
        return [value] * n
    if len(value) == 1:
        return [value[0]] * n
    if len(value) != n:
        raise ValueError(f"len({name or 'value'})={len(value)}, expected 1 or {n}")
    return list(value)


def _common_value(values, name, label):
    """
    Return the value shared by all entries of a group.

    Parameters
    ----------
    values : Sequence
        Values of `name` for every line in the group. Non-empty.
    name : str
        Parameter name, used in the error message.
    label : str | None
        Group label, used in the error message.

    Returns
    -------
    Any
        The common value.

    Raises
    ------
    ValueError
        If entries of `values` differ.

    Examples
    --------
    >>> _common_value((1.0, 1.0, 1.0), 'y', '[OIII]')
    1.0
    >>> _common_value((1.0, 2.0), 'y', '[OIII]')
    ValueError: `y` must be identical for all lines sharing label '[OIII]'; got 1.0 and 2.0.
    """
    first, *rest = values
    for v in rest:
        if v != first:
            raise ValueError(
                f'`{name}` must be identical for all lines sharing '
                f'label {label!r}; got {first!r} and {v!r}.'
            )
    return first
