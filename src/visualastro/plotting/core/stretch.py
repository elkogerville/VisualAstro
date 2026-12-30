from typing import Literal, TypeAlias

import matplotlib.colors as mcolors
import numpy as np
from astropy.units import Quantity
from astropy.visualization import (
    AsinhStretch,
    AsymmetricPercentileInterval,
    BaseInterval,
    BaseStretch,
    HistEqStretch,
    ImageNormalize,
    LinearStretch,
    LogStretch,
    MinMaxInterval,
    PercentileInterval,
    PowerDistStretch,
    PowerStretch,
    SinhStretch,
    SqrtStretch,
    SquaredStretch,
    ZScaleInterval,
)
from numpy.typing import NDArray

from visualastro.core.configuration import _Unset, config
from visualastro.core.kwargs import _raise_if_set, _resolve_default

__all__ = ['color_interval', 'color_norm', 'color_stretch']


IntervalType: TypeAlias = (
    Literal['minmax', 'zscale']
    | float
    | tuple[float, float]
    | BaseInterval
)

StretchName: TypeAlias = Literal[
    'linear', 'sqrt', 'squared', 'log', 'asinh',
    'sinh', 'power', 'powerdist', 'histeq'
]

StretchType: TypeAlias = StretchName | BaseStretch


_INTERVALS: dict[str, type[BaseInterval]] = {
    'minmax': MinMaxInterval,
    'zscale': ZScaleInterval,
}

_FIXED_STRETCHES: dict[str, type[BaseStretch]] = {
    'linear': LinearStretch,
    'sqrt': SqrtStretch,
    'squared': SquaredStretch,
}
_SCALED_STRETCHES: dict[str, type[BaseStretch]] = {
    'log': LogStretch,
    'asinh': AsinhStretch,
    'sinh': SinhStretch,
    'power': PowerStretch,
    'powerdist': PowerDistStretch,
}
_SUPPORTED_STRETCHES = [*_FIXED_STRETCHES, *_SCALED_STRETCHES, 'histeq']


def _resolve_interval(
    interval: IntervalType | None,
) -> BaseInterval | None:
    """
    Convert an interval specification to an Astropy interval object.

    Parameters
    ----------
    interval : IntervalType | None
        - `'minmax'` or `'zscale'` (case-insensitive).
        - A scalar `p` with `0 < p <= 100`: central percentile interval,
            i.e. `((100 - p) / 2, 100 - (100 - p) / 2)`. `99.5` clips 0.25%
            from each end.
        - `(low, high)` percentiles, with `0 <= low < high <= 100`.
        - A `BaseInterval` instance, returned unchanged.
        - `None`, returned unchanged.

    Returns
    -------
    BaseInterval | None

    Raises
    ------
    ValueError
        If a string is not a known interval or the percentiles are invalid.
    TypeError
        If `interval` is of an unsupported type (`bool` is rejected).
    """
    if interval is None or isinstance(interval, BaseInterval):
        return interval

    if (
        isinstance(interval, int | float | np.integer | np.floating) and
        not isinstance(interval, bool | np.bool_)
    ):
        percent = float(interval)
        if not 0 < percent <= 100:
            raise ValueError(
                f'A scalar percentile must satisfy 0 < p <= 100, got {percent}.'
            )
        return PercentileInterval(percent)

    if isinstance(interval, str):
        try:
            return _INTERVALS[interval.lower()]()
        except KeyError:
            raise ValueError(
                f'Unknown interval {interval!r}. '
                f'Supported strings: {list(_INTERVALS)}'
            ) from None

    if isinstance(interval, (tuple, list)) and len(interval) == 2:
        low, high = float(interval[0]), float(interval[1])
        if not 0 <= low < high <= 100:
            raise ValueError(
                f'Percentiles must satisfy 0 <= low < high <= 100, '
                f'got ({low}, {high}).'
            )
        return AsymmetricPercentileInterval(low, high)

    raise TypeError(
        'interval must be a str, a (low, high) percentile pair, a '
        f'BaseInterval, or None; got {type(interval).__name__}.'
    )


def color_interval(
    data: NDArray | Quantity,
    interval: IntervalType | None = None,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[float | None, float | None]:
    """
    Compute display limits for an image.

    The interval determines the limits from the finite values of `data`.
    Explicit `vmin` and `vmax` override the corresponding bound. If both
    are given, `data` is not inspected.

    Boolean data is not special-cased here; handle it before calling.

    Parameters
    ----------
    data : np.ndarray | Quantity
        Image values. Non-finite values (NaN, +-inf) are ignored by the
        built-in intervals. Units are stripped; `vmin` and `vmax` are
        interpreted in the unit of `data`.
    interval : IntervalType | None | _Unset, optional, default=None
        How to compute the data display limits:

        - `'minmax'` or `'zscale'`.
        - A scalar `p` with `0 < p <= 100`: central percentile interval.
          `99.5` uses the 0.25th and 99.75th percentiles.
        - `(low, high)` percentiles, for asymmetric cuts.
        - A `BaseInterval` instance.
        - `None`: compute nothing; only explicit `vmin`/`vmax` are returned.
        - `_UNSET`: use `config.interval`.

    vmin, vmax : float | np.floating | None, optional, default=None
        Explicit limits. Each overrides the interval for that bound.

    Returns
    -------
    vmin, vmax : float | None
        Resolved limits. A bound is `None` only if `interval` is `None`
        and the bound was not given explicitly.

    Raises
    ------
    ValueError
        If `data` has no finite values when limits must be computed, if
        the limits are not strictly increasing while at least one was set
        explicitly, or if `interval` is invalid.
    TypeError
        If `interval` is of an unsupported type.
    """
    limits_interval = _resolve_default(interval, config.interval)

    vmin = None if vmin is None else float(vmin)
    vmax = None if vmax is None else float(vmax)
    explicit = vmin is not None or vmax is not None

    if vmin is not None and vmax is not None:
        if vmin >= vmax:
            raise ValueError(f'vmin must be < vmax, got vmin={vmin}, vmax={vmax}.')
        return vmin, vmax

    resolved = _resolve_interval(limits_interval)
    if resolved is None:
        return vmin, vmax

    data = np.asarray(data)
    if not np.isfinite(data).any():
        raise ValueError('Cannot compute limits: data has no finite values.')

    low, high = resolved.get_limits(data)
    vmin = float(low) if vmin is None else vmin
    vmax = float(high) if vmax is None else vmax

    if explicit and vmin >= vmax:
        raise ValueError(
            f'Resolved limits are not increasing: vmin={vmin}, vmax={vmax}.'
        )
    return vmin, vmax


def color_stretch(
    stretch: StretchType,
    scale: float | None = None,
    data: NDArray | Quantity | None = None,
) -> BaseStretch:
    """
    Construct an Astropy stretch from its name and an optional ``scale``.

    A stretch is a function that transforms normalized intensities on the
    interval [0, 1] to new values on [0, 1]. Normalization limits are
    resolved separately by `color_interval`.

    Parameters
    ----------
    stretch : StretchType
        Which stretch to apply. Pass either its name or a ready-made
        :class:`~astropy.visualization.BaseStretch` instance. The following
        are the accepted stretch names, along with how ``scale`` applies to each:

        - ``'linear'``, ``'sqrt'``, ``'squared'``: ``scale`` parameter is not accepted.
        - ``'log'``, ``'asinh'``, ``'sinh'``, ``'power'``, ``'powerdist'``:
          ``scale`` is the Astropy parameter ``a``.
        - ``'histeq'``: histogram equalization, derived from ``data``.

    scale : float | np.floating | None, optional, default=None
        Stretch parameter. Must be finite and `> 0`. `None` uses the Astropy
        default for ``'log'``, ``'asinh'``, and ``'sinh'``, while ``'power'`` requires
        an explicit value. Not allowed with stretches that do not accept a ``scale``
        parameter, or with a :class:`~astropy.visualization.BaseStretch` instance.
    data : ArrayLike | None, optional, default=None
        Values to equalize. Required for ``'histeq'``, ignored otherwise.
        Non-finite values are dropped. For a mapping that does not spend
        resolution on clipped pixels, pass only values within the display
        limits.

    Returns
    -------
    BaseStretch : :class:`~astropy.visualization.BaseStretch`
        Stretch instance.

    Raises
    ------
    ValueError
        If ``stretch`` is not a supported name, if ``scale`` is given where it
        is not allowed or is not finite and ``> 0``, or if ``'histeq'`` has no
        finite ``data``.
    TypeError
        If ``stretch`` is not a ``str`` or :class:`~astropy.visualization.BaseStretch`.
    """
    if isinstance(stretch, BaseStretch):
        if scale is not None:
            raise ValueError(
                'scale cannot be combined with a stretch instance; '
                'set the parameter on the instance instead.'
            )
        return stretch

    if not isinstance(stretch, str):
        raise TypeError(
            f'stretch must be a str or BaseStretch, got {type(stretch).__name__}.'
        )

    if stretch not in _SUPPORTED_STRETCHES:
        raise ValueError(
            f'Unsupported stretch {stretch!r}. Supported: {_SUPPORTED_STRETCHES}'
        )

    if stretch in _FIXED_STRETCHES or stretch == 'histeq':
        if scale is not None:
            raise ValueError(f'stretch {stretch!r} takes no scale parameter.')
        if stretch in _FIXED_STRETCHES:
            return _FIXED_STRETCHES[stretch]()

        if data is None:
            raise ValueError("stretch 'histeq' requires data.")
        values = np.asarray(data, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError("stretch 'histeq' requires finite data.")
        return HistEqStretch(values)

    if scale is None:
        if stretch == 'power':
            raise ValueError("stretch 'power' requires scale (the exponent).")
        return _SCALED_STRETCHES[stretch]()

    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'scale must be finite and > 0, got {scale}.')
    return _SCALED_STRETCHES[stretch](a=scale)


def color_norm(
    data: NDArray | Quantity,
    stretch: StretchType | None = None,
    interval: IntervalType | None | _Unset = None,
    vmin: float | None = None,
    vmax: float | None = None,
    *,
    scale: float | None = None,
    vcenter: float | None = None,
    clip: bool = False,
    norm: mcolors.Normalize | None = None,
) -> mcolors.Normalize | None:
    """
    Build a Matplotlib norm for color-mapping `data`.

    The data limits are first computed using :func:`color_interval`,
    a stretch is computed with :func:`color_stretch`, and then combined into an
    :class:`~astropy.visualization.ImageNormalize`. The resulting norm can then
    be used with Matplotlib plotting functions.

    Parameters
    ----------
    data : np.ndarray | Quantity
        Values that will be color-mapped (the image, or `c` for a
        scatter plot). Units are stripped. Masked values are treated
        as NaN.
    stretch : StretchType | None, optional, default=None
        Which stretch to apply. Pass either its name or a ready-made
        :class:`~astropy.visualization.BaseStretch` instance. The following
        are the accepted stretch names, along with how ``scale`` applies to each:

        - ``'linear'``, ``'sqrt'``, ``'squared'``: no parameter.
        - ``'log'``, ``'asinh'``, ``'sinh'``, ``'power'``, ``'powerdist'``:
          ``scale`` is the Astropy parameter ``a``.
        - ``'histeq'``: histogram equalization, derived from ``data``.

        ``None`` uses a ``'linear'`` stretch.
    interval : IntervalType | None | _Unset, optional, default=None
        How to compute the data display limits:

        - `'minmax'` or `'zscale'`.
        - A scalar `p` with `0 < p <= 100`: central percentile interval.
          ``99.5`` uses the 0.25th and 99.75th percentiles.
        - `(low, high)` percentiles, for asymmetric cuts.
        - A `BaseInterval` instance.
        - `None`: compute nothing; only explicit `vmin`/`vmax` are returned.
        - `_UNSET`: use `config.interval`.

    vmin, vmax : float | np.floating | None, optional, default=None
        Explicit limits. Each overrides the interval for that bound.
    scale : float | np.floating | None, optional, default=None
        Stretch parameter. Must be finite and `> 0`. `None` uses the Astropy
        default for ``'log'``, ``'asinh'``, and ``'sinh'``, while ``'power'`` requires
        an explicit value. Not allowed with stretches that take
        no parameter, or with a `BaseStretch` instance.
    vcenter : float | np.floating | None, optional, default=None
        Build a `TwoSlopeNorm` pivoting at this value, for diverging data.
        Only valid with a linear stretch (`None`, `'linear'` or a
        `LinearStretch`) and no `scale`. Must satisfy
        `vmin < vcenter < vmax`.
    clip : bool, optional, default=False
        Controls how pixels outside the normalization limits are displayed..
        If ``False``, they map to the colormap's under/over colors.
        Use ``False`` for images containing NaN: with ``True``,
        :class:`~astropy.visualization.ImageNormalize` may fill
        masked/NaN pixels with the top color instead of the bad
        color. Not applied with `vcenter`.
    norm : Normalize | None, optional, default=None
        A prebuilt Matplotlib norm, returned unchanged. Cannot be
        combined with any other scaling argument.

    Returns
    -------
    Normalize | None
        - ``Normalize(0, 1)`` for boolean ``data``.
        - ``None`` if ``stretch`` is ``None``, ``vcenter`` is ``None`` and no limits
          resolve, which lets Matplotlib autoscale.
        - Otherwise an :class:`~astropy.visualization.ImageNormalize`
          (or :class:`matplotlib.colors.TwoSlopeNorm` with ``vcenter``).

    Raises
    ------
    TypeError
        If ``norm`` is not a ``Normalize``.
    ValueError
        If `norm` is combined with another scaling argument, if `scale`
        is given without `stretch`, if `vcenter` is combined with a
        non-linear stretch or `scale` or does not lie strictly between
        the limits, if `data` has no finite values when limits must be
        computed, if the limits are not strictly increasing, or for any
        error raised by `color_interval` or `color_stretch`.
    """
    if norm is not None:
        if not isinstance(norm, mcolors.Normalize):
            raise TypeError(
                f'norm must be a Normalize instance, got {type(norm).__name__}.'
            )
        _raise_if_set(
            "'norm' is given",
            stretch=stretch, interval=interval, vmin=vmin,
            vmax=vmax, scale=scale, vcenter=vcenter,
        )
        return norm

    if isinstance(data, np.ma.MaskedArray) and data.dtype != bool:
        data = data.astype(float).filled(np.nan)
    else:
        data = np.asarray(data)
    if data.dtype == bool:
        return mcolors.Normalize(vmin=0, vmax=1)

    is_linear = (
        stretch is None
        or (isinstance(stretch, str) and stretch == 'linear')
        or isinstance(stretch, LinearStretch)
    )
    if stretch is None and scale is not None:
        raise ValueError('scale requires a stretch.')
    if vcenter is not None and (not is_linear or scale is not None):
        raise ValueError('vcenter is only valid with a linear stretch and no scale.')

    vmin, vmax = color_interval(data, interval, vmin=vmin, vmax=vmax)

    # fallback to matplotlib autoscaling
    if stretch is None and vmin is None and vmax is None:
        return None

    is_histeq = isinstance(stretch, str) and stretch == 'histeq'

    if vmin is None or vmax is None or is_histeq:
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            raise ValueError('Cannot compute limits: data has no finite values.')
        vmin = float(finite.min()) if vmin is None else vmin
        vmax = float(finite.max()) if vmax is None else vmax
    else:
        finite = None

    if vcenter is not None:
        if vmin is not None and vmax is not None and not vmin < vcenter < vmax:
            raise ValueError(
                f'vcenter={vcenter} must lie strictly between '
                f'vmin={vmin} and vmax={vmax}.'
            )
        return mcolors.TwoSlopeNorm(vcenter=float(vcenter), vmin=vmin, vmax=vmax)

    if vmin >= vmax:
        raise ValueError(
            f'Limits must satisfy vmin < vmax, got vmin={vmin}, vmax={vmax}. '
            'Constant data requires explicit limits.'
        )

    stretch_data = None
    if is_histeq:
        assert finite is not None
        stretch_data = finite[(finite >= vmin) & (finite <= vmax)]
        if stretch_data.size == 0:
            raise ValueError(
                "`stretch='histeq'` requires finite data within the limits, "
                f'but none lie in [vmin={vmin}, vmax={vmax}].'
            )

    stretch_obj = color_stretch(
        'linear' if stretch is None else stretch, scale, stretch_data
    )
    return ImageNormalize(vmin=vmin, vmax=vmax, stretch=stretch_obj, clip=clip)
