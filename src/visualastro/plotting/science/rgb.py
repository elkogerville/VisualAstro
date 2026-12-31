"""
Author: Elko Gerville-Reache, Qiushi Chris Tian
Date Created: 2026-12-27
Date Modified: 2026-12-27
Description:
    Module for RGB pretty picture creation.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import astropy.units as u
import matplotlib.axes as maxes
import numpy as np
from astropy.io.fits import HDUList, ImageHDU, PrimaryHDU
from astropy.visualization import (
    BaseInterval,
    LinearStretch,
    ManualInterval,
    make_lupton_rgb,
)
from astropy.visualization import (
    make_rgb as mrgb,
)
from numpy.typing import DTypeLike, NDArray

from visualastro.analysis.image_utils import get_filter_wavelength, get_hdu
from visualastro.core.configuration import _UNSET, _Unset
from visualastro.optional_dependencies._spectralcube import Projection
from visualastro.plotting.core.axes import get_ax
from visualastro.plotting.core.stretch import StretchType, color_stretch

__all__ = ['color_image', 'make_rgb']


ColorImageTypes: TypeAlias = str | Path | HDUList | ImageHDU | PrimaryHDU


def color_image(  # TODO default to axis('off') for color_image() & imshow()?
    *data: ColorImageTypes | Sequence[ColorImageTypes],
    ax: maxes.Axes | None = None,  # TODO implement WCSAxes?
    idx_r: int | _Unset = _UNSET,
    idx_g: int | _Unset = _UNSET,
    idx_b: int | _Unset = _UNSET,
    lupton: bool = True,
    show: bool = True,
    axis_off: bool = True,
    **kwargs
):
    """
    Make and show a color image.

    Pulls relevant cards from FITS header to determine color combination.

    # TODO table of `~astropy.visualization.make_rgb` and
    # `~astropy.visualization.make_lupton_rgb` keywords

    Parameters
    ----------
    data : ColorImageTypes | Sequence[ColorImageTypes]
        The input to get the HDU object from.
    ax : maxes.Axes | None, optional, default=None
        The axes to plot the image on.
    idx_r : int | _Unset, optional, default=_UNSET
        The index of the HDU object to get.
    idx_g : int | _Unset, optional, default=_UNSET
        The index of the HDU object to get.
    idx_b : int | _Unset, optional, default=_UNSET
        The index of the HDU object to get.
    lupton : bool, optional, default=True
        Whether to use `~astropy.visualization.make_lupton_rgb`.
    show : bool, optional, default=True
        Whether to show the image.
    axis_off : bool, optional, default=True
        Whether to turn off the axes.
    **kwargs
        Additional keyword arguments to pass to
        `~astropy.visualization.make_rgb` or
        `~astropy.visualization.make_lupton_rgb`.

    Returns
    -------
    rgb : `~numpy.ndarray`
        The RGB image.

    Raises
    -------
    ValueError
        If `data` has length less than 1,
        if its first element is `None`,
        or if its only element is not a sequence.
    """
    # Check input scenario
    len_data = len(data)
    if len_data < 1 or data[0] is None:  # TODO rewrite
        raise ValueError('Input is empty.')

    # Unpack the single element if it is a sequence
    elif len_data == 1:
        data = data[0]
        if not isinstance(data, (tuple, list)):
            raise ValueError(
                'Input has to be a sequence of paths, files, or arrays. '  # TODO rewrite
                f'Got {type(data).__name__!r}.'
            )
        # TODO elif is a single path/file, check if it's multi-extension

    # Process input after unpacking
    # At the point, `data` is guaranteed to be a tuple or a list
    len_data = len(data)
    if len_data != 3:  # TODO relax to accept [2, N) number of elements
        raise ValueError(f'Input must have 3 elements. Got {len_data}.')
    hdu_list = []
    for d in data:
        hdu_list.append(get_hdu(d))

    # --- Determine RGB channels automatically ---
    if idx_r is _UNSET or idx_g is _UNSET or idx_b is _UNSET:
        # Verify same telescope and instrument
        telescopes = [hdu.header['TELESCOP'] for hdu in hdu_list]
        instruments = [hdu.header['INSTRUME'] for hdu in hdu_list]
        if len(set(telescopes)) != 1 or len(set(instruments)) != 1:
            raise ValueError(
                'Unable to determine RGB channels automatically because '
                'input FITS files do not all come from '
                'the same telescope and instrument. '
                'Try explicitly providing `idx_r`, `idx_g`, `idx_b`.'
            )

        # 1st choice: sort by PHOTPLAM keyword
        sort_key_list = []
        try:
            for hdu in hdu_list:
                photplam = hdu.header['PHOTPLAM']
                if photplam is None:
                    raise KeyError  # TODO other validation? Units?
                sort_key_list.append(photplam)

        # 2nd choice: sort by FILTER keyword
        except KeyError:
            try:
                # 2.1. Try converting to wavelengths
                try:
                    filter_list = [hdu.header['FILTER'] for hdu in hdu_list]
                    wavlength_list = get_filter_wavelength(
                        filter_list, error_mode='every'
                    )
                    sort_key_list = wavlength_list

                # 2.2. Sort str directly (HST and JWST)
                except ValueError:
                    sort_key_list = filter_list
            except Exception:
                raise ValueError(
                    'Unable to sort input data by wavelength because of '
                    'missing or invalid PHOTPLAM and/or FILTER keywords. '
                    'Try explicitly providing `idx_r`, `idx_g`, `idx_b`.'
                )

        # numpy>=2.5 can use descending=True instead of [::-1]
        sorted_idx = np.argsort(sort_key_list)[::-1]
        idx_r, idx_g, idx_b = sorted_idx[0], sorted_idx[1], sorted_idx[2]

    kwargs.update({
        'image_r': hdu_list[idx_r].data,
        'image_g': hdu_list[idx_g].data,
        'image_b': hdu_list[idx_b].data,
    })

    rgb = make_lupton_rgb(**kwargs) if lupton else mrgb(**kwargs)

    if show:
        ax = get_ax(ax)
        ax.imshow(rgb, origin='lower')
        if axis_off:
            ax.axis('off')

    return rgb


def make_rgb(
    image_r: NDArray | u.Quantity | Projection,
    image_g: NDArray | u.Quantity | Projection,
    image_b: NDArray | u.Quantity | Projection,
    interval: (
        BaseInterval | tuple[BaseInterval, BaseInterval, BaseInterval] | None | _Unset
    ) = _UNSET,
    stretch: StretchType = LinearStretch(),
    scale: float | None = None,
    percentile: float = 99.5,
    shared: bool = True,
    boost: tuple[float, float, float] = (1.0, 1.0, 1.0),
    filename: str | Path | None = None,
    output_dtype: DTypeLike = np.uint8,
) -> NDArray:
    """
    Build an RGB image from three aligned 2D maps.

    Each image should be background subtracted and
    reduced for optimal results.

    Parameters
    ----------
    image_r : NDArray | Quantity | Projection
        2D map assigned to the red channel.
    image_g : NDArray | Quantity | Projection
        2D map assigned to the green channel.
    image_b : NDArray | Quantity | Projection
        2D map assigned to the blue channel.
    interval : BaseInterval | tuple | None, optional, default=None
        Display limits. Pass a single interval to apply it to all
        channels, or a tuple of three intervals ordered (R, G, B).
        If ``None``, uses ``ManualInterval(vmin=0, vmax=None)``.
        If ``_UNSET``, each channel is scaled from 0 to the value at
        ``percentile`` of its data, adjusted by ``shared`` and `boost`.
    stretch : StretchType, optional, default=LinearStretch()
        Which stretch to apply. Pass either its name or a ready-made
        :class:`~astropy.visualization.BaseStretch` instance. The following
        are the accepted stretch names, along with how ``scale`` applies to each:

        - ``'linear'``, ``'sqrt'``, ``'squared'``: no parameter.
        - ``'log'``, ``'asinh'``, ``'sinh'``, ``'power'``, ``'powerdist'``:
            ``scale`` is the Astropy parameter ``a``.
        - ``'histeq'``: histogram equalization, derived from ``data``.

    scale : float | np.floating | None, optional, default=None
        Stretch parameter. Must be finite and `> 0`. `None` uses the Astropy
        default for ``'log'``, ``'asinh'``, and ``'sinh'``, while ``'power'`` requires
        an explicit value. Not allowed with stretches that take
        no parameter, or with a ``BaseStretch`` instance.
    percentile : float, optional, default=99.5
        Percentile for the automatic upper limit.
        Used only if ``interval`` is ``None``.
    shared : bool, optional, default=True
        If ``True``, use the largest of the three upper limits for all
        channels. Used only if ``interval`` is None.
    boost : tuple, optional, default=(1.0, 1.0, 1.0)
        Positive per-channel factors (R, G, B); values above 1 brighten.
        Used only if ``interval`` is None.
    filename : str | Path | None, optional, default=None
        Output image path. If None, nothing is saved.
    output_dtype : DTypeLike, optional, default=numpy.uint8
        Data type of the output image.

    Returns
    -------
    NDArray
        RGB image, shape (ny, nx, 3).

    Raises
    ------
    ValueError
        If the inputs are not 2D arrays of identical shape.

    Notes
    -----
    Units are stripped without conversion; inputs must already share
    units. Non-finite values are replaced before stretching: NaN by 0,
    infinities by large finite numbers.
    """
    data = [
        np.asarray(getattr(m, 'value', m), dtype=float)
        for m in (image_r, image_g, image_b)
    ]

    if len({d.shape for d in data}) != 1 or data[0].ndim != 2:
        raise ValueError('Inputs must be 2D with identical shapes.')

    if interval is _UNSET:
        vmax = np.array([np.nanpercentile(d, percentile) for d in data])
        if shared:
            vmax[:] = vmax.max()
        interval = [ManualInterval(0, v / b) for v, b in zip(vmax, boost, strict=True)]
    elif interval is None:
        interval = ManualInterval(vmin=0, vmax=None)

    if isinstance(stretch, str):
        stretch = color_stretch(stretch, scale=scale)

    return mrgb(
        *(np.nan_to_num(d) for d in data),
        interval=interval,
        stretch=stretch,
        filename=filename,
        output_dtype=output_dtype,
    )
