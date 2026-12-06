"""
Author: Elko Gerville-Reache
Date Created: 2025-09-22
Date Modified: 2026-10-06
Description:
    Functions for I/O operations within VisualAstro.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.transforms import Bbox
from numpy.typing import ArrayLike, DTypeLike, NDArray

from visualastro.core.configuration import _UNSET, _resolve_default, _Unset, config
from visualastro.core.data import to_array, to_list
from visualastro.core.kwargs import _kwarg, _param, _resolve_kwargs
from visualastro.core.units import get_units
from visualastro.optional_dependencies._specutils import Spectrum
from visualastro.optional_dependencies._tqdm import tqdm
from visualastro.optional_dependencies.register import (
    _offer_dependency,
    _require_dependency,
)

__all__ = [
    'get_sci_from_hdul',
    'get_errors',
    'write_arrays_2_file',
    'write_cube_2_fits',
    'save_array',
    'save_quantity',
    'load_quantity',
    'imread',
    'savefig',
]


def get_sci_from_hdul(
    hdul: fits.HDUList,
) -> tuple[NDArray, list[fits.Header]]:

    sci = [h for h in hdul if h.name == 'SCI' or h.name == 'DATA'] # type: ignore

    if len(sci) == 0:
        raise ValueError('No SCI HDUs found')

    data = np.stack([h.data for h in sci], axis=0) # type: ignore

    headers = [h.header for h in sci] # type: ignore

    return data, headers


def get_errors(
    hdul: fits.HDUList,
    dtype: DTypeLike | str | None = None,
    transpose: bool = False
) -> u.Quantity | NDArray | None:
    """
    Return the error array from an HDUList, falling back to square root
    of variance if needed. If a unit is found from the header, return
    the error array as a Quantity object instead.

    Parameters
    ----------
    hdul : fits.HDUList
        The HDUList object containing FITS extensions to search for errors or variance.
    dtype : np.dtype | str | None, optional, default=None
        The desired NumPy dtype of the returned error array.
        If None, uses `config.default_dtype`.

    Returns
    -------
    errors : u.Quantity | np.ndarray | None
        The error array if found, or None if no suitable extension is present.
    """
    errors: NDArray | None = None
    error_unit = None

    for hdu in hdul[1:]:
        if (
            not isinstance(hdu, (fits.ImageHDU, fits.BinTableHDU, fits.CompImageHDU))
            or hdu.data is None
        ):
            continue

        extname = str(hdu.header.get('EXTNAME', '')).upper()

        if extname in config.hdu.error_extensions:
            dt = _get_dtype(hdu.data, dtype)
            errors = hdu.data.astype(dt, copy=False)

            if hdu.header is not None:
                try:
                    error_unit = u.Unit(str(hdu.header.get('BUNIT')))
                    errors *= error_unit
                except Exception:
                    warnings.warn(
                        'Error extension has invalid BUNIT; returning errors without units.',
                        stacklevel=2
                    )

            break

    # fallback to variance if no explicit errors
    if errors is None:
        for hdu in hdul[1:]:
            if (
                not isinstance(hdu, (fits.ImageHDU, fits.BinTableHDU, fits.CompImageHDU))
                or hdu.data is None
            ):
                continue

            extname = str(hdu.header.get('EXTNAME', '')).upper()

            if extname in config.hdu.variance_extensions:
                dt = _get_dtype(hdu.data, dtype)
                variance = hdu.data.astype(dt, copy=False)

                if hdu.header is not None:
                    try:
                        var_unit = u.Unit(str(hdu.header.get('BUNIT')))
                        errors = np.sqrt(variance * var_unit)
                    except (ValueError, TypeError, KeyError):
                        warnings.warn(
                            f'Variance extension {extname} has invalid or missing BUNIT; '
                            'returning errors without units.',
                            stacklevel=2
                        )
                        errors = np.sqrt(variance)
                break

    if transpose and errors is not None:
        errors = errors.T

    return errors


def write_arrays_2_file(
    arrays: NDArray | u.Quantity | list[NDArray | u.Quantity],
    filename: str,
    headers: list[str] | None = None,
    delimiter: str = r'\t',
    precision: int = 16,
) -> None:
    """
    Save multiple 1D arrays as columns to a text file with optional headers and units.

    Parameters
    ----------
    arrays : NDArray, Quantity, or list of (NDArray or Quantity)
        One or more 1D arrays to be written as columns.
    filename : str
        Output filename.
    headers : list of str, optional
        Column header labels. If fewer headers than arrays are given,
        remaining headers are left blank.
    delimiter : str, optional
        Column delimiter written between values.
    precision : int, optional
        Number of digits in scientific notation for numeric values.

    Notes
    -----
    If arrays contain quantities, their units are written on a second header
    line using the format '[unit]'. Numeric values are written in scientific
    notation.

    Examples
    --------
    >>> import numpy as np
    >>> import astropy.units as u
    >>> distance = np.array([1.23e-5, 4.56e-3, 7.89e2]) * u.m
    >>> time = np.array([9.87e6, 6.54e4, 3.21e-1]) * u.s
    >>> save_arrays_to_file([distance, time], 'data.txt', headers=['Distance', 'Time'])
    """
    arrays = to_list(arrays)

    lengths = [len(a) for a in arrays]
    if len(set(lengths)) != 1:
        raise ValueError(f'All arrays must have the same length. Got lengths: {lengths}')

    n_cols = len(arrays)

    if headers is None:
        headers = [''] * n_cols
    else:
        headers = list(headers) + [''] * (n_cols - len(headers))

    units = get_units(arrays)
    unit_strs = [f'[{u.to_string()}]' if u is not None else '' for u in units]

    data_arrays = [getattr(a, 'value', np.asarray(a)) for a in arrays]

    data = np.column_stack(data_arrays)

    fmt = f'%.{precision}e'
    sample = fmt % data.flat[0]
    col_width = max(len(sample), *(len(h) for h in headers), *(len(u) for u in unit_strs))

    header_line = delimiter.join(h.center(col_width) for h in headers)
    unit_line = delimiter.join(u.center(col_width) for u in unit_strs)

    np.savetxt(
        filename,
        data,
        fmt=f'%{col_width}.{precision}e',
        delimiter=delimiter,
        header=header_line + '\n' + unit_line,
        comments=''
    )


def write_cube_2_fits(cube, filename, overwrite=False):
    """
    Write a 3D data cube to a series of FITS files.

    Parameters
    ----------
    cube : ndarray (N_frames, N, M)
        Data cube containing N_frames images of shape (N, M).
    filename : str
        Base filename (without extension). Each
        output file will be saved as `'{filename}_i.fits'`.
    overwrite : bool, optional, default=False
        If True, existing files with the same name
        will be overwritten.

    Notes
    -----
    Prints a message indicating the number of
    frames and the base filename.
    """
    _offer_dependency('tqdm')
    N_frames, N, M = cube.shape
    print(f'Writing {N_frames} FITS files to {filename}_i.fits')

    for i in tqdm(range(N_frames)):
        output_name = filename + f'_{i}.fits'
        fits.writeto(output_name, cube[i], overwrite=overwrite)


def save_array(
    arr: NDArray,
    filename: str,
    fmt: Literal['dat', 'csv', 'npy', 'txt'] | _Unset = _UNSET
):
    """
    Save a NumPy array to disk.

    Parameters
    ----------
    arr : NDArray
        Array to be saved.
    filename : str
        Output filename. Should include the extension, otherwise
        the array will be saved according to `fmt`.
    fmt : {'dat', 'csv', 'npy', 'txt'} | _Unset, optional, default=_UNSET
        Default output extension. Only used if filename has
        no extension. If None, uses
        `config.save_format`. The format is correctly recognized
        even if the '.' is omitted.

    Raises
    ------
    ValueError :
        If provided `fmt` is invalid.
    """
    VALID_EXTS = {'.dat', '.csv', '.npy', '.txt'}

    savefmt = _resolve_default(fmt, config.save_format)
    savefmt = f".{savefmt.lstrip('.')}"

    if savefmt not in VALID_EXTS:
        raise ValueError(f"Invalid fmt '{savefmt}'. Must be one of {VALID_EXTS}")

    if not isinstance(arr, np.ndarray):
        raise TypeError('arr must be a NumPy ndarray!')

    root, ext = os.path.splitext(filename)
    ext = ext.lower()

    if ext == '':
        filename = root + savefmt

    if ext == '.npy':
        np.save(filename, arr)
    elif ext in {'.txt', '.dat', '.csv'}:
        np.savetxt(filename, arr)
    else:
        raise ValueError(f'Unsupported file extension: {ext}')


def save_quantity(quantity, filename):
    """
    Save an Astropy Quantity to disk.

    Parameters
    ----------
    arr : Quantity
        Array to be saved.
    filename : str
        Output filename with ot without `.npz` extension.

    Raises
    ------
    TypeError :
        If `quantity` is not a astropy.units.Quantity.
    """
    if not isinstance(quantity, u.Quantity):
        raise TypeError('quantity must be an astropy.units.Quantity')

    np.savez(
        filename,
        data=quantity.value,
        unit=str(quantity.unit)
    )


def load_quantity(filename):
    """
    Load a saved quantity array.

    Parameters
    ----------
    filename : str
        Path to quantity array. Should be a `.npz`.

    Returns
    -------
    Quantity : astropy.units.Quantity
        NumPy array with units.
    """
    with np.load(filename) as f:
        return f['data'] * u.Unit(f['unit'].item())


@dataclass
class ImageArray:
    """
    Container to hold non FITS file images (jpgs, pngs, etc)
    readable by `plt.imread`.

    Is used by `visualastro.core.io.imread`

    Attributes
    ----------
    data : np.ndarray
        Image data as returned by `plt.imread`.
    is_rgb : bool
        `True` if `data.ndim=3` and `data.shape` is either
        `(N,M,3)` or `(N,M,4)`.
    """
    data: np.ndarray
    is_rgb: bool = False


def imread(
    filepath: str,
    as_array: bool = False
) -> ImageArray | NDArray:
    """
    Equivalent to `plt.imread`.

    This is the prefered way to read images (pngs, jpgs, etc)
    into VisualAstro. The image is accessible via the `data`
    attribute.

    Rgb and rgba images will have the attribute `is_rgb` set to
    `True` (used by other VisualAstro functions to differentiate
    images from astronomical data).

    Parameters
    ----------
    filepath : str
        Path to the image.
    as_array : bool, optional, default=False
        If `True`, return just the image data as a `np.ndarray`.

    Returns
    -------
    ImageArray :
        Dataclass containing the image. Only if `as_array=False`.
    array : np.ndarray
        Image as a np.ndarray. Only if `as_array=True`.
    """
    img = plt.imread(filepath)
    if as_array:
        return img

    if img.ndim == 3 and img.shape[2] == 3 or img.shape[2] == 4:
        is_rgb = True
    else:
        is_rgb = False

    return ImageArray(img, is_rgb=is_rgb)


def savefig(
    filename: str | None = None,
    *,
    dpi: float | Literal['figure'] | _Unset = _UNSET,
    pdf_compression: int | _Unset = _UNSET,
    transparent: bool = False,
    bbox_inches: str | Bbox | None | _Unset = _UNSET,
    **kwargs
) -> None:
    """
    Saves current figure to disk as a `.eps`, `.pdf`, `.png`,
    or `.svg`, and prompts user for a filename and format.

    Parameters
    ----------
    filename : str | None, optional, default=None
        If `None`, prompts user for a filename and format.
        If `str`, uses `filename` as the filename directly.
    dpi : float | {'figure'} | _Unset, optional, default=_UNSET
        Resolution in dots per inch. If `'figure'`, uses the
        figure dpi. If `_UNSET`, uses `config.savefig.dpi`.
    pdf_compression : int | _Unset, optional, default=_UNSET
        Pdf compression value for matplotlib.rcParams.
        Accepts integers from 0-9, with 0 meaning no
        compression. If `_UNSET`, uses `config.savefig.pdf_compression`.
    transparent : bool, optional, default=False
        If `True`, the Axes patches will all be transparent;
        the Figure patch will also be transparent unless
        `facecolor` and/or `edgecolor` are specified via kwargs.
    bbox_inches : str | Bbox | None | _Unset, default=`_UNSET`
        Bounding box in inches: only the given portion of the
        figure is saved. If `'tight'`, try to figure out the
        tight bbox of the figure. If `_UNSET`, uses
        `config.savefig.bbox_inches`.
    facecolorcolor : {'auto'} | str, optional, default='auto'
        The facecolor of the figure. If `'auto'`,
        use the current figure facecolor.
    edgecolorcolor : {'auto'} | str, default='auto'
        The edgecolor of the figure. If 'auto',
        use the current figure edgecolor.
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('dpi', dpi, config.savefig.dpi),
            _param('pdf_compression', pdf_compression, config.savefig.pdf_compression),
            _param('transparent', transparent, config.savefig.transparent),
            _param('bbox_inches', bbox_inches, config.savefig.bbox_inches),
        ],
        additional_kwargs=[
            _kwarg('facecolor', 'auto'),
            _kwarg('edgecolor', 'auto'),
        ]
    )

    allowed_formats = config.savefig.allowed_formats
    # prompt user for filename, and extract extension
    if filename is None:
        filename = input('Input filename for image (ex: myimage.pdf): ').strip()
    elif not isinstance(filename, str):
        raise TypeError(f'filename must be str or None, got {type(filename).__name__}')

    if not filename:
        raise ValueError('filename cannot be empty')

    basename, *extension = filename.rsplit('.', 1)
    # if extension exists, and is allowed, extract extension from list
    if extension and extension[0].lower() in allowed_formats:
        extension = extension[0]
    # else prompt user to input a valid extension
    else:
        extension = ''
        while extension not in allowed_formats:
            extension = (
                input(f"Please choose a format from ({', '.join(allowed_formats)}): ")
                .strip()
                .lower()
            )
    filename = f'{basename}.{extension}'

    with plt.rc_context(rc={'pdf.compression': int(params.pdf_compression)} if extension == 'pdf' else {}):
        plt.savefig(
            fname=filename,
            format=extension,
            transparent=params.transparent,
            bbox_inches=params.bbox_inches,
            facecolor=params.facecolor,
            edgecolor=params.edgecolor,
            dpi=params.dpi
        )


def _get_dtype(
    data: ArrayLike | u.Quantity,
    dtype=None,
    default_dtype=_UNSET
) -> DTypeLike:
    """
    Returns the dtype from the provided data. Promotes
    integers and unsigned to floats.

    Used internally by VisualAstro data I/O functions.

    Parameters
    ----------
    data : ArrayLike | u.Quantity
        Input array whose dtype will be checked.
        Can be anything convertible to an NDArray
        by `to_array`.
    dtype : data-type, optional, default=None
        If provided, this dtype is returned directly.
        If None, returns `data.dtype` if floating or
        `default_dtype` if integer or unsigned.
    default_dtype : data-type, optional, default=None
        Float type to use if `data` is integer or unsigned.
        If None, uses `config.default_dtype`.

    Returns
    -------
    dtype : np.dtype
        User dtype if given, otherwise the array's float dtype
        or `default_dtype` if array is integer/unsigned.
    """
    default_dtype = _resolve_default(default_dtype, config.default_dtype)

    # return user dtype if passed in
    if dtype is not None:
        return np.dtype(dtype)

    data = to_array(data)
    # by default use data dtype if floating
    # if unsigned or int use default_dtype
    if np.issubdtype(data.dtype, np.floating):
        return np.dtype(data.dtype)
    else:
        return np.dtype(default_dtype)


def example_spectrum() -> Spectrum:
    """
    Load a bundled example FITS file.

    Returns
    -------
    Spectrum
        Object returned by the package reader.
    """
    _require_dependency('specutils')
    return Spectrum.read(_get_data_path('SN1987A_north.fits'))


def example_fits() -> str:
    """Return the path to the VisualAstro example fits file."""
    return _get_data_path('M16_ha.fits')


def _get_data_path(name: str) -> str:
    """
    Return the filesystem path of a bundled data file.

    Parameters
    ----------
    name : str
        Filename inside ``visualastro/data``.

    Returns
    -------
    str
        Absolute path to the packaged file.

    Raises
    ------
    FileNotFoundError
        If ``name`` is not found in the bundled data directory.
    """
    path = files('visualastro') / 'data' / name
    if not path.is_file():
        raise FileNotFoundError(f"No bundled data file named '{name}'.")
    return str(path)
