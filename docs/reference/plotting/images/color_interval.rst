color_interval
==============

.. currentmodule:: visualastro

.. autofunction:: color_interval


Overview
--------

Compute the display vmin and vmax of an image.

The limits are determined from the finite values of ``data`` using an
``interval``. Non-finite values (NaN, ±inf) are ignored by the built-in
intervals. Explicit ``vmin`` and ``vmax`` override the corresponding bound.

If both ``vmin`` and ``vmax`` are given, ``data`` is not inspected.


Interval Types
^^^^^^^^^^^^^^

The ``interval`` argument accepts the following:

- ``'minmax'``: use the data minimum and maximum.
- ``'zscale'``: use the IRAF zscale algorithm.
- Scalar ``p`` with ``0 < p <= 100``: DS9 style central percentile interval.
  ``99.5`` uses the 0.25th and 99.75th percentiles.
- ``(low, high)``: explicit percentiles, for asymmetric cuts.
- ``BaseInterval`` instance: custom Astropy interval object.
- ``None``: compute nothing. Only explicit ``vmin`` and ``vmax`` are returned.
- ``_UNSET`` (default): use ``config.interval``.


Here we plot all the different types of possible intervals. Note that ``interval=None``
produces the default matplotlib behavior. ``ax.imshow`` was used over ``va.imshow`` to
showcase the effects of ``color_interval`` in isolation.

.. plot:: ../examples/plotting/images/plot_color_interval_types.py
    :include-source: True


Explicit Limits
^^^^^^^^^^^^^^^

``vmin`` and ``vmax`` each override the interval for their own bound only.

- ``vmin`` only: ``vmax`` is computed from ``interval``.
- ``vmax`` only: ``vmin`` is computed from ``interval``.
- Both: returned as-is, ``data`` is not inspected.
- If ``data`` is a ``Quantity``, units are stripped and ``vmin``/``vmax`` are
  interpreted in the unit of ``data``.


.. code-block:: python

    >>> from astropy.io import fits
    >>> import visualastro as va
    >>> from visualastro.core.io import example_fits

    >>> with fits.open(example_fits()) as hdul:
    ...     data = hdul[0].data
    >>> vmin, vmax = 0, 1
    >>> va.color_interval(data, vmin=vmin, vmax=vmax)
    (0.0, 1.0)


Override a single bound. The other bound is computed from ``interval``:

.. code-block:: python

    >>> # vmin only: vmax from interval
    >>> va.color_interval(data, interval='minmax', vmin=0)
    (0.0, 0.1713359)

    >>> # vmax only: vmin from interval
    >>> va.color_interval(data, interval='minmax', vmax=1)
    (0.0002594, 1.0)


If passing in a ``Quantity``, the units are stripped, and limits are interpreted
in the unit of ``data``:

.. code-block:: python

    >>> import astropy.units as u
    >>> data_q = data * u.Jy

    >>> # vmin and vmax are in Jy, not dimensionless
    >>> va.color_interval(data_q, interval='minmax', vmin=0)
    (0.0, 0.171335)
