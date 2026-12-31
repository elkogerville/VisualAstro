color_stretch
=============

.. currentmodule:: visualastro

.. autofunction:: color_stretch


Overview
--------

Build an Astropy visualization stretch from a name and an optional ``scale`` parameter.

A stretch maps normalized intensities on the interval [0, 1] to new values on [0, 1].
Display limits are handled separately by :func:`color_interval`.

If ``stretch`` is already a :class:`~astropy.visualization.BaseStretch` instance, it is returned unchanged.


Stretch Types
^^^^^^^^^^^^^

The stretch argument accepts a string identifier or a :class:`~astropy.visualization.BaseStretch` instance, grouped by how scale is used.

Parameter-free stretches:

- :class:`'linear' <astropy.visualization.LinearStretch>`, :class:`'sqrt' <astropy.visualization.SqrtStretch>`, :class:`'squared' <astropy.visualization.SquaredStretch>`: ``scale`` is ignored.

Stretches parameterized by ``a``:

- :class:`'log' <astropy.visualization.LogStretch>`, :class:`'asinh' <astropy.visualization.AsinhStretch>`, :class:`'sinh' <astropy.visualization.SinhStretch>`, :class:`'power' <astropy.visualization.PowerStretch>`, :class:`'powerdist' <astropy.visualization.PowerDistStretch>`: ``scale`` is passed as the Astropy parameter ``a``.

Data-derived stretch:

- :class:`'histeq' <astropy.visualization.HistEqStretch>`: histogram equalization, derived from ``data``. ``scale`` is ignored.

Custom stretch:

- :class:`~astropy.visualization.BaseStretch` instance: returned unchanged. ``scale`` and ``data`` have no effect.

.. code-block:: python

    >>> import visualastro as va

    >>> # parameter-free stretches
    >>> va.color_stretch('linear')
    <astropy.visualization.stretch.LinearStretch object at 0x...>
    >>> va.color_stretch('sqrt')
    <astropy.visualization.stretch.SqrtStretch object at 0x...>


Scale Parameter
^^^^^^^^^^^^^^^

The ``scale`` argument must be finite and greater than zero. When ``scale`` is ``None``,
the Astropy default is used: ``a=1000`` for ``'log'``, ``a=0.1`` for ``'asinh'``, and ``a=1/3`` for ``'sinh'``.
The ``'power'`` stretch is the exception, as it has no default and requires ``scale``
to be supplied as the exponent. ``scale`` is not accepted for ``'linear'``, ``'sqrt'``,
``'squared'``, or ``'histeq'``, nor when ``stretch`` is a :class:`~astropy.visualization.BaseStretch` instance.


.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``stretch``
     - ``scale``
   * - :class:`'linear' <astropy.visualization.LinearStretch>`, :class:`'sqrt' <astropy.visualization.SqrtStretch>`, :class:`'squared' <astropy.visualization.SquaredStretch>`
     - Not accepted.
   * - :class:`'log' <astropy.visualization.LogStretch>`, :class:`'asinh' <astropy.visualization.AsinhStretch>`, :class:`'sinh' <astropy.visualization.SinhStretch>`, :class:`'power' <astropy.visualization.PowerStretch>`, :class:`'powerdist' <astropy.visualization.PowerDistStretch>`
     - Astropy parameter ``a``.
   * - :class:`'histeq' <astropy.visualization.HistEqStretch>`
     - Not accepted. The mapping is derived from ``data``.
   * - :class:`~astropy.visualization.BaseStretch` instance
     - Not accepted. The instance is used unchanged.


.. code-block:: python

    >>> # Astropy default scaling a
    >>> va.color_stretch('asinh')
    <astropy.visualization.stretch.AsinhStretch object at 0x...>

    >>> # explicit a
    >>> va.color_stretch('asinh', scale=0.05)
    <astropy.visualization.stretch.AsinhStretch object at 0x...>
    >>> va.color_stretch('log', scale=100)
    <astropy.visualization.stretch.LogStretch object at 0x...>

    >>> # exponent
    >>> va.color_stretch('power', scale=2)
    <astropy.visualization.stretch.PowerStretch object at 0x...>


Histogram Equalization
^^^^^^^^^^^^^^^^^^^^^^

The ``'histeq'`` stretch derives its mapping from ``data``, similar to the histogram equalization scale in
`SAOImageDS9 <https://ds9.si.edu/doc/ref/how.html>`__. Colors are distributed based on the frequency of each
data value. ``data`` is required for ``'histeq'`` and ignored for all other stretches. Non-finite values
are dropped before the mapping is computed.


.. code-block:: python

    >>> from astropy.io import fits
    >>> from visualastro.core.io import example_fits

    >>> with fits.open(example_fits()) as hdul:
    ...     data = hdul[0].data

    >>> # all finite values
    >>> va.color_stretch('histeq', data=data)
    <astropy.visualization.stretch.HistEqStretch object at 0x...>

    >>> # only values inside the display limits
    >>> vmin, vmax = va.color_interval(data, interval='zscale')
    >>> clipped = data[(data >= vmin) & (data <= vmax)]
    >>> va.color_stretch('histeq', data=clipped)
    <astropy.visualization.stretch.HistEqStretch object at 0x...>
