color_norm
==========

.. currentmodule:: visualastro

.. autofunction:: color_norm


Overview
--------

Build a Matplotlib norm for color-mapping ``data``. The data limits
are first computed using :func:`color_interval`, a stretch is applied
using :func:`color_stretch`, and then combined into an
:class:`~astropy.visualization.ImageNormalize`. The resulting norm can then
be used with Matplotlib plotting functions.

Pass the resulting norm to the artist as ``norm=``. Never pass ``vmin`` or ``vmax`` to the
artist alongside it. Here we show a basic log stretch applied to the Eagle Nebula.

.. plot:: ../examples/plotting/images/plot_color_norm_basic.py
    :include-source: True


Stretch and Scale
^^^^^^^^^^^^^^^^^

The ``stretch`` and ``scale`` arguments follow the same conventions as :func:`color_stretch`.
``stretch`` accepts a string identifier or a :class:`~astropy.visualization.BaseStretch` instance.
If ``stretch`` is ``None``, a linear stretch is applied. ``scale`` requires ``stretch`` to be set,
and its meaning depends on the type of stretch:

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


The following figure shows the stretches that do not accept a ``scale``:
``'linear'``, ``'sqrt'``, ``'squared'``, and ``'histeq'``.

.. plot:: ../examples/plotting/images/plot_color_norm_no_scale_stretches.py
    :include-source: True


The following figure shows the stretches controlled by ``scale``: ``'log'``,
``'asinh'``, ``'sinh'``, and ``'power'``.

.. plot:: ../examples/plotting/images/plot_color_norm_scale_stretches.py
    :include-source: True


Often it is desirable to tune ``scale`` to better suit the data being plotted.
We can see in the example below that more features are visible in the Eagle
Nebula when we use a smaller ``scale`` value:

.. plot:: ../examples/plotting/images/plot_color_norm_scale.py
    :include-source: True


Limits
^^^^^^

The normalization limits are resolved by :func:`color_interval`. By default, ``interval`` is ``None``, which
disables the interval computation entirely, and any missing limit then falls back to the finite minimum or
maximum of ``data``. Either bound can also be set directly with ``vmin`` or ``vmax``, which overrides the
interval for that bound only and leaves the other one to be computed with ``interval``.

.. code-block:: python

    >>> import visualastro as va
    >>> import numpy as np
    >>> data = np.random.rand(10,10)
    >>> # interval only
    >>> norm = va.color_norm(data, 'sqrt', interval=99.5)

    >>> # explicit bound, other bound from interval
    >>> norm = va.color_norm(data, 'sqrt', interval='minmax', vmin=0)

    >>> # no interval: missing limits come from finite min/max
    >>> norm = va.color_norm(data, 'sqrt', interval=None, vmin=0)


Histogram Equalization
^^^^^^^^^^^^^^^^^^^^^^

For ``'histeq'``, ``color_norm`` passes only the finite values within the
limits to :func:`color_stretch`. Manual clipping of ``data`` is not needed.

.. code-block:: python

    >>> import numpy as np
    >>> import visualastro as va
    >>> va.color_norm(np.random.rand(10,10), 'histeq', interval='zscale')
    <astropy.visualization.mpl_normalize.ImageNormalize object at 0x...>


Diverging Data
^^^^^^^^^^^^^^

For data with a meaningful midpoint, such as a background-subtracted image or a residual map, ``vcenter``
builds a ``TwoSlopeNorm`` that pivots at the given value. The pivot is pinned to the middle of the colormap
and each side is scaled independently, so a diverging colormap stays centered on ``vcenter`` even when the
data are strongly asymmetric around it, as in the example below. ``vcenter`` is only valid with a linear
stretch (``None``, ``'linear'``, or ``LinearStretch``) and cannot be combined with ``scale``. The limits
must satisfy ``vmin < vcenter < vmax``. ``clip`` is ignored, since ``TwoSlopeNorm`` has no clip option.

.. plot:: ../examples/plotting/images/plot_color_norm_twoslope.py
    :include-source: True


Clipping
^^^^^^^^

The ``clip`` argument controls how pixels outside the normalization limits are displayed.
With ``clip=False`` (default), values below the lower limit and above the upper limit (outliers) are
drawn with the colormap's under and over colors. With ``clip=True``, these values saturate to the two
ends of the colormap, so they are indistinguishable from pixels sitting exactly at the limits.

.. plot:: ../examples/plotting/images/plot_color_norm_clip.py
    :include-source: True

.. warning::

    Use ``clip=False`` for images containing NaN. With ``clip=True``, ``ImageNormalize``
    may fill masked or NaN pixels with the top color instead of the bad color.

.. plot:: ../examples/plotting/images/plot_color_norm_clip_nan.py
    :include-source: True


Special Cases
^^^^^^^^^^^^^

- Boolean ``data`` returns ``Normalize(0, 1)``. All other arguments are ignored.
- Masked ``data`` values are treated as NaN.
- ``Quantity`` ``data`` units are stripped.
- Returns ``None`` (Matplotlib autoscales) only if ``stretch`` is ``None`` and
  no limits resolve.
