cutout_2d
=========

.. currentmodule:: visualastro

.. autofunction:: cutout_2d(size=`<Quantity [5., 5.] pix>`)


Overview
--------

Create a cutout of a 2D image while keeping its world coordinates. You choose where
the cutout is centered and how big it is, in pixels or in angles on the sky. The result
is a :class:`~astropy.nddata.Cutout2D` object.


Position
^^^^^^^^

The center can be given in whichever form you have at hand. Pixel positions are
0-based and ordered ``(x, y)``. Sky positions given as quantities are ordered
``(ra, dec)`` and are interpreted in ``frame``, which defaults to ICRS. For other
coordinate systems, such as galactic, pass a ``SkyCoord``. Leaving ``position``
unset centers the cutout on the image center.

.. plot:: ../examples/plotting/images/plot_cutout_2d_position.py
    :include-source: True


Size
^^^^

Passing in a single value produces a square cutout. A tuple is read as ``(ny, nx)``,
with height first. Note that this is the reverse of the ``(x, y)`` order used for
positions. Numbers without units are interpreted as pixels, while angular quantities
are converted using the pixel scale of the image and are rounded to whole pixels.

.. plot:: ../examples/plotting/images/plot_cutout_2d_size.py
    :include-source: True


Edge Handling
^^^^^^^^^^^^^

The ``mode`` argument decides what happens when the cutout extends past the edge of
the image.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``mode``
     - Behavior
   * - ``'trim'`` (default)
     - Keeps only the overlapping pixels, so the result may be smaller than requested.
   * - ``'partial'``
     - Keeps the requested size and fills the outside pixels with ``fill_value``,
       which is NaN by default.
   * - ``'strict'``
     - Raises an error unless the cutout fits entirely inside the image.

A cutout that misses the image completely raises
:class:`~astropy.nddata.NoOverlapError` in every mode.
