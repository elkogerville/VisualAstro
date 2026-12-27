Plotting
========

.. currentmodule:: visualastro

VisualAstro plotting modules.


Axes and Limits
---------------

.. autosummary::
   :nosignatures:

   set_limits

.. toctree::
   :hidden:

   plotting/axes/set_limits


Colors and Colorsets
--------------------

See the :ref:`color guide <color-guide>` and :ref:`colorset guide <colorset-guide>` for usage examples.

.. autosummary::
    :toctree: generated/

    Colors
    Colorsets


Legends
-------

.. autosummary::
   :nosignatures:

   legend

.. toctree::
   :hidden:

   plotting/legends/legend


Images
------

.. autosummary::
   :nosignatures:

   color_image
   color_interval
   color_stretch
   color_norm

.. toctree::
   :hidden:

   plotting/images/color_image
   plotting/images/color_interval
   plotting/images/color_stretch
   plotting/images/color_norm
   plotting/images/make_rgb


.. _plotting-spectra:

Spectra
-------
**Plotting functions:**

.. include:: plotting/spectra/_plot_summary.rst.inc

**Line annotations:**

.. include:: plotting/spectra/_labels_summary.rst.inc

.. toctree::
   :hidden:
   :glob:

   plotting/spectra/*
