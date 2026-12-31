.. _colorset-guide:

Colorsets
=========

.. currentmodule:: visualastro

VisualAstro provides ``va.colorsets``, an interface for viewing, querying, and
plotting the registered colorsets. See :class:`~visualastro.Colorsets` for the
full API.


Listing Colorsets
-----------------

List the names of all available colorsets:

.. code-block:: python

    >>> import visualastro as va
    >>> va.colorsets.available
    ['visualastro', 'ditto', ..., 'mosaic']

Alias names are listed separately:

.. code-block:: python

    >>> import visualastro as va
    >>> va.colorsets.aliases
    {'va': 'visualastro', 'vb': 'ditto', 'mozaic': 'mosaic'}


Accessing Colorsets
-------------------

Retrieve a colorset with the :meth:`~Colorsets.get` method or with
indexing (``va.colorsets['name']``):

.. code-block:: python

    >>> import visualastro as va
    >>> va.colorsets.get('turbo6')
    ['#35359a', '#4f65ff', '#5bffd9', '#c4ff05', '#ff7d3c', '#ab0449']
    >>> va.colorsets['celestial']
    ['#08E3B2', '#0DB1FF', '#2E7F91', '#6565B5', '#3137A1', '#1F2861', '#A10E4F', '#CF3C4F', '#C76AAE']


Querying Colorsets
------------------

You can refine your search criteria when selecting a colorset with :meth:`~Colorsets.query`.
This allows you to set minimum or maximum bounds to the number of colors with ``min_length``
and ``max_length``, or set an exact length with ``length``. You can further sort by ``'length'``
or ``'name'`` with ``sort_by``.

.. code-block:: python

    # all colorsets with 7 colors
    va.colorsets.query(length=7)

    # colorsets with more than 3 colors but less than 8 sorted by length
    va.colorsets.query(min_length=3, max_length=8, sort_by='length')


Preview a Colorset
------------------

You can plot a sample figure with a colorset using :meth:`~Colorsets.preview`.

.. plot:: ../examples/plotting/colors/plot_colorset_preview.py
    :include-source: True


Plotting Colorsets
------------------

You can also view the colorsets with :meth:`~Colorsets.plot`. This method works just like
:meth:`~Colorsets.query` but plots the colorset instead as a row of colors. If no input is
passed in, all colorsets are plotted.


Setting Minimum and Maximum Lengths
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Plot only the colorsets in the range ``[min_length, max_length]``.


.. plot:: ../examples/plotting/colors/plot_colorset_min_length.py
    :include-source: True


Setting a Set Length
^^^^^^^^^^^^^^^^^^^^


.. plot:: ../examples/plotting/colors/plot_colorset_length.py
    :include-source: True


Setting a Transform
^^^^^^^^^^^^^^^^^^^

You can set one of the supported color transforms to change all the colorsets automatically.
Supported transforms include ``'lighten'``, ``'darken'``, ``'saturate'``, and ``'desaturate'``.
The intensity is controlled by ``factor``.

.. plot:: ../examples/plotting/colors/plot_colorset_transform.py
    :include-source: True


CVD Simulations
^^^^^^^^^^^^^^^

.. warning::

   This requires the optional package ``colorspacious``. See :doc:`installation`.

You can preview a colorset as it appears under altered color vision by
passing ``cvd_type`` as ``'deuteranomaly'``, ``'protanomaly'``,
``'tritanomaly'``, or ``'all'`` (``'d'``, ``'p'``, and ``'t'`` are also
accepted). The ``colorspacious`` package simulates how a viewer with that
color vision type would perceive the colorset. Use ``severity`` to set the
strength of the effect (0 to 100, default 100).

.. plot:: ../examples/plotting/colors/plot_colorset_cvd.py
    :include-source: True


Plotting the DeltaE
^^^^^^^^^^^^^^^^^^^

.. warning::

   This requires the optional package ``colorspacious``. See :doc:`installation`.

You can also check how easy the colors in a set are to tell apart, with and without color vision
deficiency (CVD). Each cell of the matrix is the perceptual distance, or deltaE, between
two colors, so larger values mean the pair is easier to distinguish.

By default you get a 2x2 grid showing normal vision, deuteranomaly, protanomaly and
tritanomaly. Passing a single ``cvd_type`` plots only that condition, while ``None``
plots only normal vision.

.. plot:: ../examples/plotting/colors/plot_colorset_deltaE.py
    :include-source: True


Normalization
*************

With ``normalize=True``, the normal vision matrix is divided by its largest value.
Each CVD matrix instead shows the ratio of the simulated distance to the normal one.
A ratio of 1 means nothing is lost, and values below 1 mean the two colors become
harder to tell apart. The diagonal is left blank.

.. plot:: ../examples/plotting/colors/plot_colorset_deltaE.py
    :include-source: True


Plotting All Colorsets
^^^^^^^^^^^^^^^^^^^^^^

.. plot:: ../examples/plotting/colors/plot_colorset_all.py
    :include-source: True
