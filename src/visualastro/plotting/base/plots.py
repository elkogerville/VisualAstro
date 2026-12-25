"""
Author: Elko Gerville-Reache
Date Created: 2025-09-22
Date Modified: 2026-11-14
Description:
    General plotting functions.
"""

from collections import namedtuple
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Literal

import astropy.units as u
import matplotlib.axes as maxes
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.ticker import AutoMinorLocator, NullLocator
from matplotlib.typing import ColorType, LineStyleType
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import PathCollection
from numpy.typing import ArrayLike, NDArray

from visualastro.core.configuration import _UNSET, _Unset, config
from visualastro.core.data import get_value, to_list
from visualastro.core.kwargs import (
    _kwarg,
    _param,
    _pop_kwargs,
    _resolve_kwargs,
)
from visualastro.core.sequences import _cycle, match_length
from visualastro.core.stats import normalize as _normalize
from visualastro.core.units import _get_xyplot_units, ensure_common_unit
from visualastro.plotting.core.axes import (
    ax3d_axis_style,
    ax3d_pane_color,
    get_ax,
    get_ax3d,
)
from visualastro.plotting.core.axes.limits import _configure_axes_scaling
from visualastro.plotting.core.colormaps import get_cmap
from visualastro.plotting.core.colors import as_color, get_colors
from visualastro.plotting.core.colors.plots import _resolve_scatter_norm
from visualastro.plotting.core.contour import contour_kde
from visualastro.plotting.core.plot_input import (
    _extract_xyz,
    _hist_props,
    _plot_color_keys,
    _plot_props,
    _resolve_cmap_kwargs,
    _resolve_color_alias,
    _resolve_color_kwargs,
    _resolve_props_kwargs,
    _resolve_xy_plot_inputs,
    _scatter_props,
    _set_prop_cycle_from_kwargs,
)
from visualastro.plotting.core.utils import _get_zorder
from visualastro.plotting.interfaces.plot_utils import (
    _apply_plot_utils,
    _extract_plot_util_kwargs,
)


def plot_density_histogram(X, Y, ax, ax_histx, ax_histy, bins=None,
                           xlog=None, ylog=None, xlog_hist=None,
                           ylog_hist=None, histtype=None,
                           normalize=None, colors=_UNSET, **kwargs):
    """
    Plot a 2D scatter distribution with normalized density histograms.
    This function creates a scatter plot of `X` vs. `Y` along
    with normalizable histograms of `X` and `Y`.

    Parameters
    ----------
    X : ArrayLike | list[ArrayLike]
        The x-axis data or list of data arrays.
    Y : ArrayLike | list[ArrayLike]
        The y-axis data or list of data arrays.
    ax : matplotlib.axes.Axes
        Main axis for the 2D scatter plot.
    ax_histx : matplotlib.axes.Axes
        Axis for the top histogram (x-axis).
    ax_histy : matplotlib.axes.Axes
        Axis for the right histogram (y-axis).
    bins : int | sequence | str | None, optional, default=None
        Histogram bin specification. Passed directly to
        `matplotlib.pyplot.hist`. If None, uses `config.bins`.
        If `bins` is a str, use one of the supported binning strategies
        'auto', 'fd', 'doane', 'scott', 'stone', 'rice', 'sturges', or 'sqrt'.
    xlog : bool | None, optional, default=None
        Whether to use a logarithmic x-axis scale for the scatter plot.
        If None, uses `config.axes.xlog`.
    ylog : bool | None, optional, default=None
        Whether to use a logarithmic y-axis scale for the scatter plot.
        If None, uses `config.axes.ylog`.
    xlog_hist : bool | None, optional, default=None
        Whether to use a logarithmic x-axis scale for the top histogram.
        If None, uses `config.axes.xlog_hist`.
    ylog_hist : bool | None, optional, default=None
        Whether to use a logarithmic y-axis scale for the right histogram.
        If None, uses `config.axes.ylog_hist`.
    histtype : {'bar', 'barstacked', 'step', 'stepfilled'} | None, optional, default=None
        Type of histogram to draw. If None, uses `config.histtype`.
    normalize : bool, optional, default=None
        If True, normalize histograms to a probability density.
        If None, uses `config.normalize_hist`.
    colors : list of colors, str, or None, optional, default=None
        Colors for each dataset. If None, uses the
        default color colorset from `config.default_colorset`.

    **kwargs : dict, optional
        Additional parameters.

        Supported keyword arguments include:

        * `rasterized` : bool, default=`config.rasterized`
            Whether to rasterize plot artists. Rasterization
            converts the artist to a bitmap when saving to
            vector formats (e.g., PDF, SVG), which can
            significantly reduce file size for complex plots.
        * `color`, `c` : list of colors, str, or None, optional, default=None
            aliases for `colors`.
        * `sizes`, `size`, `s` : float or list, optional, default=`config.markersize`
            Marker size(s) for scatter points.
        * `markers`, `marker`, `m` : str or list, optional, default=`config.marker`
            Marker style(s) for scatter points.
        * `alphas`, `alpha`, `a` : float or list, optional, default=`config.alpha`
            Transparency level(s).
        * `edgecolors`, `edgecolor`, `ec` : str or list, optional, default=`config.edgecolor`
            Edge colors for scatter points.
        * `linestyles`, `linestyle`, `ls` : str or list, optional, default=`config.linestyle`
            Line style(s) for histogram edges.
        * `linewidth`, `lw` : float or list, optional, default=`config.linewidth`
            Line width(s) for histogram edges.
        * `zorders`, `zorder` : int or list, optional, default=None
            Z-order(s) for drawing priority.
        * `cmap` : str, optional, default=`config.cmap`
            Colormap name for automatic color assignment.
        * `xlim`, `ylim` : tuple, optional, default=None
            Axis limits for the scatter plot.
        * `labels`, `label`, `l` : list or str, optional, default=None
            Labels for legend entries.
        * `loc` : str, optional, default=`config.legend.loc`
            Legend location.
        * `xlabel`, `ylabel` : str, optional, default=None
            Axis labels for the scatter plot.

    Returns
    -------
    handles : DensityHistogram
        A named tuple containing the created Matplotlib objects:

        * `scatters` : matplotlib.collections.PathCollection or list of PathCollection
            The scatter plot object(s) created on the main axis.
        * `histx` : tuple or list of tuple
            The result(s) from the top histograms, where each tuple is
            `(n, bins, patches)` as returned by `Axes.hist`.
        * `histy` : tuple or list of tuple
            The result(s) from the right-side histograms, with the same format
            as `histx`.

        If only a single dataset is provided, each field contains a single
        object or tuple instead of a list.
    """
    # ---- KWARGS ----
    rasterized = kwargs.get('rasterized', config.rasterized)
    colors = _pop_kwargs(kwargs, 'color', 'c', default=colors)
    # scatter params
    sizes = _pop_kwargs(kwargs, 'size', 's', default=None)
    markers = _pop_kwargs(kwargs, 'marker', 'm', default=None)
    alphas = _pop_kwargs(kwargs, 'alpha', 'a', default=None)
    edgecolors = _pop_kwargs(kwargs, 'edgecolors', 'edgecolor', 'ec', default=None)
    # line params
    linestyles = _pop_kwargs(kwargs, 'linestyles', 'linestyle', 'ls', default=None)
    linewidths = _pop_kwargs(kwargs, 'linewidth', 'lw', default=None)
    zorders = _pop_kwargs(kwargs, 'zorders', 'zorder', default=None)
    cmap = kwargs.get('cmap', config.cmap)
    # figure params
    xlim = kwargs.get('xlim')
    ylim = kwargs.get('ylim')
    # labels
    labels = _pop_kwargs(kwargs, 'labels', 'label', 'l', default=None)
    loc = kwargs.get('loc', config.legend.loc)
    xlabel = kwargs.get('xlabel')
    ylabel = kwargs.get('ylabel')

    # get default config values
    bins = get_config_value(bins, 'bins')
    xlog = get_config_value(xlog, 'xlog')
    ylog = get_config_value(ylog, 'ylog')
    xlog_hist = get_config_value(xlog_hist, 'xlog_hist')
    ylog_hist = get_config_value(ylog_hist, 'ylog_hist')
    histtype = get_config_value(histtype, 'histtype')
    normalize = get_config_value(normalize, 'normalize_hist')
    colors = _resolve_default(colors, config.color)
    sizes = get_config_value(sizes, 'markersize')
    markers = get_config_value(markers, 'marker')
    alphas = get_config_value(alphas, 'alpha')
    edgecolors = get_config_value(edgecolors, 'edgecolor')
    linestyles = get_config_value(linestyles, 'linestyle')
    linewidths = get_config_value(linewidths, 'linewidth')

    X = to_list(X)
    Y = to_list(Y)
    ensure_common_unit(X)
    ensure_common_unit(Y)
    if np.ndim(X) == 1 and np.ndim(Y) >= 2:
        X = [X]
    if np.ndim(Y) == 1 and np.ndim(X) >= 2:
        Y = [Y]

    # configure scales and ticks
    if xlim: ax.set_xlim(xlim)
    if ylim: ax.set_ylim(ylim)
    ax_histx.set_xlim(ax.get_xlim())
    ax_histy.set_ylim(ax.get_ylim())
    if xlog: ax.set_xscale('log')
    if ylog: ax.set_yscale('log')
    if xlog_hist: ax_histx.set_yscale('log')
    if ylog_hist: ax_histy.set_xscale('log')

    ax.minorticks_on()
    # tick parameters for main plot
    ax.tick_params(axis='both', length=2, direction='in', which='both',
                    pad=5, right=True, top=True)
    # tick parameters for top histogram (x-axis)
    ax_histx.tick_params(axis='x', direction='in', which='both',
                            labelbottom=False, bottom=True)
    ax_histx.tick_params(axis='y', direction = 'in', which='both',
                            left=True, right=True, labelleft=True, pad=5)
    ax_histx.yaxis.set_label_position('left')
    # tick parameters for right histogram (y-axis)
    ax_histy.tick_params(axis='y', direction='in', which='both',
                            labelleft=False, left=True)
    ax_histy.tick_params(axis='x', direction = 'in', which='both',
                            bottom=True, top=True, labelbottom=True, pad=5)
    ax_histy.xaxis.set_label_position('bottom')

    # set plot colors
    colors = get_colors(colors, cmap=cmap)

    sizes = sizes if isinstance(sizes, (list, np.ndarray, tuple)) else [sizes]
    markers = markers if isinstance(markers, (list, np.ndarray, tuple)) else [markers]
    alphas = alphas if isinstance(alphas, (list, np.ndarray, tuple)) else [alphas]
    edgecolors = edgecolors if isinstance(edgecolors, (list, np.ndarray, tuple)) else [edgecolors]

    linestyles = linestyles if isinstance(linestyles, (list, np.ndarray, tuple)) else [linestyles]
    linewidths = linewidths if isinstance(linewidths, (list, np.ndarray, tuple)) else [linewidths]
    zorders = zorders if isinstance(zorders, (list, np.ndarray, tuple)) else [zorders]
    labels = labels if isinstance(labels, (list, np.ndarray, tuple)) else [labels]

    scatters = []
    histx = []
    histy = []

    for i in range(len(Y)):
        x = X[i%len(X)]
        y = Y[i%len(Y)]
        color = colors[i%len(colors)]
        size = sizes[i%len(sizes)]
        marker = markers[i%len(markers)]
        alpha = alphas[i%len(alphas)]
        edgecolor = edgecolors[i%len(edgecolors)]
        linestyle = linestyles[i%len(linestyles)]
        linewidth = linewidths[i%len(linewidths)]
        zorder = zorders[i%len(zorders)] if zorders[i%len(zorders)] is not None else i
        label = labels[i] if (labels[i%len(labels)] is not None and i < len(labels)) else None

        sc = ax.scatter(x, y, c=color, s=size, marker=marker,
                        alpha=alpha, edgecolors=edgecolor,
                        label=label, rasterized=rasterized)
        # top histogram (x-axis)
        hx = ax_histx.hist(x, bins=bins, color=color, histtype=histtype,
                           ls=linestyle, lw=linewidth, alpha=alpha,
                           zorder=zorder, density=normalize,
                           rasterized=rasterized)
        # right histogram (y-axis)
        hy = ax_histy.hist(y, bins=bins, orientation='horizontal',
                           color=color, histtype=histtype, ls=linestyle,
                           lw=linewidth, alpha=alpha, zorder=zorder,
                           density=normalize, rasterized=rasterized)

        scatters.append(sc)
        histx.append(hx)
        histy.append(hy)

    if xlog_hist:
        ax_histx.set_ylabel('[Log]', labelpad=10)
    if ylog_hist:
        ax_histy.set_xlabel('[Log]', labelpad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if labels[0] is not None:
        ax.legend(loc=loc)

    # create return obect
    PlotHandles = namedtuple('DensityHistogram', ['scatters', 'histx', 'histy'])
    scatters = scatters[0] if len(scatters) == 1 else scatters
    histx = histx[0] if len(histx) == 1 else histx
    histy = histy[0] if len(histy) == 1 else histy

    return PlotHandles(scatters, histx, histy)


def hist(
    data: u.Quantity | NDArray | Sequence[u.Quantity | NDArray],
    ax: maxes.Axes | None = None,
    bins: int | Sequence[float] | str | _Unset = _UNSET,
    range: tuple[float, float] | None = None,
    density: bool | _Unset = _UNSET,
    weights: ArrayLike | Sequence[ArrayLike] | None = None,
    cumulative: bool | Literal[-1] = False,
    histtype: Literal['bar', 'barstacked', 'step', 'stepfilled'] | _Unset = _UNSET,
    normalize: bool | _Unset = _UNSET,
    align: Literal['left', 'mid', 'right'] = 'mid',
    orientation: Literal['vertical', 'horizontal'] = 'vertical',
    stacked: bool = False,
    color: ColorType | Sequence[ColorType] | _Unset = _UNSET,
    edgecolor: ColorType | Sequence[ColorType] | None = None,
    facecolor: ColorType | Sequence[ColorType] | None = None,
    linestyle: LineStyleType | Sequence[LineStyleType] | None = None,
    linewidth: float | Sequence[float] | None = None,
    hatch: Literal["/", "\\", "|", "-", "+", "x", "o", "O", ".", "*"] | None = None,
    alpha: float | None = None,
    label: str | Sequence[str] | None = None,
    xlog: bool | _Unset = _UNSET,
    ylog: bool | _Unset = _UNSET,
    zorder: float | None = None,
    **kwargs
):
    r"""
    Plot one or more histograms on a given Axes object.

    Parameters
    ----------
    data : u.Quantity | NDArray | Sequence[u.Quantity | NDArray]
        Input data. A single array or a sequence of arrays, one histogram
        per entry.
    ax : matplotlib.axes.Axes | None, optional, default=None
        Target Axes. If `None`, uses `plt.gca()`.
    bins : int | Sequence[float] | str | _Unset, optional, default=_UNSET
        Binning specification, as in `Axes.hist`.

        - `int`: number of equal-width bins over `range`.
        - `Sequence[float]`: bin edges, including the right edge of the last
          bin. Bins may be unequally spaced. All bins are half-open
          `[a, b)` except the last, which is closed `[a, b]`.
        - `str`: strategy of `numpy.histogram_bin_edges` (`'auto'`, `'fd'`,
          `'doane'`, `'scott'`, `'stone'`, `'rice'`, `'sturges'`, `'sqrt'`).
        - If `_UNSET`, uses `config.bins`.

    range : tuple[float, float] | None, optional, default=None
        Lower and upper limits of the bins. Values outside are ignored.
        If `None`, uses `(data.min(), data.max())`. Ignored if `bins` is a
        sequence. Autoscaling uses this range if given.
    density : bool | _Unset, optional, default=_UNSET
        If `True`, normalize to a probability density (area = 1).
        If `_UNSET`, uses `config.normalize_hist`.
    weights : ArrayLike | Sequence[ArrayLike] | None, optional, default=None
        Weights associated with each entry in `x`.

        - If `x` is a single array, `weights` must be an array of the same shape.
        - If `x` is a sequence of arrays, `weights` must be a sequence of arrays
          of the same length, with `weights[i].shape == x[i].shape`.

        With `density=True`, the weights are normalized so that the integral of
        the density is 1.
    cumulative : bool | float, optional, default=False
        Controls whether the histogram is accumulated.

        - If True, each bin gives the count (or weighted sum) of entries in that
          bin and all lower bins. With ``density=True``, the last bin equals 1.
        - If a negative number (e.g. -1), the direction is reversed. With
        ``density=True``, the first bin equals 1.
        - If ``False``, bins are not accumulated.

    histtype : {'bar', 'barstacked', 'step', 'stepfilled'} | _Unset, optional, default=_UNSET
        Histogram type. If `_UNSET`, uses `config.histtype`.
    normalize : bool | _Unset, optional, default=_UNSET
        If ``True``, normalizes each entry in ``data`` by the maximum of the set.
        If ``_UNSET``, uses ``config.normalize_hist``.
    align : {'left', 'mid', 'right'}, optional, default='mid'
        Horizontal alignment of bars relative to bin edges.

        - `'left'`: centered on left edges.
        - `'mid'`: centered between edges.
        - `'right'`: centered on right edges.

    orientation : {'vertical', 'horizontal'}, optional, default='vertical'
        Orientation of the histogram. Uses `matplotlib.axes.Axes.barh` if
        ``'horizontal'``.
    stacked : bool, optional, default=False
        If ``True``, sequence of arrays are stacked ontop of each other.
        If ``False``, sequences of arrays are aranged side by side
        for ``histtype='bar'`` and stacked ontop of each other if
        ``histtype='step'``.
    color : ColorType | Sequence[ColorType] | _Unset, optional, default=_UNSET
        Color(s). A single color applies to all histograms. A sequence is
        matched to the datasets. Aliased by `c` in `kwargs`.
        If `_UNSET`, uses `config.color`.
    edgecolor : ColorType | Sequence[ColorType] | None, optional, default=None
        Edge color(s).
    facecolor : ColorType | Sequence[ColorType] | None, optional, default=None
        Face color(s).
    linestyle : LineStyleType | Sequence[LineStyleType] | None, optional, default=None
        Line style(s) of the patch edges.
    linewidth : float | Sequence[float] | None, optional, default=None
        Edge line width(s).
    hatch : {'/', '\\', '|', '-', '+', 'x', 'o', 'O', '.', '*'} | None, optional, default=None
        Hatch pattern. Repeat characters to increase density.
    alpha : float | None, optional, default=None
        Opacity in [0, 1].
    label : str | Sequence[str] | None, optional, default=None
        Legend label(s), one per dataset.
    xlog, ylog : bool | _Unset, optional, default=_UNSET
        Use logarithmic x and y axes scales. If `_UNSET`, uses
        `config.axes.xlog` and `config.axes.ylog` respectively.
    zorder : float | None, optional, default=None
        Drawing order. Higher values are drawn on top.

    Other Parameters
    ----------------
    c : ColorType, optional
        Alias of `color`. Mutually exclusive with `color`.
    figsize : tuple[float, float], optional, default=config.figsize
        Figure size. Used only if a new figure is created.
    rasterized : bool, optional, default=config.rasterized
        Rasterize the line artists.

    Returns
    -------
    n : NDArray | list[NDArray]
        Histogram values (counts or densities). A list if multiple datasets.
    bins : NDArray
        Bin edges, length `len(n) + 1`.
    patches : BarContainer | list[Polygon] | list[BarContainer | list[Polygon]]
        Artists created by `Axes.hist`. Type depends on `histtype`.

        The return value is the unmodified `(n, bins, patches)` tuple
        returned by `Axes.hist`.
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('bins', bins, config.bins),
            _param('histtype', histtype, config.histtype),
            _param('normalize', normalize, config.normalize_hist),
            _param('color', color, config.color),
            _param('density', density, config.normalize_hist),
            _param('label', label, None),
            _param('xlog', xlog, config.axes.xlog_hist),
            _param('ylog', ylog, config.axes.ylog_hist),
        ],
        additional_kwargs=[
            _kwarg('figsize', config.figsize),
            _kwarg('rasterized', config.rasterized),
        ]
    )
    plot_params = _extract_plot_util_kwargs(kwargs)
    plot_params.limits['recompute_other_axis'] = False

    ax = get_ax(ax, figsize=params.figsize)

    _resolve_color_kwargs(
        kwargs,
        allow_c=False,
        allow_color_sequences=True,
        color=_resolve_color_alias(kwargs, color),
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    _resolve_props_kwargs(
        kwargs,
        defaults=_hist_props(),
        size_target=None,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha
    )
    props = {
        'linestyle': linestyle,
        'linewidth': linewidth,
    }
    kwargs.update({k: v for k, v in props.items() if v is not None})
    _configure_axes_scaling(ax, kwargs, xlog=xlog, ylog=ylog)

    if params.normalize:
        data = _normalize(data)

    if isinstance((col := kwargs.get('color')), list) and isinstance(data, (list, tuple)):
        kwargs['color'] = match_length(col, data)

    artists = ax.hist(
        get_value(data),
        bins=params.bins,
        range=range,
        density=params.density,
        weights=weights,
        cumulative=cumulative,
        histtype=params.histtype,
        align=align,
        orientation=orientation,
        stacked=stacked,
        hatch=hatch,
        label=params.label,
        rasterized=params.rasterized,
        zorder=zorder,
        **kwargs
    )

    _apply_plot_utils(
        plot_params, ax,
        x=data,
        label=label,
        rasterized=params.rasterized,
        **kwargs
    )

    return artists


def plot(
    *data: float | u.Quantity | NDArray | list[float | u.Quantity],
    ax: maxes.Axes | None = None,
    color: ColorType | Sequence[ColorType] | _Unset = _UNSET,
    linestyle: LineStyleType | Sequence[LineStyleType] | _Unset = _UNSET,
    linewidth: float | Sequence[float] | _Unset = _UNSET,
    marker: str | Path | MarkerStyle | Sequence[str | Path | MarkerStyle] | None | _Unset = _UNSET,
    markersize: float | Sequence[float] | _Unset = _UNSET,
    size: float | Sequence[float] | _Unset = _UNSET,
    alpha: float | Sequence[float] | _Unset = _UNSET,
    markeredgecolor: ColorType | Sequence[ColorType] | None = None,
    markeredgewidth: float | Sequence[float] | None = None,
    markerfacecolor: ColorType | Sequence[ColorType] | None = None,
    fillstyle: Literal['full', 'left', 'right', 'bottom', 'top', 'none'] | Sequence[str] = 'full',
    drawstyle: Literal['default', 'steps', 'steps-pre', 'steps-mid', 'steps-post'] | Sequence[str] = 'default',
    label: str | Sequence[str] | None = None,
    normalize: bool | _Unset = _UNSET,
    xlog: bool | _Unset = _UNSET,
    ylog: bool | _Unset = _UNSET,
    zorder: float | list[float] | None = None,
    array_order: Literal['c', 'fortran'] | _Unset = _UNSET,
    **kwargs
) -> list[Line2D]:
    """
    Plot one or more lines with automatic labels and plot utilities.

    Call signatures::

        plot(x, y)    # two 1D sequences
        plot(y)       # 1D sequence or 2D array

    Parameters
    ----------
    *data : float | Quantity | NDArray | list[float | Quantity | NDArray]
        One or two positional inputs. Accepted signatures:

        - `(y)`: scalar or 1D. `x` is generated by matplotlib as
          `np.arange(len(y))`.
        - `(y)`: 2D array.

            - If `xy_indices` is a tuple, split into `(x, y)` using
              `array_order` and `xy_indices`.
            - If `xy_indices` is None, plot `y` with one line per column
              (transposed if `array_order='fortran'`).

        - `(x, y)`: used as given. `y` may be a list of arrays or a 2D
          array to plot multiple lines.

        Unit labels are added to the axes labels if
        ``config.show_unit_label`` is ``True``.
    ax : Axes | None, optional, default=None
        Axes to plot on. If None, resolved by `get_ax`.
    color : ColorType | Sequence[ColorType] | _Unset, optional, default=_UNSET
        Line color(s). If an int, that many colors are generated from
        ``cmap``. Mutually exclusive with `c`. Can also be a ``Sequence`` of colors
        for 2D arrays. If `_UNSET` and `c` is not given, uses `config.color`.
    linestyle : LineStyleType | Sequence[LineStyleType] | _Unset, optional, default=_UNSET
        Line style(s). A sequence is cycled per line.
        If `_UNSET`, uses `config.linestyle`.
    linewidth : float | Sequence[float] | _Unset, optional, default=_UNSET
        Line width(s). A sequence is cycled per line.
        If `_UNSET`, uses `config.linewidth`.
    marker : str | Path | MarkerStyle | Sequence[str | Path | MarkerStyle] | None | _Unset, optional, default=_UNSET
        Marker style(s). A sequence is cycled per line.
        If `_UNSET`, uses `config.plot_marker`.
    markersize : float | Sequence[float] | _Unset, optional, default=_UNSET
        Marker diameter in points. A sequence is cycled per line.
        If `_UNSET`, uses `config.markersize`. Only one of `markersize`
        and `size` can be set.
    size : float | Sequence[float] | _Unset, optional, default=_UNSET
        Marker area in points**2. A sequence is cycled per line.
        If `_UNSET` uses `(config.markersize)**2`. Only one of `size`
        and `markersize` can be set.
    alpha : float | Sequence[float] | _Unset, optional, default=_UNSET
        Line transparency, in [0, 1]. A sequence is cycled per line.
        If `_UNSET`, uses `config.alpha`.
    markeredgecolor : ColorType | Sequence[ColorType] | None, optional, default=None
        Marker edge color(s). A sequence is cycled per line. Accepts the
        keywords `'none'` and `'face'` as elements. If None, uses the property
        cycle or matplotlib defaults.
    markeredgewidth : float | Sequence[float] | None, optional, default=None
        Marker edge width(s) in points. A sequence is cycled per line.
        If None, uses the property cycle or matplotlib defaults.
    markerfacecolor : ColorType | Sequence[ColorType] | None, optional, default=None
        Marker face color(s). A sequence is cycled per line. Accepts the
        keyword `'none'` as an element. If None, uses the property cycle or
        matplotlib defaults.
    fillstyle : str | Sequence[str], optional, default='full'
        Marker fill style(s). A sequence is cycled per line.
        Options: `'full'`, `'left'`, `'right'`, `'bottom'`, `'top'`, `'none'`.
    drawstyle : str | Sequence[str], optional, default='default'
        Line connection style(s). A sequence is cycled per line.
        Options: `'default'`, `'steps'`, `'steps-pre'`, `'steps-mid'`, `'steps-post'`.
    label : str | Sequence[str] | None, optional, default=None
        Legend label(s).
    normalize : bool | _Unset, optional, default=_UNSET
        Normalize each dataset in `y` by its maximum value via `_normalize`
        before plotting. If `_UNSET`, uses `config.normalize_data`.
    xlog, ylog : bool | _Unset, optional, default=_UNSET
        Use logarithmic x and y axes scales. If `_UNSET`, uses
        `config.axes.xlog` and `config.axes.ylog` respectively.
    zorder : float | list[float] | None, optional, default=None
        Drawing order. Lines are drawn from lowest to highest zorder.
        If None, starts at `config.zorder.plot_data` and increments by 1
        for each subsequent line.
    array_order : Literal['c', 'fortran'] | _Unset, optional, default=_UNSET
        Memory order used to interpret multidimensional input.
        If `_UNSET`, uses `config.array_order`.
    **kwargs
        Additional keyword arguments. For a complete list see:

        - `_resolve_xy_plot_inputs`
        - `_extract_plot_util_kwargs`
        - `_resolve_color_kwargs`
        - `_resolve_props_kwargs`
        - `_configure_axes_scaling`
        - `_apply_plot_utils`

    Other Parameters
    ----------------
    c : ColorType, optional
        Alias of `color`. Mutually exclusive with `color`.
    figsize : tuple[float, float], optional, default=config.figsize
        Figure size. Used only if a new figure is created.
    rasterized : bool, optional, default=config.rasterized
        Rasterize the line artists.

    Returns
    -------
    list[Line2D]
        Line artists created by `Axes.plot`, one per plotted line.

    Raises
    ------
    ValueError
        If both `c` and `color` are given.
    TypeError
        If an unsupported keyword argument is passed to a resolver.

    See Also
    --------
    matplotlib.axes.Axes.plot
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('color', color, config.color),
            _param('markeredgecolor', markeredgecolor, config.edgecolor),
            _param('markerfacecolor', markerfacecolor, config.facecolor),
            _param('normalize', normalize, config.normalize_data),
            _param('label', label, None),
            _param('zorder', zorder, config.zorder.plot_data),
        ],
        additional_kwargs=[
            _kwarg('figsize', config.figsize),
            _kwarg('xy_indices', config.xy_indices),
            _kwarg('rasterized', config.rasterized),
        ]
    )

    plot_params = _extract_plot_util_kwargs(kwargs)
    ax = get_ax(ax, figsize=params.figsize)
    args = _resolve_xy_plot_inputs(
        *data,
        kwargs=kwargs,
        order=array_order,
        mode='plot',
    )
    x, y = (None, args[0]) if len(args) == 1 else args

    _resolve_color_kwargs(
        kwargs,
        allow_c=False,
        allow_color_sequences=True,
        color=_resolve_color_alias(kwargs, color),
        color_keys=_plot_color_keys(),
        markeredgecolor=markeredgecolor,
        markerfacecolor=markerfacecolor,
    )
    _resolve_props_kwargs(
        kwargs,
        defaults=_plot_props(),
        size_target='markersize',
        marker=marker,
        s=size,
        markersize=markersize,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha,
        markeredgewidth=markeredgewidth,
        fillstyle=fillstyle,
        drawstyle=drawstyle,
    )
    _set_prop_cycle_from_kwargs(ax, kwargs)
    _configure_axes_scaling(ax, kwargs, xlog=xlog, ylog=ylog)

    if params.normalize:
        y = _normalize(y)

    mpl_args = (get_value(y),) if x is None else (get_value(x), get_value(y))
    lines = ax.plot(
        *mpl_args,
        label=params.label,
        rasterized=params.rasterized,
        zorder=params.zorder,
        **kwargs
    )

    _apply_plot_utils(
        plot_params, ax,
        x=x, y=y,
        img=lines,
        label=params.label,
        rasterized=params.rasterized,
        **kwargs
    )

    return lines


def step(
    *data: float | u.Quantity | NDArray | list[float | u.Quantity],
    ax: maxes.Axes | None = None,
    where: Literal['pre', 'post', 'mid'] = 'pre',
    color: ColorType | Sequence[ColorType] | _Unset = _UNSET,
    linestyle: LineStyleType | Sequence[LineStyleType] | _Unset = _UNSET,
    linewidth: float | Sequence[float] | _Unset = _UNSET,
    marker: str | Path | MarkerStyle | Sequence[str | Path | MarkerStyle] | None | _Unset = _UNSET,
    markersize: float | Sequence[float] | _Unset = _UNSET,
    size: float | Sequence[float] | _Unset = _UNSET,
    alpha: float | Sequence[float] | _Unset = _UNSET,
    markeredgecolor: ColorType | Sequence[ColorType] | None = None,
    markeredgewidth: float | Sequence[float] | None = None,
    markerfacecolor: ColorType | Sequence[ColorType] | None = None,
    fillstyle: Literal['full', 'left', 'right', 'bottom', 'top', 'none'] | Sequence[str] = 'full',
    drawstyle: Literal['default', 'steps', 'steps-pre', 'steps-mid', 'steps-post'] | Sequence[str] = 'default',
    label: str | Sequence[str] | None = None,
    normalize: bool | _Unset = _UNSET,
    xlog: bool | _Unset = _UNSET,
    ylog: bool | _Unset = _UNSET,
    zorder: float | list[float] | None = None,
    array_order: Literal['c', 'fortran'] | _Unset = _UNSET,
    **kwargs
):
    """
    Plot one or more stepped lines with automatic labels and plot utilities.

    Most arguments for ``plot`` will work for ``step``.

    Call signatures::

        step(x, y)    # two 1D sequences
        step(y)       # 1D sequence or 2D array

    Parameters
    ----------
    *data : float | Quantity | NDArray | list[float | Quantity | NDArray]
        One or two positional inputs. Accepted signatures:

        - `(y)`: scalar or 1D. `x` is generated by matplotlib as
          `np.arange(len(y))`.
        - `(y)`: 2D array.

            - If `xy_indices` is a tuple, split into `(x, y)` using
              `array_order` and `xy_indices`.
            - If `xy_indices` is None, plot `y` with one line per column
              (transposed if `array_order='fortran'`).

        - `(x, y)`: used as given. `y` may be a list of arrays or a 2D
          array to plot multiple lines.

        Unit labels are added to the axes labels if
        ``config.show_unit_label`` is ``True``.
    ax : Axes | None, optional, default=None
        Axes to plot on. If None, resolved by `get_ax`.
    color : ColorType | Sequence[ColorType] | _Unset, optional, default=_UNSET
        Line color(s). If an int, that many colors are generated from
        ``cmap``. Mutually exclusive with `c`. Can also be a ``Sequence`` of colors
        for 2D arrays. If `_UNSET` and `c` is not given, uses `config.color`.
    linestyle : LineStyleType | Sequence[LineStyleType] | _Unset, optional, default=_UNSET
        Line style(s). A sequence is cycled per line.
        If `_UNSET`, uses `config.linestyle`.
    linewidth : float | Sequence[float] | _Unset, optional, default=_UNSET
        Line width(s). A sequence is cycled per line.
        If `_UNSET`, uses `config.linewidth`.
    marker : str | Path | MarkerStyle | Sequence[str | Path | MarkerStyle] | None | _Unset, optional, default=_UNSET
        Marker style(s). A sequence is cycled per line.
        If `_UNSET`, uses `config.plot_marker`.
    markersize : float | Sequence[float] | _Unset, optional, default=_UNSET
        Marker diameter in points. A sequence is cycled per line.
        If `_UNSET`, uses `config.markersize`. Only one of `markersize`
        and `size` can be set.
    size : float | Sequence[float] | _Unset, optional, default=_UNSET
        Marker area in points**2. A sequence is cycled per line.
        If `_UNSET` uses `(config.markersize)**2`. Only one of `size`
        and `markersize` can be set.
    alpha : float | Sequence[float] | _Unset, optional, default=_UNSET
        Line transparency, in [0, 1]. A sequence is cycled per line.
        If `_UNSET`, uses `config.alpha`.
    markeredgecolor : ColorType | Sequence[ColorType] | None, optional, default=None
        Marker edge color(s). A sequence is cycled per line. Accepts the
        keywords `'none'` and `'face'` as elements. If None, uses the property
        cycle or matplotlib defaults.
    markeredgewidth : float | Sequence[float] | None, optional, default=None
        Marker edge width(s) in points. A sequence is cycled per line.
        If None, uses the property cycle or matplotlib defaults.
    markerfacecolor : ColorType | Sequence[ColorType] | None, optional, default=None
        Marker face color(s). A sequence is cycled per line. Accepts the
        keyword `'none'` as an element. If None, uses the property cycle or
        matplotlib defaults.
    fillstyle : str | Sequence[str], optional, default='full'
        Marker fill style(s). A sequence is cycled per line.
        Options: `'full'`, `'left'`, `'right'`, `'bottom'`, `'top'`, `'none'`.
    drawstyle : str | Sequence[str], optional, default='default'
        Line connection style(s). A sequence is cycled per line.
        Options: `'default'`, `'steps'`, `'steps-pre'`, `'steps-mid'`, `'steps-post'`.
    label : str | Sequence[str] | None, optional, default=None
        Legend label(s).
    normalize : bool | _Unset, optional, default=_UNSET
        Normalize each dataset in `y` by its maximum value via `_normalize`
        before plotting. If `_UNSET`, uses `config.normalize_data`.
    xlog, ylog : bool | _Unset, optional, default=_UNSET
        Use logarithmic x and y axes scales. If `_UNSET`, uses
        `config.axes.xlog` and `config.axes.ylog` respectively.
    zorder : float | list[float] | None, optional, default=None
        Drawing order. Lines are drawn from lowest to highest zorder.
        If None, starts at `config.zorder.plot_data` and increments by 1
        for each subsequent line.
    array_order : Literal['c', 'fortran'] | _Unset, optional, default=_UNSET
        Memory order used to interpret multidimensional input.
        If `_UNSET`, uses `config.array_order`.
    **kwargs
        Additional keyword arguments. For a complete list see:

        - `_resolve_xy_plot_inputs`
        - `_extract_plot_util_kwargs`
        - `_resolve_color_kwargs`
        - `_resolve_props_kwargs`
        - `_configure_axes_scaling`
        - `_apply_plot_utils`

    Other Parameters
    ----------------
    c : ColorType, optional
        Alias of `color`. Mutually exclusive with `color`.
    figsize : tuple[float, float], optional, default=config.figsize
        Figure size. Used only if a new figure is created.
    rasterized : bool, optional, default=config.rasterized
        Rasterize the line artists.

    Returns
    -------
    list[Line2D]
        Line artists created by ``Axes.step``, one per plotted line.

    Raises
    ------
    ValueError
        If both ``c`` and ``color`` are given.
    TypeError
        If an unsupported keyword argument is passed to a resolver.

    See Also
    --------
    matplotlib.axes.Axes.step
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('color', color, config.color),
            _param('markeredgecolor', markeredgecolor, config.edgecolor),
            _param('markerfacecolor', markerfacecolor, config.facecolor),
            _param('normalize', normalize, config.normalize_data),
            _param('label', label, None),
            _param('zorder', zorder, config.zorder.plot_data),
        ],
        additional_kwargs=[
            _kwarg('figsize', config.figsize),
            _kwarg('xy_indices', config.xy_indices),
            _kwarg('rasterized', config.rasterized),
        ]
    )

    plot_params = _extract_plot_util_kwargs(kwargs)
    ax = get_ax(ax, figsize=params.figsize)
    args = _resolve_xy_plot_inputs(
        *data,
        kwargs=kwargs,
        order=array_order,
        mode='plot',
    )
    if len(args) == 1:
        y = np.asarray(args[0])
        x = np.arange(y.shape[0])
    else:
        x, y = args

    _resolve_color_kwargs(
        kwargs,
        allow_c=False,
        allow_color_sequences=True,
        color=_resolve_color_alias(kwargs, color),
        color_keys=_plot_color_keys(),
        markeredgecolor=markeredgecolor,
        markerfacecolor=markerfacecolor,
    )
    _resolve_props_kwargs(
        kwargs,
        defaults=_plot_props(),
        size_target='markersize',
        marker=marker,
        s=size,
        markersize=markersize,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha,
        markeredgewidth=markeredgewidth,
        fillstyle=fillstyle,
        drawstyle=drawstyle,
    )
    _set_prop_cycle_from_kwargs(ax, kwargs)
    _configure_axes_scaling(ax, kwargs, xlog=xlog, ylog=ylog)

    if params.normalize:
        y = _normalize(y)

    lines = ax.step(
        get_value(x), get_value(y),
        where=where,
        label=params.label,
        rasterized=params.rasterized,
        zorder=params.zorder,
        **kwargs
    )

    _apply_plot_utils(
        plot_params, ax,
        x=x, y=y,
        img=lines,
        label=params.label,
        rasterized=params.rasterized,
        **kwargs
    )

    return lines


def scatter(
    *data: float | u.Quantity | NDArray | list[float | u.Quantity],
    ax: maxes.Axes | None = None,
    color: ColorType | None | _Unset = _UNSET,
    c: ColorType | NDArray | u.Quantity | None = None,
    marker: MarkerStyle | None | _Unset = _UNSET,
    size: float | ArrayLike | None | _Unset = _UNSET,
    markersize: float | ArrayLike | None | _Unset = _UNSET,
    alpha: float | ArrayLike | None | _Unset = _UNSET,
    edgecolor: Literal['face', 'none'] | ColorType | list[ColorType] | None | _Unset = _UNSET,
    facecolor: Literal['none'] | ColorType | list[ColorType] | None | _Unset = _UNSET,
    label: str | None = None,
    normalize: bool | _Unset = _UNSET,
    xlog: bool | _Unset = _UNSET,
    ylog: bool | _Unset = _UNSET,
    zorder: float | list[float] | _Unset = _UNSET,
    array_order: Literal['c', 'fortran'] | _Unset = _UNSET,
    **kwargs
) -> PathCollection:
    """
    Scatter plot with automatic labels and plot utilities.

    Call signatures::

        scatter(x, y)   # two 1D sequences or two floats
        scatter(y)      # singular float, 1D sequence, or 2D array

    Parameters
    ----------
    *data : float | Quantity | NDArray | list[float | Quantity]
        One or two positional inputs. Accepted signatures:

        - `(y)`: scalar or 1D. `x` is `np.arange(len(y))`.
        - `(y)`: 2D array. Split into `(x, y)` via `array_order` and
          `xy_indices`.
        - `(x, y)`: used as given.

        `y` must be 1D after splitting. Unit labels are added to the axes
        labels if `config.show_unit_label` is `True`.
    ax : Axes | None, optional, default=None
        Axes to plot on. If None, resolved by `get_ax`.
    color : ColorType | None | _Unset, optional, default=_UNSET
        Marker color. Mutually exclusive with `c`.
        If `_UNSET` or None and `c` is not given, uses `config.color`.
    c : ColorType | NDArray | Quantity | None, optional, default=None
        Marker color or values to be color-mapped. Mutually exclusive
        with `color`. Any units found are displayed on the colorbar
        if `config.colorbar.label` is `True`. Enables the colormap and
        normalization keyword arguments (see `**kwargs`).
    marker : MarkerStyle | None | _Unset, optional, default=_UNSET
        Marker style. If `_UNSET`, uses `config.marker`. If None, not passed
        to matplotlib.
    size : float | _Unset, optional, default=_UNSET
        Marker area in points**2. If `_UNSET` uses `(config.markersize)**2`.
        Only one of `size` and `markersize` can be set.
    markersize : float | _Unset, optional, default=_UNSET
        Marker diameter in points. If `_UNSET`, uses `config.markersize`.
        Only one of `markersize` and `size` can be set.
    alpha : float | ArrayLike | None | _Unset, optional, default=_UNSET
        Marker transparency, in [0, 1]. If `_UNSET`, uses `config.alpha`.
        If None, not passed to matplotlib.
    edgecolor : Literal['face', 'none'] | ColorType | list[ColorType] | None | _Unset, optional, default=_UNSET
        Marker edge color. A list gives one color per point.
        If `_UNSET`, uses `config.edgecolor`. If None, not passed to
        matplotlib.
    facecolor : Literal['none'] | ColorType | list[ColorType] | None | _Unset, optional, default=_UNSET
        Marker face color. A list gives one color per point.
        If `_UNSET`, uses `config.facecolor`. If None, not passed to
        matplotlib.
    label : str | None, optional, default=None
        Legend label.
    normalize : bool | _Unset, optional, default=_UNSET
        Normalize `y` via `_normalize` before plotting.
        If `_UNSET`, uses `config.normalize_data`.
    xlog, ylog : bool | _Unset, optional, default=_UNSET
        Use logarithmic x and y axes scales. If `_UNSET`, uses
        `config.axes.xlog` and `config.axes.ylog` respectively.
    zorder : float | list[float] | _Unset, optional, default=_UNSET
        Drawing order. If `_UNSET`, uses `config.zorder.plot_data`.
    array_order : Literal['c', 'fortran'] | _Unset, optional, default=_UNSET
        Memory order used to interpret multidimensional input.
        If `_UNSET`, uses `config.array_order`.
    figsize : tuple[float, float], optional, default=config.figsize
        Figure size. Used only if a new figure is created.
    rasterized : bool, optional, default=config.rasterized
        Rasterize the scatter artist.
    **kwargs
        Additional keyword arguments. `cmap`, `norm` and related arguments
        are only used if `c` is given, otherwise they are discarded.
        For a complete list see:

        - `_resolve_xy_plot_inputs`
        - `_extract_plot_util_kwargs`
        - `_resolve_color_kwargs`
        - `_resolve_cmap_kwargs`
        - `_resolve_props_kwargs`
        - `_configure_axes_scaling`
        - `_apply_plot_utils`

    Returns
    -------
    PathCollection
        The scatter artist.

    Raises
    ------
    ValueError
        If both `c` and `color` are given.
    TypeError
        If an unsupported keyword argument is passed to a resolver.

    See Also
    --------
    matplotlib.axes.Axes.scatter
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('c', c, config.color),
            _param('edgecolor', edgecolor, config.edgecolor),
            _param('facecolor', facecolor, config.facecolor),
            _param('normalize', normalize, config.normalize_data),
            _param('label', label, None),
            _param('zorder', zorder, config.zorder.plot_data),
        ],
        additional_kwargs=[
            _kwarg('figsize', config.figsize),
            _kwarg('xy_indices', config.xy_indices),
            _kwarg('rasterized', config.rasterized),
        ]
    )
    plot_params = _extract_plot_util_kwargs(kwargs)
    ax = get_ax(ax, figsize=params.figsize)
    x, y = _resolve_xy_plot_inputs(
        *data,
        kwargs=kwargs,
        order=array_order,
        mode='scatter',
    )
    xunit, yunit, cunit = _get_xyplot_units(x, y, c)

    _resolve_color_kwargs(
        kwargs,
        allow_c=True,
        color=color, c=c,
        edgecolor=edgecolor,
        facecolor=facecolor
    )
    _resolve_cmap_kwargs(kwargs, active=kwargs.get('c') is not None)
    _resolve_props_kwargs(
        kwargs,
        defaults=_scatter_props(),
        size_target='s',
        s=size,
        markersize=markersize,
        marker=marker,
        alpha=alpha
    )
    _configure_axes_scaling(ax, kwargs, xlog=xlog, ylog=ylog)

    if params.normalize:
        y = _normalize(y)

    artist = ax.scatter(
        get_value(x), get_value(y),
        label=params.label,
        rasterized=params.rasterized,
        zorder=params.zorder,
        **kwargs
    )
    _apply_plot_utils(
        plot_params, ax,
        x=x, y=y,
        img=artist,
        ref_unit=cunit,
        label=params.label,
        rasterized=params.rasterized,
        **kwargs
    )

    return artist


def scatter_polyfit(
    *data: float | u.Quantity | NDArray | list[float | u.Quantity],
    ax: maxes.Axes | None = None,
    deg: int,
    color: ColorType | None | _Unset = _UNSET,
    marker: MarkerStyle | None | _Unset = _UNSET,
    size: float | ArrayLike | None | _Unset = _UNSET,
    alpha: float | ArrayLike | None | _Unset = _UNSET,
    edgecolor: Literal['face', 'none'] | ColorType | list[ColorType] | None | _Unset = _UNSET,
    facecolor: Literal['none'] | ColorType | list[ColorType] | None | _Unset = _UNSET,
    linecolor: ColorType | _Unset = _UNSET,
    linestyle: LineStyleType | _Unset = _UNSET,
    linewidth: float | _Unset = _UNSET,
    linealpha: float | _Unset = _UNSET,
    normalize: bool | _Unset = _UNSET,
    xlog: bool | _Unset = _UNSET,
    ylog: bool | _Unset = _UNSET,
    zorder: float | _Unset = _UNSET,
    array_order: Literal['c', 'fortran'] | _Unset = _UNSET,
    **kwargs
) -> SimpleNamespace:
    """
    Plot scatter data together with a polynomial fit.

    Parameters
    ----------
    *data : float | Quantity | NDArray | list[float | Quantity]
        One or two positional inputs, see `scatter`. `y` must be 1D after
        splitting.
    ax : Axes | None, optional, default=None
        Axes to plot on. If None, resolved by `get_ax` in `scatter`.
    deg : int
        Degree of the polynomial fit.
    color : ColorType | None | _Unset, optional, default=_UNSET
        Marker color. If `_UNSET`, uses `config.color`.
    marker : MarkerStyle | None | _Unset, optional, default=_UNSET
        Marker style. If `_UNSET`, uses `config.marker`.
    size : float | ArrayLike | None | _Unset, optional, default=_UNSET
        Marker size. If `_UNSET`, uses `config.markersize`.
    alpha : float | ArrayLike | None | _Unset, optional, default=_UNSET
        Marker transparency, in [0, 1]. If `_UNSET`, uses `config.alpha`.
    edgecolor : {'face', 'none'} | ColorType | list[ColorType] | None | _Unset, optional, default=_UNSET
        Marker edge color. If `_UNSET`, uses `config.edgecolor`.
    facecolor : {'none'} | ColorType | list[ColorType] | None | _Unset, optional, default=_UNSET
        Marker face color. If `_UNSET`, uses `config.facecolor`.
    linecolor : ColorType | _Unset, optional, default=_UNSET
        Fit line color. If `_UNSET`, uses the first scatter face color,
        or the first edge color if the face color is empty.
    linestyle : LineStyleType | _Unset, optional, default=_UNSET
        Fit line style. If `_UNSET`, uses `config.linestyle`.
    linewidth : float | _Unset, optional, default=_UNSET
        Fit line width. If `_UNSET`, uses `config.linewidth`.
    linealpha : float | _Unset, optional, default=_UNSET
        Fit line transparency, in [0, 1]. If `_UNSET`, uses 1.
    normalize : bool | _Unset, optional, default=_UNSET
        Normalize `y` before plotting and fitting. If `_UNSET`, uses
        `config.normalize_data`.
    xlog, ylog : bool | _Unset, optional, default=_UNSET
        Use logarithmic x and y axes scales. The fit is computed in linear
        space. If `_UNSET`, uses `config.axes.xlog` and `config.axes.ylog`.
    zorder : float | _Unset, optional, default=_UNSET
        Drawing order, shared by the scatter and the fit line. If `_UNSET`,
        uses `config.zorder.plot_data`.
    array_order : {'c', 'fortran'} | _Unset, optional, default=_UNSET
        Memory order used to interpret multidimensional input.
        If `_UNSET`, uses `config.array_order`.
    **kwargs
        Additional keyword arguments forwarded to `scatter`
        (`label`, `c`, `cmap`, `figsize`, `rasterized`, plot utilities).

    Returns
    -------
    SimpleNamespace
        Namespace containing:

        scatter : PathCollection
            Scatter artist.
        line : list[Line2D]
            Fit line artist returned by `Axes.plot`.

    Notes
    -----
    - Non-finite points are excluded from the fit but not from the scatter.
    - The fit is evaluated at the sorted data x values.
    - If `c` is given and `linecolor` is `_UNSET`, the line color is taken
      from the first point and is arbitrary.

    See Also
    --------
    scatter
    numpy.polynomial.Polynomial.fit
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('linecolor', linecolor, _UNSET),
            _param('linestyle', linestyle, config.linestyle),
            _param('linewidth', linewidth, config.linewidth),
            _param('linealpha', linealpha, None),
        ]
    )

    path = scatter(
        *data,
        ax=ax,
        color=color,
        marker=marker,
        size=size,
        alpha=alpha,
        edgecolor=edgecolor,
        facecolor=facecolor,
        normalize=normalize,
        xlog=xlog,
        ylog=ylog,
        zorder=zorder,
        array_order=array_order,
        **kwargs
    )
    ax = path.axes
    if ax is None:
        raise ValueError("`ax` cannot be None!")

    if params.linecolor is _UNSET:
        colors = path.get_facecolors()
        if colors.size == 0:
            colors = path.get_edgecolors()
        line_color = colors[0]
    else:
        line_color = params.linecolor

    x, y = np.asarray(path.get_offsets()).T
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    fn = np.polynomial.Polynomial.fit(x, y, deg=deg)
    x_fit = np.sort(x)

    line = ax.plot(
        x_fit, fn(x_fit),
        color=line_color,
        ls=params.linestyle,
        lw=params.linewidth,
        alpha=params.linealpha,
        zorder=path.get_zorder(),
    )

    return SimpleNamespace(scatter=path, line=line)


def scatter3D(
    *data: float | u.Quantity | NDArray | list[float | u.Quantity | NDArray],
    ax: Axes3D | None = None,
    elev: float | _Unset = _UNSET,
    azim: float | _Unset = _UNSET,
    roll: float | _Unset = _UNSET,
    limits: float | None = None,
    axes_off: bool = False,
    grid_lines: bool = False,
    color: ColorType | list[ColorType] | int | _Unset = _UNSET,
    marker: MarkerStyle | list[MarkerStyle] | _Unset = _UNSET,
    size: float | list[float] | _Unset = _UNSET,
    alpha: float | list[float] | _Unset = _UNSET,
    edgecolor: Literal['face', 'none'] | ColorType | list[ColorType] | _Unset = _UNSET,
    facecolor: Literal['none'] | ColorType | list[ColorType] | _Unset = _UNSET,
    plot_contours: Literal['x', 'y', 'z', 'all'] | list[Literal['x', 'y', 'z']] | None = None,
    array_order: Literal['C', 'c', 'F', 'fortran'] | _Unset = _UNSET,
    index_spec: tuple[int, int, int] | _Unset = _UNSET,
    **kwargs
) -> list[PathCollection]:
    """
    Scatter plot in 3D with support for multiple datasets.

    Supported inputs:

    * Single 2D array with at least 3 columns/rows, or a list of such arrays.
    * Three 1D ArrayLike: `(X, Y, Z)`.
    * Three sequences of 1D ArrayLike: `([x1,x2,], [y1,y2,], [z1,z2,])`.
    * Three scalars: `(x, y, z)`.

    Parameters
    ----------
    *data : NDArray | u.Quantity | Sequence[NDArray | u.Quantity | float] | float
        Input(s) to extract X, Y, Z values from.
        ndarray | Sequence[ndarray] | tuple[ArrayLike, ArrayLike, ArrayLike] | tuple[scalar, scalar, scalar]

        Supported calling conventions:

        * NDArray | Sequence[NDArray]:

            * Each array should be 2D and have at least 3 axes. The extracted
            axes are set by `index_spec`.

        * Three 1D ArrayLike:

            * Three 1D arrays of the same shape.

        * Three Sequences[1D ArrayLike]

            * Three Sequences each containing an ArrayLike to plot.
            Corresponding elements across sequences must share the same shape,
            i.e. `shape(xi) == shape(yi) == shape(zi)`.

    ax : Axes3D | None, optional, default=None
        The 3D axes object on which to draw the scatter plot.
        If `None` uses `plt.gca()`.
    elev, axim, roll : float | _Unset, optional, default=(30,45,0)
        Elevation (rotation around camera x-axis), azimuth (rotation around the z-axis),
        and roll (rotation around the view direction) angles in degrees. If `_UNSET`,
        uses `config.elev`, `config.azim`, and `config.roll` respectively.
    limits : float | None, optional, default=None
        If given, sets symmetric limits for all axes as `[-limits, limits]`.
        If `None`, limits are set individually by `xlim`, `ylim`, and `zlim`.
    axes_off : bool, optional, default=False
        If `True`, hides all axes spines, ticks, and labels.
    grid_lines : bool, optional, default=False
        If `False`, disables gridlines on the 3D plot.
    color : ColorType | list[ColorType] | int | _Unset, optional, default=_UNSET
        Color(s) for scatter markers. If `_UNSET`, uses `config.color`.
    marker : str | list[str] | _Unset, optional, default=_UNSET
        Marker style(s). If `_UNSET`, uses config.marker.
    size : float | list[float] | _Unset, optional, default=_UNSET
        Marker size(s). If `_UNSET`, uses `config.markersize`.
    alpha : float | list[float] | _Unset, optional, default=_UNSET
        Transparency value(s) in [0, 1]. If `_UNSET`, uses `config.alpha`.
    edgecolor : {'face', 'none'} | ColorType | list[ColorType] | _Unset, optional, default=_UNSET
        Edge color of markers.

        * 'face': Match face color
        * 'none': No edge
        * color or sequence: Explicit color(s)

        If not set, uses `config.edgecolor`.

    facecolor : {'none'} | ColorType | list[ColorType] | _Unset, optional, default=_UNSET
        Face color of markers.

        * 'none': Transparent
        * color or sequence: Explicit color(s)

        If not set, uses `config.facecolor`.
    plot_contours : {'x', 'y', 'z', 'all'}, Sequence[{'x', 'y', 'z'}] | None, optional, default=None
        Specifies which contour projections to draw onto the side planes of the 3D axes.
        Each entry indicates the axis *normal* to the projection plane:

        * 'x' : Project onto the **YZ** plane at a fixed X offset.
        * 'y' : Project onto the **XZ** plane at a fixed Y offset.
        * 'z' : Project onto the **XY** plane at a fixed Z offset.
        * 'all' : Equivalent to `['x', 'y', 'z']`.

        If None, no contour projections are drawn. The offsets are set by
        `plot_contour_offset`.
    array_order : {'C', 'c', 'F', 'fortran'} | _Unset, optional, default=_UNSET
        Array order of the input. `'C'` and `'c'` are for (N,2) shaped arrays
        while `'F'` and `'fortran'` are for (2,N) shaped arrays.
    index_spec : tuple[int, int, int], | _Unset, optional, default=_UNSET
        Axis indices `(i_x, i_y, i_z)` identifying X, Y, Z columns/rows
        in the 2D input array. If `_UNSET`, uses `config.index_specification_3D`.
    xlim, ylim, zlim : tuple[float, float], optional, default=None
        Limits for x, y, and z axes as (min, max). Are overridden by `scale`.
        If `None`, limits are controlled by `autoscale`.
    autoscale : bool, optional, default=config.axes.autoscale3d
        If `True`, lets matplotlib scale the axes automatically.
    plot_contour_offset : float | Sequence[float], optional, default=None
        Manual positional offsets for the contour projection planes.
        If a single float is given, the same offset is used for all projections.
        If a sequence is given (e.g., ArrayLike), its length must match
        the number of entries in `plot_contours`, providing one offset per projection
        in the same order. If None, offsets are automatically chosen based
        on current axis limits.
    cmap : Colormap | str, optional, default=config.cmap
        Colormap used to generate colors if `color` is an int.
    rasterized : bool, optional, default=config.rasterized
        If `True`, rasterize artists when saving to vector formats.
    xlabel, ylabel, zlabel : str | None, optional, default=None
        Label for x, y, and z axes.
    minor_ticks : bool, optional, default=False
        If `True`, sets minor ticks for all axes.

    Returns
    -------
    scatter : `matplotlib.collections.Path3DCollection` or list of them
        The created scatter artist(s). Returns a single object
        if only one dataset is plotted.

    Raises
    ------
    ValueError
        If `X`, `Y`, and `Z` do not have the same number of arrays
        after unit consistency checks.

    Notes
    -----
    - The function cycles through `colors`, `sizes`, `markers`,
      `alphas`, and `edgecolors` if fewer values are given than
      datasets.
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('elev', elev, config.elev),
            _param('azim', azim, config.azim),
            _param('roll', roll, config.roll),
            _param('color', color, config.color),
            _param('marker', marker, config.marker),
            _param('s', size, config.markersize),
            _param('alpha', alpha, config.alpha),
            _param('edgecolor', edgecolor, config.edgecolor),
            _param('facecolor', facecolor, config.facecolor),
            _param('array_order', array_order, config.array_order),
            _param('index_spec', index_spec, config.index_specification_3D),
        ],
        additional_kwargs=[
            _kwarg('autoscale', config.axes.autoscale3d),
            _kwarg('label', None),
            _kwarg('c', None),
            _kwarg('norm', None),
            _kwarg('cmap', config.cmap),
            _kwarg('xlabel', 'X'),
            _kwarg('ylabel', 'Y'),
            _kwarg('zlabel', 'Z'),
            _kwarg('xlim', None),
            _kwarg('ylim', None),
            _kwarg('zlim', None),
            _kwarg('contour_cmap', None),
            _kwarg('contour_method', 'contour'),
            _kwarg('contour_offset', None),
            _kwarg('extend3d', False),
            _kwarg('bad_color', None),
            _kwarg('axis_style', config.ax3d_axis_style),
            _kwarg('pane_color', config.pane_color),
            _kwarg('minor_ticks', False),
            _kwarg('figsize', config.figsize),
            _kwarg('rasterized', config.rasterized),
        ]
    )
    ax = get_ax3d(ax, figsize=params.figsize)
    cmaps = to_list(params.cmap)
    cmaps = [get_cmap(c, bad_color=params.bad_color) for c in cmaps]
    colors = get_colors(params.color, cmap=_cycle(cmaps, 0))

    markers = to_list(params.marker)
    sizes = to_list(params.s)
    alphas = to_list(params.alpha)
    edgecolors = to_list(params.edgecolor)
    facecolors = to_list(params.facecolor)
    labels = to_list(params.label)
    contour_cmaps = to_list(params.contour_cmap)

    plot_data = _extract_xyz(*data, order=params.array_order, index_spec=params.index_spec)
    X, Y, Z = map(list, zip(*plot_data))

    c_list = to_list(params.c) if params.c is not None else None
    if not (len(X) == len(Y) == len(Z)):
        raise ValueError(
            f'`x`, `y`, and `z` must have the same number of arrays '
            f'\n(got {len(X)}, {len(Y)}, and {len(Z)}).'
        )
    if c_list is not None and len(c_list) != len(X):
        raise ValueError(
            'c must have same length as number of inputs to plot! '
            f'got c: {len(c_list)}, X: {len(X)}'
        )

    ensure_common_unit(X + Y + Z)

    norm = _resolve_scatter_norm(c_list, params.norm)

    ax.view_init(elev=params.elev, azim=params.azim, roll=params.roll)

    if limits is not None:
        ax.set_xlim(-limits, limits)
        ax.set_ylim(-limits, limits)
        ax.set_zlim(-limits, limits)
    else:
        if params.xlim: ax.set_xlim(params.xlim)
        if params.ylim: ax.set_ylim(params.ylim)
        if params.zlim: ax.set_zlim(params.zlim)

    ax.set_autoscale_on(params.autoscale)

    scatters = []

    for i in range(len(X)):
        x = get_value(_cycle(X, i))
        y = get_value(_cycle(Y, i))
        z = get_value(_cycle(Z, i))

        color = _cycle(colors, i)
        c = get_value(_cycle(c_list, i)) if c_list is not None else None

        s = _cycle(sizes, i)
        m = _cycle(markers, i)
        a = _cycle(alphas, i)
        ec = _cycle(edgecolors, i)
        fc = _cycle(facecolors, i)
        cmap = _cycle(cmaps, i)
        label = labels[i] if (_cycle(labels, i) is not None and i < len(labels)) else None

        scatter_kwargs = dict(kwargs)
        if c is not None:
            scatter_kwargs.pop('color', None)
            scatter_kwargs['c'] = c
            if cmap is not None:
                scatter_kwargs['cmap'] = cmap
            if norm is not None:
                scatter_kwargs['norm'] = norm
        elif color is not None:
            scatter_kwargs.pop('c', None)
            scatter_kwargs['color'] = color
        else:
            scatter_kwargs.pop('c', None)
            scatter_kwargs.pop('color', None)

        sc = ax.scatter3D(
            x,
            y,
            z,
            s=s,
            marker=m,
            alpha=a,
            edgecolor=ec,
            facecolor=fc,
            label=label,
            rasterized=params.rasterized,
            **scatter_kwargs
        )
        scatters.append(sc)

        if plot_contours is not None:
            ax.set_autoscale_on(False)

            plot_contours = to_list(plot_contours)

            xlims = ax.get_xlim()
            ylims = ax.get_ylim()
            zlims = ax.get_zlim()
            pairs = {
                'x': (y, z, 'x', xlims[0], (ylims, zlims)),
                'y': (x, z, 'y', ylims[1], (xlims, zlims)),
                'z': (x, y, 'z', zlims[0], (xlims, ylims)),
            }
            if plot_contours[0].lower() == 'all':
                plotting_contours = ['x', 'y', 'z']
            else:
                plotting_contours = [c.lower() for c in plot_contours]

            if isinstance(params.contour_offset, (list, tuple, np.ndarray)):
                if len(plotting_contours) != len(params.contour_offset):
                    raise ValueError(
                        'If `plot_contour_offset` is provided, it must have exactly '
                        'one offset per contour direction.'
                    )
            elif isinstance(params.contour_offset, (float, int)):
                params.contour_offset = [params.contour_offset]*len(plotting_contours)

            for j, zdir in enumerate(plotting_contours):
                try:
                    data1, data2, axis_name, offset_val, (lim1, lim2) = pairs[zdir.lower()]
                    offset = offset_val if params.contour_offset is None else params.contour_offset[j]
                except KeyError:
                    raise ValueError(
                        f"Invalid contour projection '{zdir}'. "
                        "Use 'x', 'y', 'z', or 'all'."
                    )

                contour_kde(
                    data1,
                    data2,
                    ax,
                    zdir=axis_name,
                    offset=offset,
                    contour_method=params.contour_method,
                    cmap=(
                        get_cmap(_cycle(contour_cmaps, i)) if
                        _cycle(contour_cmaps, i) is not None else cmap
                    ),
                    zorder=_get_zorder(None, i, config.zorder.contour),
                    extend3d=params.extend3d,
                    xlim=lim1,
                    ylim=lim2,
                )

    if params.axis_style is not None:
        ax3d_axis_style(style=params.axis_style, ax=ax)

    ax.set_xlabel(params.xlabel)
    ax.set_ylabel(params.ylabel)
    ax.set_zlabel(params.zlabel)

    ax3d_pane_color(pane_color=params.pane_color, ax=ax)

    if not grid_lines: ax.grid(False)
    if params.minor_ticks:
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(which='minor', direction='in', length=2, width=0.5)
    else:
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_minor_locator(NullLocator())
    if axes_off: ax.set_axis_off()

    return scatters


def scatter_project(
    *data: float | u.Quantity | NDArray | list[float | u.Quantity | NDArray],
    ax: maxes.Axes | None = None,
    limits: float | tuple[float, float] | None = None,
    zdir: Literal['x', 'y', 'z'] = 'z',
    color: ColorType | list[ColorType] | int | _Unset = _UNSET,
    marker: MarkerStyle | _Unset = _UNSET,
    size: float | list[float] | _Unset = _UNSET,
    alpha: float | list[float] | _Unset = _UNSET,
    edgecolor: Literal['face', 'none'] | ColorType | list[ColorType] | _Unset = _UNSET,
    facecolor: Literal['none'] | ColorType | list[ColorType] | _Unset = _UNSET,
    norm: Literal['global', 'log'] | None = 'global',
    array_order: Literal['C', 'c', 'F', 'fortran'] | _Unset = _UNSET,
    index_spec: tuple[int, int, int] | _Unset = _UNSET,
    **kwargs
) -> PathCollection:
    """
    Project 3D scatter data onto a 2D axis along a specified direction.

    Concatenates multiple populations into a single scatter call, enabling
    global sorting and consistent color normalization across populations.
    Each population can have an independent colormap.

    - Single 2D array with at least 3 columns/rows, or a list of such arrays.
    - Three 1D ArrayLike: `(X, Y, Z)`.
    - Three sequences of 1D ArrayLike: `([x1,x2,], [y1,y2,], [z1,z2,])`.
    - Three scalars: `(x, y, z)`.

    Parameters
    ----------
    *data : NDArray | u.Quantity | Sequence[NDArray | u.Quantity | float] | float
        Input(s) to extract X, Y, Z values from.
        ndarray | Sequence[ndarray] | tuple[ArrayLike, ArrayLike, ArrayLike] | tuple[scalar, scalar, scalar]

        Supported calling conventions:

        - NDArray | Sequence[NDArray]:

            - Each array should be 2D and have at least 3 axes. The extracted
              axes are set by `index_spec`.

        - Three 1D ArrayLike:

            - Three 1D arrays of the same shape.

        - Three Sequences[1D ArrayLike]

            - Three Sequences each containing an ArrayLike to plot.
              Corresponding elements across sequences must share the same shape,
              i.e. `shape(xi) == shape(yi) == shape(zi)`.

    ax : matplotlib.axes.Axes | None, optional, default=None
        The Axes object on which to plot the histogram. If `None`,
        uses `plt.gca()`.
    limits : float | tuple[float, float] | None, optional, default=None
        Set symmetric axis limits. Overrides `xlim` and `ylim`.
        If a single float, sets `xlim=ylim=(-abs(limits), limits)`.
        If a `tuple[float, float]`, sets `xlim=ylim=(limits[0], limits[1])`.
        If `None`, delegates limits to `xlim` and `ylim`.
    zdir : {'x', 'y', 'z'}, optional, default='z'
        Axis to project along. Points are collapsed onto the plane
        perpendicular to `zdir`.
    color : ColorType | list[ColorType | int] | int, optional, default=config.color
        Point color(s) per population. Ignored if `c` is provided.
    marker : MarkerStyle, optional, default=config.marker
        Marker style. `marker` is used for all points.
    size : float | np.ndarray | list[float | np.ndarray], optional, default=config.markersize
        Marker size(s) in points**2. If `np.ndarray`, should contain the same number of points
        as each collection of `data`.
    alpha : float | list[float], optional, default=config.alpha
        Opacity per population, in `[0, 1]`.
    edgecolor : {'face', 'none'} | ColorType | list[ColorType], optional, default=config.edgecolor
        Marker edge color(s).
    facecolor : {'none'} | ColorType | list[ColorType], optional, default=config.facecolor
        Marker face color(s).
    norm : {'global', 'log'} | None, optional, default='global'
        Color normalization strategy applied across all populations.

        - `'global'` -> linear normalization using global min/max across
          all populations, preserving relative density information.
        - `'log'` -> logarithmic normalization using global min/max.
          Recommended for number density data spanning large dynamic ranges.
        - `None` -> per-population linear normalization. Each population's
          colormap is scaled independently; cross-population color comparison
          is not meaningful.

    array_order : {'C', 'c', 'F', 'fortran'}, optional, default=config.array_order
        Memory layout of input arrays used to extract x, y, z columns.
    index_spec : tuple[int, int, int], optional, default=config.index_specification_3D
        Column indices for x, y, z extraction from input arrays.

    Returns
    -------
    scatter : matplotlib.collections.PathCollection
        The scatter plot object returned by `ax.scatter`.

    Notes
    -----
    All populations are concatenated and rendered in a single `ax.scatter`
    call. Render order is controlled by `sort_by_c` and `reverse_sort`:

    - `sort_by_c=True, reverse_sort=False` -> low density rendered first,
      high density on top (recommended for density plots).
    - `sort_by_c=False` -> sort by projected axis coordinate (`zdir`).
    """
    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('color', color, config.color),
            _param('marker', marker, config.marker),
            _param('s', size, config.markersize),
            _param('alpha', alpha, config.alpha),
            _param('edgecolor', edgecolor, config.edgecolor),
            _param('facecolor', facecolor, config.facecolor),
            _param('array_order', array_order, config.array_order),
            _param('index_spec', index_spec, config.index_specification_3D),
        ],
        additional_kwargs=[
            _kwarg('autoscale', config.axes.autoscale),
            _kwarg('label', None),
            _kwarg('c', None),
            _kwarg('cmap', config.cmap),
            _kwarg('bad_color', None),
            _kwarg('rasterized', config.rasterized),
            _kwarg('reverse_sort', False),
            _kwarg('figsize', config.figsize),
            _kwarg('sort_by_c', False),
        ]
    )
    kwargs['limits'] = limits
    plot_params = _extract_plot_util_kwargs(kwargs)

    ax = get_ax(ax, figsize=params.figsize)
    cmaps = to_list(params.cmap)
    cmaps = [get_cmap(c, bad_color=params.bad_color) for c in cmaps]
    colors = get_colors(params.color, cmap=_cycle(cmaps, 0))

    sizes = to_list(params.s)
    alphas = to_list(params.alpha)
    edgecolors = to_list(params.edgecolor)
    facecolors = to_list(params.facecolor)
    labels = to_list(params.label)

    _configure_axes_scaling(ax, kwargs)

    sort_axis = {
        'x': 0,
        'y': 1,
        'z': 2,
    }.get(zdir, 2)
    ax1, ax2 = {
        'x': (1, 2),
        'y': (0, 2),
        'z': (0, 1),
    }.get(zdir, (0, 1))

    plot_data = _extract_xyz(*data, order=params.array_order, index_spec=params.index_spec)
    X, Y, Z = map(list, zip(*plot_data))

    c_list = to_list(params.c) if params.c is not None else None
    if not (len(X) == len(Y) == len(Z)):
        raise ValueError(
            f'`x`, `y`, and `z` must have the same number of arrays '
            f'\n(got {len(X)}, {len(Y)}, and {len(Z)}).'
        )
    if c_list is not None and len(c_list) != len(X):
        raise ValueError(
            'c must have same length as number of inputs to plot! '
            f'got c: {len(c_list)}, X: {len(X)}'
        )

    ensure_common_unit(X + Y + Z)

    xpos = [np.asarray(x) for x in X]
    ypos = [np.asarray(y) for y in Y]
    zpos = [np.asarray(z) for z in Z]

    nrows = [len(x) for x in xpos]
    nsum = sum(nrows)
    pos = np.empty((nsum, 3))
    size_arr = np.empty(nsum)

    c_arrs = [np.asarray(c) for c in c_list] if c_list is not None else None
    c_arr = np.empty((nsum, 4))
    c_arr_1d = np.empty(nsum)

    scatter_norm = _resolve_scatter_norm(c_arrs, norm)

    for i, (x, y, z) in enumerate(zip(xpos, ypos, zpos)):
        start = sum(nrows[:i])
        end = start + nrows[i]

        pos[start:end, 0] = x
        pos[start:end, 1] = y
        pos[start:end, 2] = z

        size_arr[start:end] = _cycle(sizes, i)

        if c_arrs is not None:
            cmap = get_cmap(_cycle(cmaps, i))
            if scatter_norm is not None:
                cvals_normed = scatter_norm(c_arrs[i])
            else:
                per_norm = Normalize(vmin=c_arrs[i].min(), vmax=c_arrs[i].max())
                cvals_normed = per_norm(c_arrs[i])
            c_arr[start:end, 0:4] = cmap(cvals_normed)
            c_arr[start:end, 3] = _cycle(alphas, i)
            c_arr_1d[start:end] = cvals_normed
        else:
            c_arr[start:end, 0:3] = np.asarray(as_color(colors[i], fmt='rgb'))
            c_arr[start:end, 3] = _cycle(alphas, i)

    if params.sort_by_c and c_arrs is not None:
        sorted_indeces = np.argsort(c_arr_1d)
    else:
        sorted_indeces = np.argsort(pos[:, sort_axis])
    if params.reverse_sort:
        sorted_indeces = sorted_indeces[::-1]

    pos_sorted = pos[sorted_indeces]
    c_arr_sorted = c_arr[sorted_indeces]
    size_arr_sorted = size_arr[sorted_indeces]

    _configure_axes_scaling(ax, kwargs)

    scatter = ax.scatter(
        pos_sorted[:, ax1], pos_sorted[:, ax2],
        c=c_arr_sorted,
        s=size_arr_sorted,
        marker=params.marker,
        **kwargs
    )

    _apply_plot_utils(
        plot_params, ax,
        img=scatter,
        x=pos_sorted[:,ax1],
        y=pos_sorted[:,ax2],
    )

    return scatter
