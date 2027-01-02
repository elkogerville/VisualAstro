"""
Author: Elko Gerville-Reache
Date Created: 2026-04-10
Date Modified: 2026-10-25
Description:
    Color plotting functions.
"""

from collections.abc import Sequence
from functools import partial
from typing import Literal

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import Colormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.typing import ColorType, LineStyleType

from visualastro.core.configuration import _UNSET, _Unset, config
from visualastro.core.data import as_list, to_list
from visualastro.core.io import savefig as _savefig
from visualastro.core.kwargs import _param, _resolve_kwargs
from visualastro.optional_dependencies._colorspacious import deltaE as cs_deltaE
from visualastro.optional_dependencies.register import _require_dependency
from visualastro.plotting.core.colors.colors import get_colors
from visualastro.plotting.core.colors.definitions import (
    COLORSET_NAMES,
    VISUALASTRO_NAMED_COLORS,
)
from visualastro.plotting.core.colors.transforms import (
    _transform_colors,
    simulate_colorblindness,
)

__all__ = [
    'plot_color_deltaE',
    'plot_colors',
    'plot_colortable',
    'preview_colorset',
]


def plot_colors(
    color: ColorType | int | Sequence[ColorType] | None = None,
    show_color_name: bool = True,
    transform: Literal['lighten', 'darken', 'saturate', 'desaturate'] | None | _Unset = _UNSET,
    factor: float | _Unset = _UNSET,
    cvd_type: Literal['deuteranomaly', 'protanomaly', 'tritanomaly', 'all'] | None = None,
    severity: float = 100.0,
    width: float | int | None = 8,
    savefig: bool = False
) -> None:
    """
    Visualize one or multiple colorsets.

    Parameters
    ----------
    color : ColorType | int | Sequence[ColorType] | None, optional, default=None
        Plot each sequence of colors as a set of colored rectangle patches.
        If `None`, plots each colorset in VisualAstro.
    show_color_name : bool, optional, default=True
        If `True`, also plots the colorset name. Only applicable to VisualAstro
        colorsets (as opposed to a sequence of colors).
    transform : {'lighten', 'darken', 'saturate', 'desaturate'} | None | _Unset, optional, default=_UNSET
        Method to modify the colors. If `None`, colors are unchanged.
        If `_UNSET`, uses `config.color_transform`.
    factor : float | _Unset, optional, default=_UNSET
        Modification strength, see `get_colors`. If `_UNSET`, uses
        `config.color_transform_factor`.
    cvd_type : {'deuteranomaly', 'protanomaly', 'tritanomaly', 'all'} | None, optional, default=None
        Type of colorblindness to simulate. Can be shorthanded to
        `'d'`, `'p'`, `'t'`. If `'all'`, simulates all cvd types.
        If `None`, no colorblindness simulation is applied.
    severity : float, optional, default=100
        Severity of colorblindness. Must be < 100.
    width : float | int | None, optional, default=8
        Width of the colorset plot.
    savefig:
        If `True`, save the figure to disk with `savefig`.
        Opens a prompt to set the file name and extention.

    Examples
    --------
    Display all default VisualAstro color colorsets:
    >>> plot_colors()

    Display the 'astro' colorset as perceived by protanomaly:
    >>> plot_colors('astro', cvd_type='protanomaly')

    Display the 'astro' colorset with all colorblindness simulations:
    >>> plot_colors('astro', cvd_type='all')
    """
    _get_colors = partial(
        get_colors,
        transform=transform,
        factor=factor,
    )
    cvd_types = (
        ['deuteranomaly', 'protanomaly', 'tritanomaly'] if cvd_type == 'all'
        else ([cvd_type] if cvd_type else [])
    )
    if color is None:
        color_names = COLORSET_NAMES + ['random']
        colorsets = [_get_colors(c) for c in color_names]
    else:
        colors = as_list(color)
        if all(c in COLORSET_NAMES for c in colors):
            color_names = colors
            colorsets = [_get_colors(c) for c in colors]
        else:
            colorsets = [_get_colors(color)]
            color_names = ['']*len(colorsets)
    pad = 0.1
    n_rows = len(colorsets) * (1 + len(cvd_types))
    factor = 0.3 if n_rows > 10 else 1
    fig, ax = plt.subplots(figsize=(width, n_rows*factor), layout='constrained')
    ax.axis('off')
    row = 0
    for i, colorset in enumerate(colorsets):
        for j, c in enumerate(colorset):
            ax.add_patch(mpatches.Rectangle((j, -row), 1, 1, color=c, ec='black'))

        if show_color_name and color_names[i] != '':
            ax.text(-pad, -row + 0.5, f'{color_names[i]}', va='center', ha='right')
        row += 1

        # CVD simulations
        for cvd in cvd_types:
            cvd_colors = simulate_colorblindness(colorset, cvd, severity) # type: ignore
            for j, c in enumerate(cvd_colors):
                ax.add_patch(mpatches.Rectangle((j, -row), 1, 1, color=c, ec='black'))
            label = f'({cvd})' if color_names[i] == '' else f'{color_names[i]} ({cvd})'
            ax.text(-pad, -row + 0.5, label, va='center', ha='right', fontsize=9)
            row += 1

    ax.set_xlim(-pad, max(len(get_colors(c)) for c in colorsets) + pad)
    ax.set_ylim(-n_rows + 1 - pad, 1 + pad)
    if savefig:
        _savefig()
    plt.show()


def preview_colorset(
    colors: ColorType | int | Sequence[ColorType] = 'astro_seq',
    ax: Axes | None = None,
    *,
    cmap: Colormap | _Unset = _UNSET,
    linestyle: LineStyleType = 'solid',
    linewidth: float = 2,
    legend: bool = True,
    loc: str = 'bottom center',
    ncols : int = 4,
    **kwargs
) -> list[list[Line2D] | list[PatchCollection]]:
    """
    Plot a sample figure demonstrating a VisualAstro color set.

    Parameters
    ----------
    colors : ColorType | int | Sequence[ColorType | int], optional, default='astro_seq'
        Color set to visualize. Can be either a VisualAstro
        colorset name, a color, an integer, or a sequence of colors.
        If an ``int``, generates a sequence of colors by sampling
        ``cmap``.
    ax : matplotlib.axes.Axes | None, optional, default=None
        The Axes object on which to plot the demo orbits. If `None`,
        uses `plt.gca()`.
    cmap : Colormap | _Unset, optional, default=_UNSET
        Colormap used to generate a sequence of colors if
        ``colors`` is an int. If ``_UNSET`` uses ``config.colors``.
    linestyle : LineStyleType, optional, default='solid'
        Line style of each line.
    linewidth : float, optional, default=2
        Line width of each line.
    legend : bool, optional, default=True
        If `True`, plots the legend.
    loc : str, optional, default='bottom center'
        Legend location.
    ncols : int, optional, default=4
        Number of columns in the legend.
    **kwargs
        Any additional param passed on to :func:`visualastro.get_colors`.

    Returns
    -------
    list[list[Line2D | PatchCollection]]
        Artists returned by the plotting functions, grouped by plot element.
    """
    from visualastro.plotting.core.axes import get_ax, set_title
    from visualastro.plotting.core.legend import legend as _legend

    params = _resolve_kwargs(
        kwargs,
        params=[
            _param('cmap', cmap, config.cmap),
            _param('linewidth', linewidth, 2),
            _param('linestyle', linestyle, 'solid'),
        ]
    )

    ax = get_ax(ax, figsize=(6,6))
    if isinstance(colors, str) and colors in mpl.color_sequences:
        set_title(f'colorset: {colors}', ax=ax)
    colorset = get_colors(colors, cmap=params.cmap, **kwargs)
    N = len(colorset)

    r_p = 1.0
    theta = np.linspace(0, 2 * np.pi, 500)
    e_vals = np.linspace(0.1, 0.99, N)

    with np.errstate(invalid='ignore', divide='ignore'):
        a_vals = [r_p / (1 - e) for e in e_vals]
        r_vals = [a * (1 - e**2) / (1 + e * np.cos(theta)) for (a, e) in zip(a_vals, e_vals)]
    x_vals = [r * np.cos(theta) for r in r_vals]
    y_vals = [r * np.sin(theta) for r in r_vals]

    labels = [f'e={e:.1f}' for e in e_vals]
    labels = labels if legend else [None]*len(x_vals[:N])

    artists = []
    for (x, y, label, col) in zip(x_vals[:N], y_vals[:N], labels, colorset):
        artists.append(ax.plot(
            x, y, label=label, color=col, lw=params.linewidth, ls=params.linestyle)
        )
    artists.append(ax.scatter(0, 0, ec='k', fc='w', s=113, marker='*'))

    ax.set_xlim(-6, 2)
    ax.set_ylim(-4, 4)

    _legend(ax=ax, loc=loc, title='Eccentricity', frameon=True, ncols=ncols)

    return artists


def plot_color_deltaE(
    colorset: ColorType | int | Sequence[ColorType],
    ax: Axes | None = None,
    *,
    cmap: str | Colormap = 'viridis',
    uniform_space: str = 'CIELab',
    cvd_type: Literal['all', 'deuteranomaly', 'protanomaly', 'tritanomaly'] | None = 'all',
    normalize: bool = False,
    wspace: float = 0.4,
    hspace: float = 0.0,
    figsize: tuple[float, float] = (10,10),
):
    """
    Plot pairwise CAM/CIE color-difference (deltaE) matrices for a colorset,
    optionally alongside CVD-simulated deltaE ratios showing distinguishability
    loss under color vision deficiency. The higher the value, the farther apart
    two colors are from each other.

    If `normalize=True`, the cvd ratios compare the color-differences as calculated
    in each colorspace. The higher the value, the more consistent the two color
    differences, i.e. a ratio of 1 means the pair's perceptual distance under CVD
    equals the distance under normal vision (no distinguishability loss). Ratios
    below 1 indicate a loss of distinguishability under the simulated CVD.

    Parameters
    ----------
    colorset : ColorType | int | Sequence[ColorType]
        Colors to compare, or colormap/count reference resolvable via `get_colors`.
    ax : matplotlib.axes.Axes | None, optional, default=None
        Target axes. Ignored if `None`; axes are created via `gridspec` (when
        `cvd_type='all'`) or `plt.subplots` (otherwise). If `cvd_type='all'`,
        `ax` should be an ArrayLike of 4 `Axes`, ie `list[Axes, Axes, Axes, Axes]`.
    cmap : str | matplotlib.colors.Colormap, optional, default='viridis'
        Colormap passed to `imshow` for the deltaE / ratio matrices.
        It is recommended to use perceptually uniform sequential colormaps
        such as `'viridis'`, `'cividis'`, `'plasma'`, `'inferno'`, or `'magma'`.
    uniform_space : str, optional, default='CIELab'
        Perceptual uniform color space passed to `colorspacious.deltaE`.
    cvd_type : {'all', 'deuteranomaly', 'protanomaly', 'tritanomaly'} | None, optional, default='all'
        CVD condition(s) to simulate. `'all'` plots normal deltaE plus all three
        deficiencies in a 2x2 grid. A single condition plots normal deltaE
        alongside that one condition. `None` plots only the normal deltaE matrix.
    normalize : bool, optional, default=False
        If `True`:

        - Normal deltaE matrix is scaled by its own max value (relative distance).
        - CVD matrices show the ratio CVD deltaE / normal deltaE (distinguishability
          retention). A ratio of 1 means the color pair remains equally
          distinguishable under CVD as under normal vision; lower values indicate
          greater loss of distinguishability.

    wspace : float, optional, default=0.4
        Horizontal spacing between subplots, passed to `gridspec`. Only used
        when `cvd_type='all'`.
    hspace : float, optional, default=0.0
        Vertical spacing between subplots, passed to `gridspec`. Only used
        when `cvd_type='all'`.
    figsize : tuple[float, float], optional, default=(10,10)
        Figure size.

    Returns
    -------
    imgs : list[matplotlib.image.AxesImage]
        Image artists, one per plotted matrix.
    """
    _require_dependency('colorspacious')
    from visualastro.plotting.core.axes import gridspec
    from visualastro.plotting.science.wcs_plots import imshow

    colors = np.asarray(get_colors(colorset, fmt='rgb'))

    cvds = [None, 'deuteranomaly', 'protanomaly', 'tritanomaly']

    if ax is None:
        if cvd_type == 'all':
            fig, axs = gridspec(2, 2, figsize=figsize, hspace=hspace, wspace=wspace)
        else:
            fig, axs = plt.subplots(figsize=config.figsize)
            axs = to_list(axs)
    else:
        axs = to_list(ax)

    for axis in axs:
        axis.set_xticks(np.arange(0, len(colors), 1))
        axis.set_yticks(np.arange(0, len(colors), 1))
        for i, c in enumerate(colors):
            axis.get_xticklabels()[i].set_color(c)
            axis.get_yticklabels()[i].set_color(c)

    c1 = colors[:, np.newaxis, :]
    c2 = colors[np.newaxis, :, :]
    deltaE = cs_deltaE(c1, c2, uniform_space=uniform_space)

    label = r'$\Delta E^*$'
    imgs = []

    if cvd_type == 'all' or cvd_type is None:
        deltaE_plot = deltaE / np.nanmax(deltaE) if normalize else deltaE
        label_plot = 'normalized ' + label if normalize else label
        img = imshow(
            deltaE_plot,
            ax=axs[0],
            cmap=cmap,
            vmin=0,
            cbar_width=0.02,
            cbar_label=label_plot,
            norm=None
        )
        imgs.append(img)

    for i, ax in enumerate(axs):
        cvd = cvds[i] if cvd_type == 'all' else cvd_type
        if cvd is None:
            continue

        colors_cvd = np.asarray(get_colors(
            colorset, fmt='rgb', cvd_type=cvd)
        )

        c1_cvd = colors_cvd[:, np.newaxis, :]
        c2_cvd = colors_cvd[np.newaxis, :, :]
        deltaE_cvd = cs_deltaE(c1_cvd, c2_cvd, uniform_space=uniform_space)

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(deltaE > 0, deltaE_cvd / deltaE, np.nan)

        cvd_plot = ratio if normalize else deltaE_cvd
        cvd_label = fr'$\Delta E^*_{{{cvd}}}$'
        cbar_label = cvd_label+r'/'+label if normalize else cvd_label
        vmax = 1 if normalize else None

        img = imshow(
            cvd_plot,
            ax=axs[i],
            cmap=cmap,
            vmax=vmax,
            vmin=0,
            cbar_width=0.02,
            cbar_label=cbar_label,
            norm=None
        )

        imgs.append(img)

    return imgs


# ----------------------------------------------------------------------------
# The following function is adapted from matplotlib:
# https://github.com/matplotlib/matplotlib
#
# License agreement for matplotlib versions 1.3.0 and later
# =========================================================

# 1. This LICENSE AGREEMENT is between the Matplotlib Development Team
# ("MDT"), and the Individual or Organization ("Licensee") accessing and
# otherwise using matplotlib software in source or binary form and its
# associated documentation.

# 2. Subject to the terms and conditions of this License Agreement, MDT
# hereby grants Licensee a nonexclusive, royalty-free, world-wide license
# to reproduce, analyze, test, perform and/or display publicly, prepare
# derivative works, distribute, and otherwise use matplotlib
# alone or in any derivative version, provided, however, that MDT's
# License Agreement and MDT's notice of copyright, i.e., "Copyright (c)
# 2012- Matplotlib Development Team; All Rights Reserved" are retained in
# matplotlib  alone or in any derivative version prepared by
# Licensee.

# 3. In the event Licensee prepares a derivative work that is based on or
# incorporates matplotlib or any part thereof, and wants to
# make the derivative work available to others as provided herein, then
# Licensee hereby agrees to include in any such work a brief summary of
# the changes made to matplotlib .

# 4. MDT is making matplotlib available to Licensee on an "AS
# IS" basis.  MDT MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
# IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, MDT MAKES NO AND
# DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
# FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF MATPLOTLIB
# WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.

# 5. MDT SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF MATPLOTLIB
#  FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR
# LOSS AS A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING
# MATPLOTLIB , OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF
# THE POSSIBILITY THEREOF.

# 6. This License Agreement will automatically terminate upon a material
# breach of its terms and conditions.

# 7. Nothing in this License Agreement shall be deemed to create any
# relationship of agency, partnership, or joint venture between MDT and
# Licensee.  This License Agreement does not grant permission to use MDT
# trademarks or trade name in a trademark sense to endorse or promote
# products or services of Licensee, or any third party.

# 8. By copying, installing or otherwise using matplotlib ,
# Licensee agrees to be bound by the terms and conditions of this License
# Agreement.

# License agreement for matplotlib versions prior to 1.3.0
# ========================================================

# 1. This LICENSE AGREEMENT is between John D. Hunter ("JDH"), and the
# Individual or Organization ("Licensee") accessing and otherwise using
# matplotlib software in source or binary form and its associated
# documentation.

# 2. Subject to the terms and conditions of this License Agreement, JDH
# hereby grants Licensee a nonexclusive, royalty-free, world-wide license
# to reproduce, analyze, test, perform and/or display publicly, prepare
# derivative works, distribute, and otherwise use matplotlib
# alone or in any derivative version, provided, however, that JDH's
# License Agreement and JDH's notice of copyright, i.e., "Copyright (c)
# 2002-2011 John D. Hunter; All Rights Reserved" are retained in
# matplotlib  alone or in any derivative version prepared by
# Licensee.

# 3. In the event Licensee prepares a derivative work that is based on or
# incorporates matplotlib  or any part thereof, and wants to
# make the derivative work available to others as provided herein, then
# Licensee hereby agrees to include in any such work a brief summary of
# the changes made to matplotlib.

# 4. JDH is making matplotlib  available to Licensee on an "AS
# IS" basis.  JDH MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
# IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, JDH MAKES NO AND
# DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
# FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF MATPLOTLIB
# WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.

# 5. JDH SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF MATPLOTLIB
#  FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR
# LOSS AS A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING
# MATPLOTLIB , OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF
# THE POSSIBILITY THEREOF.

# 6. This License Agreement will automatically terminate upon a material
# breach of its terms and conditions.

# 7. Nothing in this License Agreement shall be deemed to create any
# relationship of agency, partnership, or joint venture between JDH and
# Licensee.  This License Agreement does not grant permission to use JDH
# trademarks or trade name in a trademark sense to endorse or promote
# products or services of Licensee, or any third party.

# 8. By copying, installing or otherwise using matplotlib,
# Licensee agrees to be bound by the terms and conditions of this License
# Agreement.
# ----------------------------------------------------------------------------

def plot_colortable(
    colors: dict[str, ColorType] | str | None = None,
    *,
    ncols: int = 4,
    sort_colors: bool = True,
    transform: Literal['lighten', 'darken', 'saturate', 'desaturate'] | None = None,
    factor: int | float = 0.5,
    cvd_type: Literal['deuteranomaly', 'protanomaly', 'tritanomaly'] | None = None,
    severity: float = 100.0,
    savefig: bool = False,
) -> None:
    """
    Plot a grid of colors with their names.

    This function is adapted from a Matplotlib gallery example:
    https://matplotlib.org/stable/gallery/color/named_colors.html

    Copyright (c) 2012-2023 Matplotlib Development Team.
    Licensed under the Matplotlib License (BSD-compatible)
    https://matplotlib.org/stable/users/project/license.html

    Parameters
    ----------
    colors : dict[str, ColorType] | str | None, optional, default=None
        Dictionary containing colors to plot, or one of the following:

        - `'named_colors'` or `None`: VisualAstro and Matplotlib named colors
        - `'mpl'` or `'matplotlib'` or `'mpl_colors'` or `'matplotlib_colors'` or `'css4'`: Matplotlib named colors
        - `'xkcd'` or `'xkcd_colors'`: XKCD named colors
        - `'visualastro'` or `'va'`: VisualAstro named colors
        - `'base'` or `'base_colors'`: Matplotlib base colors
        - `'tableau'` or `'tableau_colors'`: Matplotlib tableau colors
        - `'all'` or `'all_colors'`: All of the above

    ncols : int, optional, default=4
        Number of columns to plot.
    sort_colors : bool, optional, default=True
        If `True`, sort colors by hsv value.
    transform : {'lighten', 'darken', 'saturate', 'desaturate'} | None, optional, default=None
        Transform applied to every color before sorting and CVD simulation.
        If `None`, colors are unchanged.
    factor : int | float, optional, default=0.5
        Transform strength. Ignored if `transform` is `None`.
    cvd_type : {'deuteranomaly', 'protanomaly', 'tritanomaly'} | None, optional, default=None
        CVD type to simulate, applied after `transform`. If `None`,
        no simulation is applied.
    severity : int, optional, default=100
        CVD severity in [0, 100], where 100 is complete color blindness.
        Ignored if `cvd_type` is `None`.
    savefig:
        If `True`, save the figure to disk with `savefig`.
        Opens a prompt to set the file name and extention.
    """
    if isinstance(colors, str) or colors is None:
        colors = str(colors).lower() if isinstance(colors, str) else None
        if colors == 'named_colors' or colors is None:
            colors = mcolors.CSS4_COLORS | VISUALASTRO_NAMED_COLORS
        elif colors in {
            'mpl', 'matplotlib', 'mpl_colors', 'matplotlib_colors', 'css4'
        }:
            colors = mcolors.CSS4_COLORS
        elif colors in {'visualastro', 'va'}:
            colors = VISUALASTRO_NAMED_COLORS
        elif colors in {'base', 'base_colors'}:
            colors = mcolors.BASE_COLORS
        elif colors in {'tableau', 'tableau_colors'}:
            colors = mcolors.TABLEAU_COLORS
        else:
            all_colors = (
                mcolors.CSS4_COLORS |
                mcolors.BASE_COLORS |
                mcolors.TABLEAU_COLORS |
                VISUALASTRO_NAMED_COLORS
            )
            xkcd_stripped = {
                k.replace('xkcd:', ''): v \
                    for k, v in mcolors.XKCD_COLORS.items()
            }
            overlap_stripped_names = all_colors.keys() & xkcd_stripped.keys()
            xkcd_resolved = {
                ('xkcd:' if k in overlap_stripped_names else '') + k: v \
                    for k, v in xkcd_stripped.items()
            }
            if colors in {'xkcd', 'xkcd_colors'}:
                colors = xkcd_resolved
            elif colors in {'all', 'all_colors'}:
                colors = all_colors | xkcd_resolved
            else:
                raise ValueError(
                    "colors must be a dictionary or one of the following: "
                    "'named_colors', 'mpl', 'matplotlib', 'mpl_colors', "
                    "'matplotlib_colors', 'css4', 'visualastro', 'va', "
                    "'base', 'base_colors', 'tableau', 'tableau_colors', "
                    "'xkcd', 'xkcd_colors', 'all', 'all_colors'. "
                    f"Got '{colors}'."
                )

    cell_width = 212
    cell_height = 22
    swatch_width = 48
    margin = 12

    if transform is not None:
        colors = dict(zip(
            colors.keys(),
            _transform_colors(
                list(colors.values()),
                transform=transform,
                factor=factor,
                fmt='hex',
            ),
            strict=True
        ))

    if sort_colors is True:
        names = sorted(
            colors, key=lambda c: tuple(mcolors.rgb_to_hsv(mcolors.to_rgb(colors[c])))
        )
    else:
        names = list(colors)

    if cvd_type is not None:
        facecolors = {
            name:simulate_colorblindness(
                color, cvd_type=cvd_type, severity=severity
            )[0] for name, color in colors.items()
        }
    else:
        facecolors = colors

    n = len(names)
    nrows = np.ceil(n / ncols)

    width = cell_width * ncols + 2 * margin
    height = cell_height * nrows + 2 * margin
    dpi = 72

    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.subplots_adjust(
        margin/width,
        margin/height,
        (width-margin)/width,
        (height-margin)/height
    )

    ax.set_xlim(0, cell_width * ncols)
    ax.set_ylim(cell_height * (nrows-0.5), -cell_height/2.)
    ax.yaxis.set_visible(False)
    ax.xaxis.set_visible(False)
    ax.set_axis_off()

    for i, name in enumerate(names):
        row = i % nrows
        col = i // nrows
        y = row * cell_height

        swatch_start_x = cell_width * col
        text_pos_x = cell_width * col + swatch_width + 7

        ax.text(
            text_pos_x, y, names[i],
            fontsize=14,
            horizontalalignment='left',
            verticalalignment='center'
        )

        ax.add_patch(
            mpatches.Rectangle(
                xy=(swatch_start_x, y-9),
                width=swatch_width,
                height=18,
                facecolor=facecolors[name],
                edgecolor='0.7'
            )
        )

    if savefig:
        _savefig()

    plt.show()


def _has_color_mapping(mappable: ScalarMappable) -> bool:
    """Check that a ScalarMappable instance has valid data for a colormap"""
    if not isinstance(mappable, ScalarMappable):
        return False
    arr = mappable.get_array()
    if arr is None:
        return False
    return not (arr.ndim == 3 and arr.shape[-1] in (3, 4))


def _resolve_scatter_norm(c_list, norm_method, log_floor=1e-10):
    """
    Resolve a Matplotlib normalization object for scatter color mapping.

    Parameters
    ----------
    c_list : list[ArrayLike] | None
        List of color value arrays, one per population. If `None`, returns `None`.
    norm_method : {'log', 'global'} | None
        Normalization method.

        - `'log'` -> logarithmic scaling using `LogNorm` with global min/max.
        - `'global'` -> linear scaling using `Normalize` with global min/max.
        - `None` -> per-population normalization (Matplotlib default).

    log_floor : float, optional, default=1e-10
        Minimum value clamp for `vmin` when `norm_method='log'`, to avoid
        `log(0)` errors.

    Returns
    -------
    norm : LogNorm | Normalize | None
        Normalization object to pass to `scatter`, or `None` for
        per-population default scaling.
    """
    if c_list is not None:
        global_min = min(np.nanmin(c) for c in c_list)
        global_max = max(np.nanmax(c) for c in c_list)
        if norm_method == 'log':
            norm = LogNorm(vmin=max(global_min, log_floor), vmax=global_max)
        elif norm_method == 'global':
            norm = Normalize(vmin=global_min, vmax=global_max)
        else:
            norm = None
    else:
        norm = None

    return norm
