import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ZScaleInterval

import visualastro as va
from visualastro.core.io import example_fits

va.config.colorbar.width = 0.008

with fits.open(example_fits()) as hdul:
    data = hdul[0].data

intervals = [None, 'minmax', 'zscale', 99.0,
             (0, 99.2), ZScaleInterval(contrast=0.5)]
titles = ['None', "'minmax'", "'zscale'", '99.0', '(0, 99.2)', 'BaseInterval']

plt.style.use(['full', 'cm'])
fig, axs = va.subplots(3, 2, figsize=(15, 15), gridspec_kw={'wspace':-0.3})

for ax, interval, title in zip(axs.ravel(), intervals, titles):

    vmin, vmax = va.color_interval(data, interval=interval)
    im = ax.imshow(data, vmin=vmin, vmax=vmax, origin='lower', cmap='inferno')
    fig.colorbar(im, pad=0.01)
    va.set_title(f'interval={title}', ax=ax)

plt.show()
