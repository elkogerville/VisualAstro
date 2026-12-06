import matplotlib.pyplot as plt
from astropy.io import fits
from matplotlib.ticker import MaxNLocator

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data

plt.style.use(['full', 'cm'])
va.config.fontsizes.reset() # increase global fontsize
va.config.cmap = 'turbo'
fig, ax = va.subplots(2, 2, figsize=(8,6))

stretches = ('linear', 'sqrt', 'squared', 'histeq')
intervals = (98, (10,99.4), (0,98.6), 'zscale')

for a, stretch, interval in zip(ax.ravel(), stretches, intervals):

    norm = va.color_norm(data, stretch, interval=interval)
    im = a.imshow(data, norm=norm, origin='lower')

    a.set_title(f"stretch='{stretch}'")
    a.axis('off')
    cbar = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    if stretch == 'squared' or stretch == 'histeq':
        cbar.locator = MaxNLocator(nbins=3)
        cbar.update_ticks()

fig.tight_layout()

plt.show()
