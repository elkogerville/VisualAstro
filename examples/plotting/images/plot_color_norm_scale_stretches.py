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

stretches = ('log', 'asinh', 'sinh', 'power')
intervals = (99.95, 99.95, 99.4, 99.5)
scales = (1e2, 1e-2, 1, 1)

for a, stretch, interval, scale in zip(ax.ravel(), stretches, intervals, scales):

    norm = va.color_norm(data, stretch, interval=interval, scale=scale)
    im = a.imshow(data, norm=norm, origin='lower', cmap='turbo')

    a.set_title(f"stretch='{stretch}'")
    a.axis('off')
    cbar = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)

fig.tight_layout()

plt.show()
