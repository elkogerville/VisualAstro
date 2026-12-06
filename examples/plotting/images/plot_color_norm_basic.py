import matplotlib.pyplot as plt
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data
    header = hdul[0].header

plt.style.use(['full', 'cm'])
fig, ax = va.subplots_wcs(wcs=header, figsize=(6,6))

norm = va.color_norm(data, 'log')
ax.imshow(data, norm=norm, cmap='turbo')

plt.show()
