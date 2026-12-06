import matplotlib.pyplot as plt
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data
    header = hdul[0].header

plt.style.use(['full', 'cm'])
va.config.fontsizes.update_rcparams() # increase global fontsize
fig, ax = va.subplots_wcs(1, 2, wcs=header, figsize=(12,6))

for a, scale in zip(ax, (1e-2, 1e-3)):
    norm = va.color_norm(data, 'asinh', scale=scale)
    a.imshow(data, norm=norm, cmap='turbo')
    a.set_title(f"stretch='asinh', scale={scale}")

plt.tight_layout()
plt.show()
