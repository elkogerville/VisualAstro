import astropy.units as u
import matplotlib.pyplot as plt
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data
    header = hdul[0].header

sizes = [400, (350, 300), 2*u.arcmin, (2*u.arcmin, 4*u.arcmin)]
labels = ['400 × 400 pix', '350 × 300 pix', '2 × 2 arcmin', '2 × 4 arcmin']

va.style.use(['full', 'cm'])
va.config.right_ascension_label = ''
va.config.declination_label = ''
fig, axs = va.subplots_wcs(2, 2, wcs=header, figsize=(10,10))
axs = axs.ravel()

for ax, size, label in zip(axs, sizes, labels):
    cutout = va.cutout_2d(data, size=size, wcs=header)
    ax.reset_wcs(cutout.wcs)
    norm = va.color_norm(cutout.data, stretch='asinh', interval=99.4)
    ax.imshow(cutout.data, cmap='plasma', norm=norm)
    va.set_title(f'size: {label}', ax=ax)

plt.show()
