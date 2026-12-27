import astropy.units as u
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data
    header = hdul[0].header

positions = [
    (400, 400),
    (274.70*u.deg, -13.89*u.deg),
    SkyCoord(274.74, -13.89, unit='deg'),
]
labels = ['pixel (x, y)', '(ra, dec) quantities', 'SkyCoord']

va.style.use(['full', 'cm'])
va.config.right_ascension_label = ''
va.config.declination_label = ''
fig, axs = va.subplots_wcs(2, 2, wcs=header, figsize=(10, 10))
axs = axs.ravel()

norm = va.color_norm(data, stretch='asinh', interval=99.4)
axs[0].imshow(data, cmap='plasma', norm=norm)  # original image
va.set_title('original image', ax=axs[0])

for ax, position, label in zip(axs[1:], positions, labels):
    cutout = va.cutout_2d(data, size=400, position=position, wcs=header)
    ax.reset_wcs(cutout.wcs)
    norm = va.color_norm(cutout.data, stretch='asinh', interval=99.4)
    ax.imshow(cutout.data, cmap='plasma', norm=norm)
    va.set_title(f'position: {label}', ax=ax)

plt.show()
