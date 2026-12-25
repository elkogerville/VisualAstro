import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data

data_sub = data - np.nanmedian(data)

plt.style.use(['full', 'cm'])
fig, ax = va.subplots(1, 2, figsize=(12,6))

linear = va.color_norm(data_sub, interval=(1,99))
twoslope = va.color_norm(data_sub, interval=(1,99), vcenter=0)
labels = ('Normalize', 'TwoSlopeNorm(vcenter=0)')

im1 = ax[0].imshow(data_sub, norm=linear, cmap='RdBu_r', origin='lower')
im2 = ax[1].imshow(data_sub, norm=twoslope, cmap='RdBu_r', origin='lower')

for a, label, im in zip(ax, labels, (im1, im2)):
    a.set_title(label)
    a.axis('off')
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)

plt.show()
