import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data

mask = data > np.std(data)/2
data[~mask] = np.nan         # add nans

plt.style.use(['full', 'cm'])
fig, ax = va.subplots(1, 2, figsize=(12,6))

for a, clip in zip(ax, (True, False)):
    norm = va.color_norm(data, 'linear', interval=(5, 99), clip=clip)
    a.imshow(data, norm=norm, cmap='inferno', origin='lower')
    a.set_title(f'clip={clip}')

plt.show()
