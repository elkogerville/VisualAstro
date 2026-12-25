import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import visualastro as va
from visualastro.core.io import example_fits

with fits.open(example_fits()) as hdul:
    data = hdul[0].data

cmap = va.get_cmap('gray', over_color='red', under_color='blue')

# subtract background to produce negative numbers
data_sub = data - np.nanmedian(data)

plt.style.use(['full', 'cm'])
fig, ax = va.subplots(1, 2, figsize=(12,6))

for a, clip in zip(ax, (True, False)):
    norm = va.color_norm(data_sub, 'linear', interval=(5, 99), clip=clip)
    a.imshow(data_sub, norm=norm, cmap=cmap, origin='lower')
    a.set_title(f'clip={clip}')
    a.axis('off')

plt.show()
