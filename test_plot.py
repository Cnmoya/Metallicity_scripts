import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

test = fits.open("Spec1D/spec1d_s000000023_g235.fits")
#plt.plot(test[1].data[0,:], test[1,:].da)
print(test[1].data[0])
print(test[1].data[1])
print(test[1].data[0])
print(test[1].data[100])
plt.savefig("test_plot.png")