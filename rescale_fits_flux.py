#!/usr/bin/env python3
"""
Multiply flux and flux_error values in FITS files by 1e18.
This rescales the units to CGS x 1e-18 (more convenient for viewing).
"""

import glob
import os
from astropy.io import fits
from astropy.table import Table

def rescale_flux(input_fits, output_fits, scale_factor=1e18):
    """
    Rescale flux and flux_error by multiplying by scale_factor.
    
    Parameters
    ----------
    input_fits : str
        Path to input FITS file
    output_fits : str
        Path to output FITS file
    scale_factor : float
        Scale factor to apply (default 1e18)
    """
    # Read input
    with fits.open(input_fits) as hdul:
        table_data = hdul[1].data
        col_names_lower = {col.lower(): col for col in table_data.dtype.names}
        
        wave_col = col_names_lower.get('wavelength') or col_names_lower.get('wave')
        flux_col = col_names_lower.get('flux')
        err_col = col_names_lower.get('flux_error') or col_names_lower.get('error')
        
        wavelength = table_data[wave_col]
        flux = table_data[flux_col] * scale_factor
        flux_error = table_data[err_col] * scale_factor
    
    # Create output table
    output_table = Table([wavelength, flux, flux_error],
                        names=['wavelength', 'flux', 'flux_error'])
    
    # Write output
    output_table.write(output_fits, overwrite=True, format='fits')
    print(f"Rescaled: {input_fits} -> {output_fits}")


# Process all _cgs.fits files
spec_dir = "Spec1D"
fits_files = glob.glob(f"{spec_dir}/*_cgs.fits")

for fits_file in sorted(fits_files):
    basename = os.path.basename(fits_file)
    outname = basename.replace("_cgs.fits", "_cgs1e18.fits")
    output_file = os.path.join(spec_dir, outname)
    
    try:
        rescale_flux(fits_file, output_file)
    except Exception as e:
        print(f"ERROR rescaling {fits_file}: {e}")

print("\nRescaling complete!")
