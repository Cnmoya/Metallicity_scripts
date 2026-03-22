#!/usr/bin/env python3
"""
Convert FITS spectra from Jy to erg/s/cm2/A units.
Reads all *_g235.fits and *_g395.fits files from Spec1D/ and converts them.
"""

import glob
import os
from astropy.io import fits
from astropy.table import Table
import numpy as np

# Physical constants
C_CM_S = 2.99792458e10  # speed of light in cm/s

def jy_to_cgs(flux_jy, wavelength_angstrom):
    """
    Convert flux from Jy to erg s^-1 cm^-2 Å^-1.
    
    F_lambda_A = F_nu_Jy * 1e-23 * c_cm_s / lambda_cm^2 * 1e-8
    """
    lambda_cm = wavelength_angstrom * 1e-8
    flux_cgs = flux_jy * 1e-23 * C_CM_S / (lambda_cm**2) * 1e-8
    return flux_cgs


def convert_spectrum(input_fits, output_fits):
    """
    Convert a spectrum from Jy to erg/s/cm2/A.
    
    Parameters
    ----------
    input_fits : str
        Path to input FITS file with wavelength in Angstrom, flux in Jy
    output_fits : str
        Path to output FITS file with flux in erg/s/cm2/A
    """
    # Read input
    with fits.open(input_fits) as hdul:
        table_data = hdul[1].data
        col_names_lower = {col.lower(): col for col in table_data.dtype.names}
        
        wave_col = col_names_lower.get('wavelength') or col_names_lower.get('wave')
        flux_col = col_names_lower.get('flux')
        err_col = col_names_lower.get('flux_error') or col_names_lower.get('error')
        
        wavelength = table_data[wave_col]
        flux_jy = table_data[flux_col]
        flux_error_jy = table_data[err_col]
    
    # Convert to CGS
    flux_cgs = jy_to_cgs(flux_jy, wavelength)
    flux_error_cgs = jy_to_cgs(flux_error_jy, wavelength)
    
    # Create output table
    output_table = Table([wavelength, flux_cgs, flux_error_cgs],
                        names=['wavelength', 'flux', 'flux_error'])
    
    # Write output
    output_table.write(output_fits, overwrite=True, format='fits')
    print(f"Converted: {input_fits} -> {output_fits}")


# Convert all Spec1D spectra
spec_dir = "Spec1D"
fits_files = glob.glob(f"{spec_dir}/spec1d_*.fits")

for fits_file in sorted(fits_files):
    # Skip already converted files
    if "_cgs.fits" in fits_file:
        continue
    
    basename = os.path.basename(fits_file)
    outname = basename.replace(".fits", "_cgs.fits")
    output_file = os.path.join(spec_dir, outname)
    
    try:
        convert_spectrum(fits_file, output_file)
    except Exception as e:
        print(f"ERROR converting {fits_file}: {e}")

print("\nConversion complete!")
