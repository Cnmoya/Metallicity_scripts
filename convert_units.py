#!/usr/bin/env python3
"""
Convert FITS spectra from Jy to erg/s/cm^2/A units.
Updates the FITS files in place.
"""

import glob
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table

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


def convert_spec1d_to_cgs(spec1d_dir='Spec1D'):
    """
    Convert all FITS files in Spec1D directory from Jy to erg/s/cm2/A.
    """
    spec_files = sorted(glob.glob(f"{spec1d_dir}/spec1d_*.fits"))
    
    print(f"Found {len(spec_files)} spectra to convert")
    
    for spec_file in spec_files:
        print(f"\nProcessing: {spec_file}")
        
        with fits.open(spec_file) as hdul:
            # Read data
            table_data = hdul[1].data
            col_names_lower = {col.lower(): col for col in table_data.dtype.names}
            
            wavelength_col = col_names_lower.get('wavelength')
            flux_col = col_names_lower.get('flux')
            flux_error_col = col_names_lower.get('flux_error')
            
            if not all([wavelength_col, flux_col, flux_error_col]):
                print(f"  Warning: Could not find all columns, skipping")
                continue
            
            wavelength = table_data[wavelength_col]
            flux = table_data[flux_col]
            flux_error = table_data[flux_error_col]
            
            # Check if already in CGS (flux values would be much smaller)
            # Jy values are typically ~1e-5 to 1e-3, CGS values are ~1e-21 to 1e-19
            if np.nanmedian(np.abs(flux)) > 1e-10:
                print(f"  Converting from Jy to erg/s/cm2/A...")
                
                # Convert
                flux_cgs = jy_to_cgs(flux, wavelength)
                flux_error_cgs = jy_to_cgs(flux_error, wavelength)
                
                print(f"    Flux range (Jy): {np.nanmin(flux):.2e} - {np.nanmax(flux):.2e}")
                print(f"    Flux range (CGS): {np.nanmin(flux_cgs):.2e} - {np.nanmax(flux_cgs):.2e}")
                
                # Create new table
                new_table = Table([wavelength, flux_cgs, flux_error_cgs],
                                 names=['wavelength', 'flux', 'flux_error'])
                
                # Write back
                new_hdul = fits.BinTableHDU(new_table)
                new_hdul.writeto(spec_file, overwrite=True)
                print(f"  ✓ Converted and saved")
            else:
                print(f"  Already in CGS units, skipping")


if __name__ == '__main__':
    convert_spec1d_to_cgs()
    print("\n✓ All spectra converted!")
