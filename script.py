import glob
import os
import re
from astropy.io import fits
from astropy.table import Table

# Configuration
fits_folder = "pmap1225_stage3"
output_folder = "Spec1D"

# Get all FITS files with x1d in the filename and s00 pattern
fits_files = sorted([f for f in glob.glob(f"{fits_folder}/*x1d*.fits") if re.search(r'_s00\d+_', f)])

for filepath in fits_files:
    filename = os.path.basename(filepath)
    
    # Extract obj_id from filename (number after 's')
    match = re.search(r'_s(\d+)_', filename)
    obj_id = match.group(1) if match else ""
    
    # Extract grating (g235 or g395)
    grating_match = re.search(r'(g235|g395)', filename)
    grating = grating_match.group(1) if grating_match else ""
    
    # Open FITS file
    hdul = fits.open(filepath)
    
    # Extract data from BinTableHDU extension 1 (EXTRACT1D)
    table_data = hdul[1].data
    
    # Get columns (case-insensitive)
    col_names = {col.lower(): col for col in hdul[1].columns.names}
    
    wavelength = table_data[col_names.get('wavelength')]
    flux = table_data[col_names.get('flux')]
    flux_error = table_data[col_names.get('flux_error')]
    
    hdul.close()
    
    # Create table with 3 columns
    output_table = Table([
        wavelength*1e4, # Convert microns to Angstroms
        flux,
        flux_error
    ], names=['wavelength', 'flux', 'flux_error'])
    
    # Create output filename
    output_filename = f"spec1d_s{obj_id}_{grating}.fits"
    output_filepath = os.path.join(output_folder, output_filename)
    
    # Save to FITS
    output_table.write(output_filepath, overwrite=True)
    print(f"Guardado: {output_filename} ({len(output_table)} filas)")

print(f"\nTotal de archivos procesados: {len(fits_files)}")
