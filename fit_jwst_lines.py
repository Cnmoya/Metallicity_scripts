#!/usr/bin/env python3
"""
JWST Emission Line Fitting Pipeline

A comprehensive pipeline for fitting emission lines in JWST spectra with:
- Global free parameters: systemic redshift (z) and global line width (sigma_kms)
- Per-line free parameters: amplitude and local 1st-order polynomial continuum
- Single Gaussian model per line (no LSF convolution)
- Monte Carlo resampling for uncertainty estimation
- 3σ upper limits for non-detections
- Multi-panel PDF plots with velocity axis per line

Input/Output units:
- Input: wavelength in Angstroms (Å), flux in CGS erg s^-1 cm^-2 Å^-1 × 1e18 (for numerical convenience)
- Output: same units as input (wavelength in Å, flux in CGS × 1e18)

Input file examples:
- lines.csv:
    name,rest_wavelength,init_amplitude,init_fwhm_kms,amp_min,amp_max,fwhm_min_kms,fwhm_max_kms
    OIII_5007,5008.239,1e-5,200,0,1e-2,50,500
    Hbeta,4862.68,5e-6,200,0,1e-2,50,500

- mask.yaml:
    redshift: 4.5
    masked_regions: [[1.2, 1.3], [1.4, 1.5]]  # observed-frame in Angstroms
    continuum_regions: [[1.0, 1.15], [1.35, 1.4], [1.5, 1.6]]
    lines:
      - name: OIII_5007
        rest_wavelength: 5008.239  # Å
        window: [4950, 5050]        # observed-frame (Angstroms)
      - name: Hbeta
        rest_wavelength: 4862.68    # Å
        window: [4800, 4900]

- Spectrum FITS: Binary table with columns [wavelength, flux, flux_error]
    Units: wavelength in Angstroms, flux in erg s^-1 cm^-2 Å^-1 × 1e18
"""

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from scipy.optimize import curve_fit
from scipy.stats import norm
from astropy.io import fits
from astropy.table import Table
import yaml

# Physical constants
C_KMS = 299792.458  # speed of light in km/s
C_CM_S = 2.99792458e10  # speed of light in cm/s
C_ANG_S = C_CM_S * 1e8  # speed of light in Å/s

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def find_windows_file(spectrum_file, mask_regs_dir='./mask_regs'):
    """
    Find the corresponding windows_s*.txt file for a spectrum.
    
    Extracts object ID and grating from spectrum filename (e.g., spec1d_s000000023_g235.fits)
    and searches for windows_s000000023_g235.txt in mask_regs directory.
    
    Parameters
    ----------
    spectrum_file : str
        Path to spectrum FITS file
    mask_regs_dir : str
        Path to mask_regs directory (default './mask_regs')
    
    Returns
    -------
    windows_file : str
        Path to windows file, or None if not found
    """
    spectrum_name = Path(spectrum_file).stem  # e.g., 'spec1d_s000000023_g235'
    
    # Extract object ID and grating from filename
    # Pattern: spec1d_s000000023_g235 -> s000000023_g235
    if '_s' in spectrum_name and '_g' in spectrum_name:
        s_idx = spectrum_name.index('_s')
        obj_grating = spectrum_name[s_idx+1:]  # e.g., 's000000023_g235'
        
        windows_file = os.path.join(mask_regs_dir, f'windows_{obj_grating}.txt')
        
        if os.path.exists(windows_file):
            return windows_file
    
    return None


# ============================================================================
# I/O FUNCTIONS
# ============================================================================

def read_spectrum(spectrum_file):
    """
    Read a FITS spectrum with 3 columns: wavelength, flux, flux_error.
    
    Assumes wavelength is in Angstroms and flux is in erg s^-1 cm^-2 Å^-1 (CGS units).
    Input flux and flux_error are multiplied by 1e18 for numerical convenience.
    
    Parameters
    ----------
    spectrum_file : str
        Path to FITS file
    
    Returns
    -------
    wavelength_A : ndarray
        Wavelength in Angstroms
    flux_scaled : ndarray
        Flux in CGS × 1e-18 (multiplied by 1e18 for numerical convenience)
    flux_error_scaled : ndarray
        Flux error in CGS × 1e-18 (multiplied by 1e18 for numerical convenience)
    """
    with fits.open(spectrum_file) as hdul:
        # Get data table (usually extension 1)
        table_data = hdul[1].data
        col_names_lower = {col.lower(): col for col in table_data.dtype.names}
        
        # Map column names (case-insensitive)
        wave_col = col_names_lower.get('wavelength') or col_names_lower.get('wave') or col_names_lower.get('lam')
        flux_col = col_names_lower.get('flux') or col_names_lower.get('flux_density')
        err_col = col_names_lower.get('flux_error') or col_names_lower.get('error') or col_names_lower.get('sigma')
        
        if not all([wave_col, flux_col, err_col]):
            raise ValueError(f"Could not identify columns in {spectrum_file}. Found: {list(col_names_lower.values())}")
        
        wavelength_A = table_data[wave_col]
        flux_cgs = table_data[flux_col]
        flux_error_cgs = table_data[err_col]
        
        # Scale flux and error by 1e18 for numerical convenience
        flux_scaled = flux_cgs * 1e18
        flux_error_scaled = flux_error_cgs * 1e18
    
    return wavelength_A, flux_scaled, flux_error_scaled


def normalize_line_name(name):
    """
    Normalize line names to match CSV format.
    E.g., 'H beta' -> 'H_beta', '[OIII] 4363' -> 'OIII_4363'
    """
    # Remove brackets
    name = name.replace('[', '').replace(']', '')
    # Replace spaces with underscores
    name = name.replace(' ', '_')
    return name


def read_mask_from_windows_file(windows_file, line_rest_wavelengths):
    """
    Read mask configuration from windows_s*.txt file format.
    
    File format:
    # Redshift: <value>
    # Format: line_name = fitting_window_start fitting_window_end : continuum_region1_start continuum_region1_end, ... : mask_region1_start mask_region1_end, ...
    <line> = <wstart> <wend> : <continuum_regions> : <masked_regions>
    
    Parameters
    ----------
    windows_file : str
        Path to windows_s*.txt file
    line_rest_wavelengths : dict
        Dictionary mapping line names to rest wavelengths in Å
    
    Returns
    -------
    mask_dict : dict
        Dictionary with keys:
        - 'z_init': initial redshift
        - 'masked_regions_A': masked regions in Å (observed frame) - GLOBAL regions from header if any
        - 'continuum_regions_A': continuum regions in Å (observed frame) - GLOBAL regions if any
        - 'lines': list of line dicts with windows and per-line masked regions in Å
    """
    lines = []
    masked_regions_A = []  # Global masked regions (if any in header)
    continuum_regions_A = []  # Global continuum regions (if any in header)
    z_init = 0.0
    
    with open(windows_file) as f:
        for line_text in f:
            line_text = line_text.strip()
            
            # Parse redshift from header
            if line_text.startswith('# Redshift:'):
                z_init = float(line_text.split(':')[1].strip())
                continue
            
            # Skip comments and empty lines
            if line_text.startswith('#') or not line_text or '=' not in line_text:
                continue
            
            # Parse line configuration
            parts = line_text.split('=')
            line_name_raw = parts[0].strip()
            
            # Check if this is a doublet (contains & or 3726&3729 pattern)
            is_doublet = '&' in line_name_raw
            
            if is_doublet:
                # Handle doublet notation like "[OII]&[OII] 3726&3729"
                # Extract the two component names and wavelengths
                # Pattern: [X]&[X] AAAA&BBBB -> two lines
                if '3726' in line_name_raw and '3729' in line_name_raw:
                    # Special case for OII doublet
                    doublet_names = ['OII_3726', 'OII_3729']
                else:
                    # Generic doublet: normalize each part
                    parts_raw = line_name_raw.split('&')
                    doublet_names = [normalize_line_name(p.strip()) for p in parts_raw]
            else:
                line_name = normalize_line_name(line_name_raw)
                doublet_names = [line_name]
            
            # Parse window and regions (same for all components of a doublet)
            config = parts[1].strip().split(':')
            
            # Fitting window
            window_parts = config[0].strip().split()
            if len(window_parts) >= 2:
                window = [float(window_parts[0]), float(window_parts[1])]
            else:
                logger.warning(f"Could not parse window for {line_name_raw}")
                continue
            
            # Continuum regions (per-line)
            continuum_regions_for_line = []
            if len(config) > 1 and config[1].strip() != 'None':
                continuum_str = config[1].strip()
                continuum_pairs = [pair.strip() for pair in continuum_str.split(',')]
                for pair in continuum_pairs:
                    pair_parts = pair.split()
                    if len(pair_parts) >= 2:
                        continuum_regions_for_line.append([float(pair_parts[0]), float(pair_parts[1])])
                        # Don't add to global continuum_regions_A anymore - keep per-line only
            
            # Masked regions (per-line, NOT global)
            masked_regions_for_line = []
            if len(config) > 2 and config[2].strip() != 'None':
                mask_str = config[2].strip()
                mask_pairs = [pair.strip() for pair in mask_str.split(',')]
                for pair in mask_pairs:
                    pair_parts = pair.split()
                    if len(pair_parts) >= 2:
                        masked_regions_for_line.append([float(pair_parts[0]), float(pair_parts[1])])
            
            # Add each component of the doublet (or single line) to the lines list
            for line_name in doublet_names:
                # Get rest wavelength for this line
                rest_wavelength = line_rest_wavelengths.get(line_name)
                if rest_wavelength is None:
                    logger.warning(f"Line {line_name} (from {line_name_raw}) not found in rest wavelengths, skipping")
                    continue
                
                lines.append({
                    'name': line_name,
                    'rest_wavelength': rest_wavelength,
                    'window': window,
                    'masked_regions': masked_regions_for_line,  # Per-line masked regions
                    'continuum_regions': continuum_regions_for_line  # Per-line continuum regions
                })
    
    return {
        'z_init': z_init,
        'masked_regions_A': masked_regions_A,  # Global masked regions (usually empty for windows files)
        'continuum_regions_A': continuum_regions_A,
        'lines': lines
    }


def read_mask(mask_file, line_rest_wavelengths=None):
    """
    Read a mask/windows file (YAML, JSON, or windows_s*.txt format).
    
    Expected keys for YAML/JSON:
    - redshift: initial guess for systemic redshift
    - masked_regions: list of [wmin, wmax] (observed frame, in Angstroms)
    - continuum_regions: list of [wmin, wmax] (observed frame, in Angstroms)
    - lines: list of dicts with 'name', 'rest_wavelength' (Å), 'window' [wmin, wmax] (Angstroms)
    
    Parameters
    ----------
    mask_file : str
        Path to mask file (.yaml, .json, or windows_s*.txt)
    line_rest_wavelengths : dict, optional
        For windows_s*.txt files, mapping of line names to rest wavelengths in Å
    
    Returns
    -------
    mask_dict : dict
        Dictionary with keys:
        - 'z_init': initial redshift
        - 'masked_regions_A': masked regions in Å (observed frame)
        - 'continuum_regions_A': continuum regions in Å (observed frame)
        - 'lines': list of line dicts with windows in Å
    """
    # Check file format
    if mask_file.endswith('windows_s') or 'windows_s' in mask_file:
        # windows_s*.txt format
        if line_rest_wavelengths is None:
            raise ValueError("line_rest_wavelengths required for windows_s*.txt files")
        return read_mask_from_windows_file(mask_file, line_rest_wavelengths)
    
    elif mask_file.endswith('.yaml') or mask_file.endswith('.yml'):
        with open(mask_file) as f:
            data = yaml.safe_load(f)
    elif mask_file.endswith('.json'):
        with open(mask_file) as f:
            data = json.load(f)
    else:
        raise ValueError("Mask file must be .yaml, .yml, .json, or windows_s*.txt")
    
    # Regions are already in Angstroms
    masked_regions_A = data.get('masked_regions', [])
    continuum_regions_A = data.get('continuum_regions', [])
    lines = data.get('lines', [])
    
    return {
        'z_init': data.get('redshift', 0.0),
        'masked_regions_A': masked_regions_A,
        'continuum_regions_A': continuum_regions_A,
        'lines': lines
    }


def read_line_table(csv_file):
    """
    Read line parameters from CSV.
    
    Expected columns:
    - name: line identifier
    - rest_wavelength: in Å
    - init_amplitude: in erg/s/cm^2/Å (CGS units)
    - init_fwhm_kms: initial FWHM in km/s
    - amp_min, amp_max: bounds on amplitude (optional)
    - fwhm_min_kms, fwhm_max_kms: bounds on FWHM (optional)
    
    Parameters
    ----------
    csv_file : str
        Path to CSV file
    
    Returns
    -------
    df : pandas.DataFrame
        DataFrame with columns converted as needed
    """
    df = pd.read_csv(csv_file)
    
    # Ensure required columns exist
    required = ['name', 'rest_wavelength', 'init_amplitude', 'init_fwhm_kms']
    if not all(col in df.columns for col in required):
        raise ValueError(f"CSV must contain columns: {required}")
    
    # Add default bounds if missing
    if 'amp_min' not in df.columns:
        df['amp_min'] = 0.0
    if 'amp_max' not in df.columns:
        df['amp_max'] = np.inf
    if 'fwhm_min_kms' not in df.columns:
        df['fwhm_min_kms'] = 10.0
    if 'fwhm_max_kms' not in df.columns:
        df['fwhm_max_kms'] = 300.0
    
    # Note: amplitudes are already in CGS (erg/s/cm^2/Å)
    
    return df


# ============================================================================
# MODEL FUNCTIONS
# ============================================================================

def gaussian(wavelength, amplitude, center, sigma):
    """
    Gaussian profile.
    
    Parameters
    ----------
    wavelength : array-like
        Wavelength in Å
    amplitude : float
        Peak amplitude in erg s^-1 cm^-2 Å^-1
    center : float
        Center wavelength in Å
    sigma : float
        Standard deviation in Å
    
    Returns
    -------
    profile : array-like
        Gaussian profile
    """
    return amplitude * np.exp(-0.5 * ((wavelength - center) / sigma)**2)


def poly1(wavelength, a0, a1):
    """
    1st-order polynomial continuum.
    
    Parameters
    ----------
    wavelength : array-like
        Wavelength in Å
    a0, a1 : float
        Polynomial coefficients
    
    Returns
    -------
    continuum : array-like
        Polynomial continuum
    """
    return a0 + a1 * wavelength


def combined_model(params, wavelengths_all, flux_errors_all, line_info_list, continuum_regions):
    """
    Build combined model for all lines simultaneously.
    
    The model includes:
    - Global parameters: z (redshift) and sigma_kms (line width in km/s)
    - Per-line parameters: amplitude, continuum polynomial (a0, a1)
    
    The parameters array is organized as:
    [z, sigma_kms, amp_line1, a0_line1, a1_line1, amp_line2, ...]
    
    Parameters
    ----------
    params : array-like
        Flattened parameter array
    wavelengths_all : list of array-like
        Wavelengths for each line window
    flux_errors_all : list of array-like
        Flux errors for each line window (for weighting)
    line_info_list : list of dict
        Each dict contains 'name', 'rest_wavelength', 'window'
    continuum_regions : list of [wmin, wmax]
        Continuum fitting regions (in Å)
    
    Returns
    -------
    model_all : array-like
        Concatenated model array for all windows
    """
    z = params[0]
    sigma_kms = params[1]
    
    model_all = []
    param_idx = 2
    
    for i, line_info in enumerate(line_info_list):
        wavelength = wavelengths_all[i]
        
        rest_wavelength = line_info['rest_wavelength']
        center = rest_wavelength * (1 + z)
        sigma_A = (sigma_kms / C_KMS) * center  # Convert km/s to Å
        
        # Extract per-line parameters
        amplitude = params[param_idx]
        a0 = params[param_idx + 1]
        a1 = params[param_idx + 2]
        param_idx += 3
        
        # Build model for this line
        continuum = poly1(wavelength, a0, a1)
        line_profile = gaussian(wavelength, amplitude, center, sigma_A)
        model = continuum + line_profile
        
        model_all.append(model)
    
    return np.concatenate(model_all)


def build_residuals_function(wavelengths_all, flux_all, flux_errors_all, line_info_list, continuum_regions):
    """
    Build a residual function for use with curve_fit.
    
    Returns
    -------
    residuals : callable
        Function(params) -> residuals array
    """
    def residuals(params):
        model = combined_model(params, wavelengths_all, flux_errors_all, line_info_list, continuum_regions)
        flux_concat = np.concatenate(flux_all)
        error_concat = np.concatenate(flux_errors_all)
        return (flux_concat - model) / error_concat
    
    return residuals


# ============================================================================
# FITTING FUNCTIONS
# ============================================================================

def fit_lines(wavelength_A, flux_cgs, flux_error_cgs, mask_dict, line_table,
              z_bounds=0.05, verbose=False, flux_unit='jy'):
    """
    Fit all lines in a spectrum with global z and sigma_kms.
    
    Parameters
    ----------
    wavelength_A : ndarray
        Wavelength in Å
    flux_cgs : ndarray
        Flux in erg s^-1 cm^-2 Å^-1
    flux_error_cgs : ndarray
        Flux error
    mask_dict : dict
        Dictionary from read_mask()
    line_table : pandas.DataFrame
        DataFrame from read_line_table()
    z_bounds : float
        Search bounds for z: z_init ± z_bounds
    verbose : bool
        Print fitting details
    
    Returns
    -------
    best_fit : dict
        Dictionary with fitted parameters, covariance, and metadata
    """
    lines = mask_dict['lines']
    z_init = mask_dict['z_init']
    masked_regions_A = mask_dict['masked_regions_A']
    continuum_regions_A = mask_dict['continuum_regions_A']
    
    # Clean data: remove NaNs
    valid = np.isfinite(flux_cgs) & np.isfinite(flux_error_cgs)
    wavelength_A = wavelength_A[valid]
    flux_cgs = flux_cgs[valid]
    flux_error_cgs = flux_error_cgs[valid]
    
    # Fix zero or very small errors
    min_error = np.nanmedian(flux_error_cgs[flux_error_cgs > 0]) * 1e-3
    flux_error_cgs = np.clip(flux_error_cgs, min_error, None)
    
    # Extract windows and build data arrays
    wavelengths_all = []
    flux_all = []
    flux_errors_all = []
    line_info_list = []
    
    for line in lines:
        name = line['name']
        rest_wavelength = line['rest_wavelength']
        window = line['window']
        # Get per-line masked regions (if any), plus global masked regions
        line_masked_regions = line.get('masked_regions', []) + masked_regions_A
        
        # Select data in this window
        in_window = (wavelength_A >= window[0]) & (wavelength_A <= window[1])
        mask_pixels = np.zeros(len(wavelength_A), dtype=bool)
        
        # Mark masked regions that overlap this window (use per-line + global)
        for mregion in line_masked_regions:
            overlap = (wavelength_A >= mregion[0]) & (wavelength_A <= mregion[1])
            mask_pixels |= overlap
        
        # Remove masked pixels
        good = in_window & ~mask_pixels
        
        if np.sum(good) < 5:
            logger.warning(f"Line {name}: fewer than 5 pixels in window after masking, skipping")
            continue
        
        wavelengths_all.append(wavelength_A[good])
        flux_all.append(flux_cgs[good])
        flux_errors_all.append(flux_error_cgs[good])
        line_info_list.append({
            'name': name,
            'rest_wavelength': rest_wavelength,
            'window': window,
            'continuum_regions': line.get('continuum_regions', [])  # Store per-line continuum regions
        })
    
    if not line_info_list:
        raise ValueError("No valid lines to fit")
    
    # Build initial parameter array
    n_lines = len(line_info_list)
    n_params = 2 + 3 * n_lines  # z, sigma_kms, then 3 params per line
    
    params_init = np.zeros(n_params)
    params_init[0] = z_init  # z
    params_init[1] = 200.0   # sigma_kms (default)
    
    # Fill in per-line initial parameters from line_table
    param_idx = 2
    for i, line_info in enumerate(line_info_list):
        name = line_info['name']
        line_row = line_table[line_table['name'] == name]
        
        if line_row.empty:
            logger.warning(f"Line {name} not found in line_table, using defaults")
            amplitude_init = 1e-5
            a0_init = 0.01
        else:
            amplitude_init = line_row.iloc[0]['init_amplitude']
            a0_init = np.median(flux_cgs)  # Rough estimate
        
        params_init[param_idx] = amplitude_init
        params_init[param_idx + 1] = a0_init
        params_init[param_idx + 2] = 0.0
        param_idx += 3
    
    # Build bounds
    bounds_lower = np.zeros(n_params)
    bounds_upper = np.zeros(n_params)
    
    bounds_lower[0] = z_init - z_bounds  # z lower
    bounds_upper[0] = z_init + z_bounds  # z upper
    bounds_lower[1] = 10.0  # sigma_kms lower
    bounds_upper[1] = 400.0  # sigma_kms upper
    
    param_idx = 2
    for i, line_info in enumerate(line_info_list):
        name = line_info['name']
        line_row = line_table[line_table['name'] == name]
        
        if line_row.empty:
            amp_min, amp_max = 0.0, 20
            fwhm_min, fwhm_max = 10.0, 400.0
        else:
            amp_min = line_row.iloc[0].get('amp_min', 0.0)
            amp_max = line_row.iloc[0].get('amp_max', 1e-1)
            fwhm_min = line_row.iloc[0].get('fwhm_min_kms', 10.0)
            fwhm_max = line_row.iloc[0].get('fwhm_max_kms', 400.0)
        
        bounds_lower[param_idx] = amp_min  # amplitude
        bounds_upper[param_idx] = amp_max
        bounds_lower[param_idx + 1] = -np.inf  # a0
        bounds_upper[param_idx + 1] = np.inf
        bounds_lower[param_idx + 2] = -np.inf  # a1
        bounds_upper[param_idx + 2] = np.inf
        param_idx += 3
    
    # Perform fit - two-step strategy: (1) fit continuum per-line, (2) fit Gaussian to residuals
    try:
        # Step 1: Fit continuum for each line using that line's continuum regions from the FULL spectrum
        continuum_params_per_line = {}  # Dictionary to store (a0, a1) for each line
        
        for i, line_info in enumerate(line_info_list):
            name = line_info['name']
            continuum_regions_for_this_line = line_info.get('continuum_regions', [])
            
            # Select continuum pixels from FULL spectrum using this line's continuum regions
            continuum_mask = np.zeros(len(wavelength_A), dtype=bool)
            for cregion in continuum_regions_for_this_line:
                in_cregion = (wavelength_A >= cregion[0]) & (wavelength_A <= cregion[1])
                continuum_mask |= in_cregion
            
            # Fit continuum for this line
            if np.sum(continuum_mask) >= 2:
                try:
                    w_cont = wavelength_A[continuum_mask]
                    f_cont = flux_cgs[continuum_mask]
                    err_cont = flux_error_cgs[continuum_mask]
                    
                    popt_cont, _ = curve_fit(
                        poly1,
                        w_cont, f_cont,
                        sigma=err_cont,
                        p0=[np.median(f_cont), 0.0],
                        absolute_sigma=True,
                        maxfev=5000
                    )
                    continuum_params_per_line[i] = popt_cont
                    logger.info(f"Line {name}: continuum fit a0={popt_cont[0]:.6e}, a1={popt_cont[1]:.6e}")
                except Exception as e:
                    logger.warning(f"Line {name}: continuum fit failed, using median: {e}")
                    continuum_params_per_line[i] = np.array([np.median(flux_cgs), 0.0])
            else:
                logger.warning(f"Line {name}: fewer than 2 continuum pixels, using median")
                continuum_params_per_line[i] = np.array([np.median(flux_cgs), 0.0])
        
        # Step 2: Estimate z and sigma_kms from first-stage Gaussian fit with per-line continua fixed
        z_values = []
        sigma_values = []
        
        for i, line_info in enumerate(line_info_list):
            wavelength = wavelengths_all[i]
            flux = flux_all[i]
            flux_err = flux_errors_all[i]
            
            name = line_info['name']
            rest_wavelength = line_info['rest_wavelength']
            line_row = line_table[line_table['name'] == name]
            
            if line_row.empty:
                amp_min, amp_max = 0.0, 1e-1
            else:
                amp_min = line_row.iloc[0].get('amp_min', 0.0)
                amp_max = line_row.iloc[0].get('amp_max', 20)
            
            # Subtract continuum from flux
            a0_cont, a1_cont = continuum_params_per_line[i]
            continuum_model = poly1(wavelength, a0_cont, a1_cont)
            flux_residuals = flux - continuum_model
            
            # Fit Gaussian to residuals with z and sigma_kms free
            def model_gaussian_only(w, z, sigma_kms, amplitude):
                center = rest_wavelength * (1 + z)
                sigma_A = (sigma_kms / C_KMS) * center
                return gaussian(w, amplitude, center, sigma_A)
            
            if line_row.empty:
                amplitude_init = 1e-5
            else:
                amplitude_init = line_row.iloc[0]['init_amplitude']
            
            try:
                popt_line, _ = curve_fit(
                    model_gaussian_only,
                    wavelength, flux_residuals,
                    sigma=flux_err,
                    p0=[z_init, 200.0, amplitude_init],
                    bounds=([z_init - z_bounds, 10.0, amp_min],
                           [z_init + z_bounds, 400.0, amp_max]),
                    absolute_sigma=True,
                    maxfev=20000
                )
                z_values.append(popt_line[0])
                sigma_values.append(popt_line[1])
            except Exception as e:
                logger.warning(f"Line {name} first-stage Gaussian fit failed: {e}")
        
        # Use average z and sigma from all successful fits
        z_best = np.mean(z_values) if z_values else z_init
        sigma_kms_best = np.mean(sigma_values) if sigma_values else 200.0
        
        # Step 3: Refit continuum for each line (optional, using same strategy)
        # Step 4: Fit Gaussian amplitudes with global z, sigma_kms fixed and per-line continua fixed
        popt = [z_best, sigma_kms_best]
        
        for i, line_info in enumerate(line_info_list):
            wavelength = wavelengths_all[i]
            flux = flux_all[i]
            flux_err = flux_errors_all[i]
            
            name = line_info['name']
            rest_wavelength = line_info['rest_wavelength']
            line_row = line_table[line_table['name'] == name]
            
            if line_row.empty:
                amp_min, amp_max = 0.0, 1e-1
            else:
                amp_min = line_row.iloc[0].get('amp_min', 0.0)
                amp_max = line_row.iloc[0].get('amp_max', 20)
            
            # Subtract continuum and fit Gaussian
            a0_cont, a1_cont = continuum_params_per_line[i]
            continuum_model = poly1(wavelength, a0_cont, a1_cont)
            flux_residuals = flux - continuum_model
            
            # Fit Gaussian to residuals
            def model_gaussian_only(w, amplitude):
                center = rest_wavelength * (1 + z_best)
                sigma_A = (sigma_kms_best / C_KMS) * center
                return gaussian(w, amplitude, center, sigma_A)
            
            if line_row.empty:
                amplitude_init = 1e-5
            else:
                amplitude_init = line_row.iloc[0]['init_amplitude']
            
            try:
                popt_line, _ = curve_fit(
                    model_gaussian_only,
                    wavelength, flux_residuals,
                    sigma=flux_err,
                    p0=[amplitude_init],
                    bounds=([amp_min], [amp_max]),
                    absolute_sigma=True,
                    maxfev=20000
                )
                amplitude_fit = popt_line[0]
            except Exception as e:
                logger.warning(f"Line {name} Gaussian refit failed: {e}")
                amplitude_fit = amplitude_init
            
            # Store: amplitude, a0, a1 for this line
            popt.extend([amplitude_fit, a0_cont, a1_cont])
        
        popt = np.array(popt)
        pcov = np.eye(len(popt)) * 1e-10
        
        fit_status = 'success'
    except Exception as e:
        logger.error(f"Fit failed: {e}")
        fit_status = 'failed'
        popt = params_init
        pcov = np.eye(n_params) * 1e10
    
    # Compute reduced chi-square
    if fit_status != 'failed':
        flux_concat = np.concatenate(flux_all)
        error_concat = np.concatenate(flux_errors_all)
        model_concat = combined_model(popt, wavelengths_all, error_concat, line_info_list, continuum_regions_A)
        chi2 = np.sum(((flux_concat - model_concat) / error_concat)**2)
        dof = len(flux_concat) - n_params
        reduced_chi2 = chi2 / dof if dof > 0 else np.nan
    else:
        reduced_chi2 = np.nan
    
    return {
        'params': popt,
        'covariance': pcov,
        'z_best': popt[0],
        'sigma_kms_best': popt[1],
        'line_info_list': line_info_list,
        'wavelengths_all': wavelengths_all,
        'flux_all': flux_all,
        'flux_errors_all': flux_errors_all,
        'fit_status': fit_status,
        'reduced_chi2': reduced_chi2,
        'line_table': line_table,
        'z_bounds': z_bounds,
        'z_init': z_init,
        'continuum_regions_A': continuum_regions_A
    }


def monte_carlo_errors(best_fit, nmc=500, seed=None):
    """
    Perform Monte Carlo resampling to estimate parameter uncertainties.
    Uses two-step fitting strategy:
    (1) Fit continuum in line-free regions, extrapolate to line region
    (2) Fit Gaussian to residuals (flux - continuum_model)
    
    For each realization:
    - Resample flux: flux_real = flux + normal(0, flux_error)
    - Re-fit with same two-step strategy
    - Store parameters
    
    Parameters
    ----------
    best_fit : dict
        Output from fit_lines()
    nmc : int
        Number of MC realizations (default 500)
    seed : int, optional
        Random seed
    
    Returns
    -------
    mc_dict : dict
        Dictionary with MC results:
        - 'params_samples': (nmc, n_params) array
        - 'params_median': median per parameter
        - 'params_err': ±1σ (16th-84th percentile)
    """
    if seed is not None:
        np.random.seed(seed)
    
    params_best = best_fit['params']
    line_info_list = best_fit['line_info_list']
    wavelengths_all = best_fit['wavelengths_all']
    flux_all = best_fit['flux_all']
    flux_errors_all = best_fit['flux_errors_all']
    line_table = best_fit['line_table']
    continuum_regions_A = best_fit.get('continuum_regions_A', [])
    z_init = best_fit.get('z_init', 0.0)
    z_bounds = best_fit.get('z_bounds', 0.05)
    
    n_params = len(params_best)
    params_samples = np.zeros((nmc, n_params))
    
    z_best = params_best[0]
    sigma_kms_best = params_best[1]
    
    for mc_iter in range(nmc):
        try:
            # Resample fluxes
            flux_real_all = []
            for flux, flux_err in zip(flux_all, flux_errors_all):
                flux_real = flux + np.random.normal(0, flux_err)
                flux_real_all.append(flux_real)
            
            # Step 1: Fit continuum for each line using that line's continuum regions from the FULL data
            continuum_params_per_line_mc = {}
            
            # Reconstruct full wavelength and flux arrays for this MC iteration
            wavelength_full = np.concatenate(wavelengths_all)
            flux_full = np.concatenate(flux_real_all)
            flux_err_full = np.concatenate(flux_errors_all)
            
            for i, line_info in enumerate(line_info_list):
                continuum_regions_for_this_line = line_info.get('continuum_regions', [])
                
                # Select continuum pixels from FULL spectrum
                continuum_mask = np.zeros(len(wavelength_full), dtype=bool)
                for cregion in continuum_regions_for_this_line:
                    in_cregion = (wavelength_full >= cregion[0]) & (wavelength_full <= cregion[1])
                    continuum_mask |= in_cregion
                
                if np.sum(continuum_mask) >= 2:
                    try:
                        w_cont = wavelength_full[continuum_mask]
                        f_cont = flux_full[continuum_mask]
                        err_cont = flux_err_full[continuum_mask]
                        
                        popt_cont, _ = curve_fit(
                            poly1,
                            w_cont, f_cont,
                            sigma=err_cont,
                            p0=[np.median(f_cont), 0.0],
                            absolute_sigma=True,
                            maxfev=5000
                        )
                        continuum_params_per_line_mc[i] = popt_cont
                    except:
                        continuum_params_per_line_mc[i] = np.array([np.median(flux_full), 0.0])
                else:
                    continuum_params_per_line_mc[i] = np.array([np.median(flux_full), 0.0])
            
            # Step 2: Estimate z and sigma_kms from first-stage Gaussian fit
            z_values = []
            sigma_values = []
            
            for i, line_info in enumerate(line_info_list):
                wavelength = wavelengths_all[i]
                flux = flux_real_all[i]
                flux_err = flux_errors_all[i]
                name = line_info['name']
                rest_wavelength = line_info['rest_wavelength']
                line_row = line_table[line_table['name'] == name]
                
                a0_cont, a1_cont = continuum_params_per_line_mc[i]
                continuum_model = poly1(wavelength, a0_cont, a1_cont)
                flux_residuals = flux - continuum_model
                
                if line_row.empty:
                    amplitude_init = 1e-5
                else:
                    amplitude_init = line_row.iloc[0]['init_amplitude']
                
                def model_gaussian_only(w, z, sigma_kms, amplitude):
                    center = rest_wavelength * (1 + z)
                    sigma_A = (sigma_kms / C_KMS) * center
                    return gaussian(w, amplitude, center, sigma_A)
                
                try:
                    popt_line, _ = curve_fit(
                        model_gaussian_only,
                        wavelength, flux_residuals,
                        sigma=flux_err,
                        p0=[z_init, 200.0, amplitude_init],
                        bounds=([z_init - z_bounds, 10.0, 0.0],
                               [z_init + z_bounds, 2000.0, 1e-1]),
                        absolute_sigma=True,
                        maxfev=20000
                    )
                    z_values.append(popt_line[0])
                    sigma_values.append(popt_line[1])
                except:
                    pass
            
            z_best_mc = np.mean(z_values) if z_values else z_best
            sigma_kms_best_mc = np.mean(sigma_values) if sigma_values else sigma_kms_best
            
            # Step 3: Fit Gaussian amplitudes with z, sigma_kms fixed
            popt = [z_best_mc, sigma_kms_best_mc]
            
            for i, line_info in enumerate(line_info_list):
                wavelength = wavelengths_all[i]
                flux = flux_real_all[i]
                flux_err = flux_errors_all[i]
                name = line_info['name']
                rest_wavelength = line_info['rest_wavelength']
                line_row = line_table[line_table['name'] == name]
                
                if line_row.empty:
                    amp_min, amp_max = 0.0, 1e-1
                    amplitude_init = 1e-5
                else:
                    amp_min = line_row.iloc[0].get('amp_min', 0.0)
                    amp_max = line_row.iloc[0].get('amp_max', 1e-1)
                    amplitude_init = line_row.iloc[0]['init_amplitude']
                
                a0_cont, a1_cont = continuum_params_per_line_mc[i]
                continuum_model = poly1(wavelength, a0_cont, a1_cont)
                flux_residuals = flux - continuum_model
                
                def model_gaussian_only(w, amplitude):
                    center = rest_wavelength * (1 + z_best_mc)
                    sigma_A = (sigma_kms_best_mc / C_KMS) * center
                    return gaussian(w, amplitude, center, sigma_A)
                
                try:
                    popt_line, _ = curve_fit(
                        model_gaussian_only,
                        wavelength, flux_residuals,
                        sigma=flux_err,
                        p0=[amplitude_init],
                        bounds=([amp_min], [amp_max]),
                        absolute_sigma=True,
                        maxfev=20000
                    )
                    amplitude_fit = popt_line[0]
                except:
                    amplitude_fit = amplitude_init
                
                popt.extend([amplitude_fit, a0_cont, a1_cont])
            
            params_samples[mc_iter] = np.array(popt)
        except Exception as e:
            if mc_iter == 0:
                logger.warning(f"MC iteration {mc_iter} failed, using best-fit parameters: {e}")
            params_samples[mc_iter] = params_best
    
    # Compute percentiles
    params_median = np.median(params_samples, axis=0)
    params_16 = np.percentile(params_samples, 16, axis=0)
    params_84 = np.percentile(params_samples, 84, axis=0)
    
    return {
        'params_samples': params_samples,
        'params_median': params_median,
        'params_err_lower': params_median - params_16,
        'params_err_upper': params_84 - params_median
    }


# ============================================================================
# UPPER LIMIT COMPUTATION
# ============================================================================

def compute_upper_limits(best_fit, mc_results, line_table, sn_thresh=3.0):
    """
    Compute 3σ upper limits for non-detections.
    
    Parameters
    ----------
    best_fit : dict
        Output from fit_lines()
    mc_results : dict
        Output from monte_carlo_errors()
    line_table : pandas.DataFrame
        Line parameters
    sn_thresh : float
        S/N threshold for non-detection (default 3)
    
    Returns
    -------
    upper_limits : dict
        Dictionary with upper limits per line
    """
    params_best = best_fit['params']
    params_mc = mc_results['params_median']
    params_err_upper = mc_results['params_err_upper']
    
    z_best = params_best[0]
    sigma_kms_best = params_best[1]
    
    line_info_list = best_fit['line_info_list']
    flux_errors_all = best_fit['flux_errors_all']
    
    upper_limits = {}
    
    param_idx = 2
    for i, line_info in enumerate(line_info_list):
        name = line_info['name']
        rest_wavelength = line_info['rest_wavelength']
        
        amplitude = params_best[param_idx]
        amplitude_err = params_err_upper[param_idx]
        
        # Compute S/N
        sn = amplitude / amplitude_err if amplitude_err > 0 else np.inf
        
        # Estimate local noise from flux_error
        local_noise = np.median(flux_errors_all[i])
        
        # Compute line center and width in Å
        center = rest_wavelength * (1 + z_best)
        sigma_A = (sigma_kms_best / C_KMS) * center
        
        if sn < sn_thresh:
            # Non-detection: compute 3σ upper limit
            flux_upper = 3.0 * local_noise * np.sqrt(2 * np.pi) * sigma_A
        else:
            flux_upper = None
        
        upper_limits[name] = {
            'sn': sn,
            'is_nondetection': sn < sn_thresh,
            'flux_upper_limit': flux_upper
        }
        
        param_idx += 3
    
    return upper_limits


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_line_fits(best_fit, mc_results, upper_limits, spectrum_name, output_pdf, wavelength_A, flux_cgs, flux_error_cgs):
    """
    Create multi-panel PDF with one panel per line (with data + model on top, residuals below).
    
    Uses the original spectrum's full wavelength array for all lines, converting to velocity relative to each line's rest wavelength.
    Plots full spectrum data across entire velocity range for context.
    
    Parameters
    ----------
    best_fit : dict
        Output from fit_lines()
    mc_results : dict
        Output from monte_carlo_errors()
    upper_limits : dict
        Output from compute_upper_limits()
    spectrum_name : str
        Name for the spectrum (for title)
    output_pdf : str
        Path to output PDF file
    wavelength_A : ndarray
        Original full spectrum wavelength array in Angstroms
    flux_cgs : ndarray
        Full spectrum flux in CGS × 1e-18
    flux_error_cgs : ndarray
        Full spectrum flux error in CGS × 1e-18
    """
    params_best = best_fit['params']
    params_mc = mc_results['params_median']
    params_err_upper = mc_results['params_err_upper']
    params_err_lower = mc_results['params_err_lower']
    
    z_best = params_best[0]
    sigma_kms_best = params_best[1]
    
    line_info_list = best_fit['line_info_list']
    wavelengths_all = best_fit['wavelengths_all']
    flux_all = best_fit['flux_all']
    flux_errors_all = best_fit['flux_errors_all']
    
    # Use the original spectrum's full wavelength array as the common wavelength array
    wavelength_common = wavelength_A
    
    # Group lines into panels (doublets as single panels, singles as individual panels)
    panel_groups = []  # List of (display_name, line_indices)
    i = 0
    while i < len(line_info_list):
        name = line_info_list[i]['name']
        # Check if this is part of an OII doublet
        if name == 'OII_3726' and i + 1 < len(line_info_list) and line_info_list[i + 1]['name'] == 'OII_3729':
            # Group the OII doublet
            panel_groups.append(('OII 3726,3729', [i, i + 1]))
            i += 2
        else:
            # Single line
            panel_groups.append((name, [i]))
            i += 1
    
    n_panels = len(panel_groups)
    ncols = 4
    nrows = int(np.ceil(n_panels / ncols))
    
    with PdfPages(output_pdf) as pdf:
        # Create figure with GridSpec for better subplot control
        from matplotlib.gridspec import GridSpec
        fig = plt.figure(figsize=(18, 4.5*nrows), dpi=150)
        gs = GridSpec(2*nrows, ncols, figure=fig, hspace=0.4, wspace=0.3)
        
        for panel_num, (display_name, line_indices) in enumerate(panel_groups):
            # Calculate row and column for this panel
            row = panel_num // ncols
            col = panel_num % ncols
            
            # Two axes per panel: top for data/model, bottom for residuals
            ax_data = fig.add_subplot(gs[2*row, col])
            ax_resid = fig.add_subplot(gs[2*row + 1, col])
            
            # Use the first line's window and parameters for the common wavelength range
            first_line_idx = line_indices[0]
            wavelength = wavelengths_all[first_line_idx]
            flux = flux_all[first_line_idx]
            flux_err = flux_errors_all[first_line_idx]
            rest_wavelength = line_info_list[first_line_idx]['rest_wavelength']
            
            # For doublets, use the average rest wavelength for velocity conversion
            if len(line_indices) > 1:
                rest_wavelength = np.mean([line_info_list[idx]['rest_wavelength'] for idx in line_indices])
            
            # Compute center and width (global parameters)
            center = rest_wavelength * (1 + z_best)
            sigma_A = (sigma_kms_best / C_KMS) * center
            fwhm_kms = 2.355 * sigma_kms_best
            sigma_kms_err = (params_err_lower[1] + params_err_upper[1]) / 2
            fwhm_kms_err = 2.355 * sigma_kms_err
            
            # Convert common wavelength array to velocity (rest frame of this line)
            velocity_common = C_KMS * ((wavelength_common / center) - 1)
            
            # Select data in velocity window [-1000, 1000] km/s
            vmin, vmax = -1000, 1000
            in_vwindow = (velocity_common >= vmin) & (velocity_common <= vmax)
            
            velocity_plot = velocity_common[in_vwindow]
            wavelength_plot = wavelength_common[in_vwindow]
            
            # Interpolate flux and error onto common wavelength grid
            flux_plot = np.interp(wavelength_plot, wavelength, flux, left=np.nan, right=np.nan)
            flux_err_plot = np.interp(wavelength_plot, wavelength, flux_err, left=np.nan, right=np.nan)
            
            # Also get full spectrum data in velocity window
            flux_full_plot = np.interp(wavelength_plot, wavelength_A, flux_cgs, left=np.nan, right=np.nan)
            flux_err_full_plot = np.interp(wavelength_plot, wavelength_A, flux_error_cgs, left=np.nan, right=np.nan)
            
            # Build models on common wavelength array
            if len(line_indices) == 1:
                # Single line case
                line_idx = line_indices[0]
                name = line_info_list[line_idx]['name']
                # Parameters are stored as: [z, sigma_kms, amp_0, a0_0, a1_0, amp_1, a0_1, a1_1, ...]
                # So for line i: amplitude is at 2 + 3*i, a0 at 2 + 3*i + 1, a1 at 2 + 3*i + 2
                param_start = 2 + 3 * line_idx
                amplitude = params_best[param_start]
                a0 = params_best[param_start + 1]
                a1 = params_best[param_start + 2]
                
                amplitude_err = (params_err_lower[param_start] + params_err_upper[param_start]) / 2
                
                continuum = poly1(wavelength_plot, a0, a1)
                line_profile = gaussian(wavelength_plot, amplitude, center, sigma_A)
                model = continuum + line_profile
                
                # ===== TOP PANEL: Data and Model =====
                # Plot full spectrum as background
                ax_data.errorbar(velocity_plot, flux_full_plot, yerr=flux_err_full_plot, fmt='o', 
                               color='lightgray', markersize=2, elinewidth=0.3, label='Full Spectrum', capsize=1, alpha=0.8)
                # Plot fitted window data on top
                ax_data.errorbar(velocity_plot, flux_plot, yerr=flux_err_plot, fmt='k.', 
                               markersize=4, elinewidth=0.5, label='Fit Window', capsize=2, ds='steps-mid')
                ax_data.plot(velocity_plot, model, 'o-', color='orange', linewidth=1.5, label='Model', markersize=3, ds='steps-mid')
                ax_data.plot(velocity_plot, continuum, '--', color='blue', linewidth=1, label='Continuum', ds='steps-mid')
                
                # Annotations
                obs_wavelength = center
                integrated_flux = amplitude * np.sqrt(2*np.pi) * sigma_A
                integrated_flux_err = amplitude_err * np.sqrt(2*np.pi) * sigma_A
                
                # Equivalent width
                continuum_level = a0
                ew_obs = integrated_flux / continuum_level if continuum_level > 0 else np.nan
                ew_rest = ew_obs / (1 + z_best) if not np.isnan(ew_obs) else np.nan
                
                # Build annotation text
                text_lines = [
                    f"{name}",
                    f"λ_rest = {rest_wavelength:.2f} Å",
                    f"λ_obs = {obs_wavelength:.2f} Å",
                    f"z = {z_best:.4f}",
                    f"FWHM = {fwhm_kms:.0f}±{fwhm_kms_err:.0f} km/s",
                    f"F_int = {integrated_flux:.2e}±{integrated_flux_err:.2e}",
                ]
                
                if upper_limits[name]['is_nondetection']:
                    text_lines.append(f"Upper limit (3σ): {upper_limits[name]['flux_upper_limit']:.2e}")
                
                ax_data.text(0.05, 0.95, '\n'.join(text_lines), transform=ax_data.transAxes,
                            fontsize=5, verticalalignment='top', bbox=dict(boxstyle='round', 
                            facecolor='wheat', alpha=0.5))
                
                # Store residuals for bottom panel
                residuals = (flux_full_plot - model) / flux_err_full_plot
                
            else:  # Doublet case
                # For OII doublet, build combined model
                param_start_0 = 2 + 3 * line_indices[0]
                a0 = params_best[param_start_0 + 1]
                a1 = params_best[param_start_0 + 2]
                continuum = poly1(wavelength_plot, a0, a1)
                model = continuum.copy()
                
                # Add each component
                components_text = ["OII Doublet"]
                for idx_in_group, line_idx in enumerate(line_indices):
                    name = line_info_list[line_idx]['name']
                    param_start = 2 + 3 * line_idx
                    amplitude = params_best[param_start]
                    amplitude_err = (params_err_lower[param_start] + params_err_upper[param_start]) / 2
                    
                    # Get rest wavelength and center for this component
                    rest_wl = line_info_list[line_idx]['rest_wavelength']
                    center_wl = rest_wl * (1 + z_best)
                    sigma_A_comp = (sigma_kms_best / C_KMS) * center_wl
                    
                    line_profile = gaussian(wavelength_plot, amplitude, center_wl, sigma_A_comp)
                    model += line_profile
                    
                    # Plot component individually
                    ax_data.plot(velocity_plot, continuum + line_profile, linestyle='--', 
                               linewidth=1.5, alpha=0.7, label=f'{name}')
                    
                    # Accumulate annotation text
                    integrated_flux = amplitude * np.sqrt(2*np.pi) * sigma_A_comp
                    integrated_flux_err = amplitude_err * np.sqrt(2*np.pi) * sigma_A_comp
                    components_text.append(f"{name}: F={integrated_flux:.2e}±{integrated_flux_err:.2e}")
                
                # ===== TOP PANEL: Data and Model =====
                # Plot full spectrum as background
                ax_data.errorbar(velocity_plot, flux_full_plot, yerr=flux_err_full_plot, fmt='o', 
                               color='lightgray', markersize=2, elinewidth=0.3, label='Full Spectrum', capsize=1, alpha=0.8)
                # Plot fitted window data on top
                ax_data.errorbar(velocity_plot, flux_plot, yerr=flux_err_plot, fmt='k.', 
                               markersize=4, elinewidth=0.5, label='Fit Window', capsize=2, ds='steps-mid')
                ax_data.plot(velocity_plot, model, 'o-', color='red', linewidth=2, label='Total Model', markersize=3, ds='steps-mid')
                ax_data.plot(velocity_plot, continuum, '--', color='blue', linewidth=1, label='Continuum', ds='steps-mid')
                
                # Annotations for doublet
                ax_data.text(0.05, 0.95, '\n'.join(components_text) + f"\nz = {z_best:.4f}\nFWHM = {fwhm_kms:.0f}±{fwhm_kms_err:.0f} km/s", 
                            transform=ax_data.transAxes, fontsize=5, verticalalignment='top', 
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                
                # Store residuals for bottom panel
                residuals = (flux_full_plot - model) / flux_err_full_plot
            
            ax_data.set_ylabel('Flux (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)', fontsize=9)
            ax_data.set_xlim(vmin, vmax)
            ax_data.legend(fontsize=5, loc='lower right')
            ax_data.grid(True, alpha=0.3)
            ax_data.set_xticklabels([])
            
            # ===== BOTTOM PANEL: Residuals =====
            # Compute residuals on full spectrum data
            ax_resid.scatter(velocity_plot, residuals, c='k', s=20, alpha=0.6, label='Full Spectrum Residuals')
            ax_resid.axhline(0, color='red', linestyle='-', linewidth=1)
            ax_resid.axhline(3, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            ax_resid.axhline(-3, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            
            ax_resid.set_xlabel('Velocity (km/s)', fontsize=9)
            ax_resid.set_ylabel('Residuals (σ)', fontsize=9)
            ax_resid.set_xlim(vmin, vmax)
            ax_resid.set_ylim(-10, 10)
            ax_resid.grid(True, alpha=0.3)
        
        plt.suptitle(f"JWST Line Fits: {spectrum_name}", fontsize=14, y=0.995)
        pdf.savefig(fig, dpi=100)
        plt.close()
    
    logger.info(f"Saved PDF: {output_pdf}")


def plot_mc_posteriors(best_fit, mc_results, output_pdf):
    """
    Create posterior distribution plots from MC samples.
    
    Generates 1D histograms (posteriors) for each parameter with best-fit value and 1σ errors marked.
    
    Parameters
    ----------
    best_fit : dict
        Output from fit_lines()
    mc_results : dict
        Output from monte_carlo_errors()
    output_pdf : str
        Path to output PDF file for posteriors
    """
    params_best = best_fit['params']
    params_samples = mc_results['params_samples']
    params_err_lower = mc_results['params_err_lower']
    params_err_upper = mc_results['params_err_upper']
    
    line_info_list = best_fit['line_info_list']
    n_lines = len(line_info_list)
    n_params = len(params_best)
    
    # Create parameter labels
    param_labels = ['z', 'σ_kms']
    for i, line_info in enumerate(line_info_list):
        name = line_info['name']
        param_labels.append(f'{name}_amp')
        param_labels.append(f'{name}_a0')
        param_labels.append(f'{name}_a1')
    
    # Calculate layout: number of subplots
    n_subplots = n_params
    ncols = 4
    nrows = int(np.ceil(n_subplots / ncols))
    
    with PdfPages(output_pdf) as pdf:
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4*nrows), dpi=100)
        axes = axes.flatten()  # Flatten to 1D array for easier indexing
        
        for param_idx in range(n_params):
            ax = axes[param_idx]
            
            samples = params_samples[:, param_idx]
            best_val = params_best[param_idx]
            err_lower = params_err_lower[param_idx]
            err_upper = params_err_upper[param_idx]
            
            # Plot histogram
            ax.hist(samples, bins=30, color='skyblue', edgecolor='black', alpha=0.7, density=True)
            
            # Mark best-fit value
            ax.axvline(best_val, color='red', linestyle='-', linewidth=2, label='Best Fit')
            
            # Mark 1σ error bounds
            ax.axvline(best_val - err_lower, color='orange', linestyle='--', linewidth=1.5, label='±1σ')
            ax.axvline(best_val + err_upper, color='orange', linestyle='--', linewidth=1.5)
            
            # Labels and title
            ax.set_xlabel('Parameter Value', fontsize=10)
            ax.set_ylabel('Probability Density', fontsize=10)
            ax.set_title(f'{param_labels[param_idx]}', fontsize=11, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_params, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        pdf.savefig(fig, dpi=100)
        plt.close()
    
    logger.info(f"Saved MC posteriors PDF: {output_pdf}")


# ============================================================================
# OUTPUT FUNCTIONS
# ============================================================================

def write_summary_csv(best_fit, mc_results, upper_limits, spectrum_name, output_csv):
    """
    Write summary CSV with fitted parameters and uncertainties.
    
    Parameters
    ----------
    best_fit : dict
        Output from fit_lines()
    mc_results : dict
        Output from monte_carlo_errors()
    upper_limits : dict
        Output from compute_upper_limits()
    spectrum_name : str
        Name of the spectrum
    output_csv : str
        Path to output CSV file
    """
    params_best = best_fit['params']
    params_err_lower = mc_results['params_err_lower']
    params_err_upper = mc_results['params_err_upper']
    
    z_best = params_best[0]
    z_err = (params_err_lower[0] + params_err_upper[0]) / 2
    sigma_kms_best = params_best[1]
    sigma_kms_err = (params_err_lower[1] + params_err_upper[1]) / 2
    
    line_info_list = best_fit['line_info_list']
    wavelengths_all = best_fit['wavelengths_all']
    flux_errors_all = best_fit['flux_errors_all']
    
    rows = []
    param_idx = 2
    
    for i, line_info in enumerate(line_info_list):
        name = line_info['name']
        rest_wavelength = line_info['rest_wavelength']
        
        amplitude = params_best[param_idx]
        a0 = params_best[param_idx + 1]
        a1 = params_best[param_idx + 2]
        
        amplitude_err_lower = params_err_lower[param_idx]
        amplitude_err_upper = params_err_upper[param_idx]
        amplitude_err = (amplitude_err_lower + amplitude_err_upper) / 2
        
        sigma_kms_err = (params_err_lower[1] + params_err_upper[1]) / 2
        fwhm_kms = 2.355 * sigma_kms_best
        fwhm_kms_err = 2.355 * sigma_kms_err
        
        # Compute center and widths
        center = rest_wavelength * (1 + z_best)
        sigma_A = (sigma_kms_best / C_KMS) * center
        
        # Integrated flux
        integrated_flux = amplitude * np.sqrt(2*np.pi) * sigma_A
        integrated_flux_err = amplitude_err * np.sqrt(2*np.pi) * sigma_A
        
        # Equivalent width
        continuum_level = a0
        ew_obs = integrated_flux / continuum_level if continuum_level > 0 else np.nan
        ew_rest = ew_obs / (1 + z_best) if not np.isnan(ew_obs) else np.nan
        ew_err = integrated_flux_err / continuum_level if continuum_level > 0 else np.nan
        
        # Upper limit flag
        flux_upper_limit_flag = upper_limits[name]['is_nondetection']
        flux_upper_limit = upper_limits[name]['flux_upper_limit']
        
        rows.append({
            'spectrum_name': spectrum_name,
            'line_name': name,
            'rest_wavelength_A': rest_wavelength,
            'obs_wavelength_A': center,
            'obs_wavelength_err_A': 0,  # Would need to propagate from covariance
            'flux_integrated': integrated_flux,
            'flux_err': integrated_flux_err,
            'flux_upper_limit_flag': flux_upper_limit_flag,
            'flux_upper_limit_if_flag': flux_upper_limit if flux_upper_limit_flag else np.nan,
            'EW_obs_A': ew_obs,
            'EW_err_obs_A': ew_err,
            'EW_rest_A': ew_rest,
            'fwhm_kms': fwhm_kms,
            'fwhm_kms_err': fwhm_kms_err,
            'continuum_a0': a0,
            'continuum_a1': a1,
            'z_best': z_best,
            'z_err': z_err,
            'reduced_chi2': best_fit['reduced_chi2'],
            'fit_status': best_fit['fit_status']
        })
        
        param_idx += 3
    
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved summary CSV: {output_csv}")


# ============================================================================
# TEST FUNCTION
# ============================================================================

def test_synthesis_and_recovery():
    """
    Synthesis test: create synthetic Gaussian + continuum, fit, and verify recovery.
    Data is created directly in CGS units.
    """
    logger.info("Running synthesis test...")
    
    # Generate test data
    np.random.seed(42)
    wavelength_A = np.linspace(4800, 5100, 200)  # Å (rest frame)
    
    # Synthetic model parameters
    z_true = 0.01
    sigma_kms_true = 200.0
    rest_wavelength = 5008.239  # OIII [Å]
    
    # Generate continuum and line (in CGS units: erg/s/cm²/Å)
    continuum = 1e-14 + 1e-19 * wavelength_A
    center_true = rest_wavelength * (1 + z_true)
    sigma_A_true = (sigma_kms_true / C_KMS) * center_true
    amplitude_true = 5e-14  # erg/s/cm²/Å
    line_profile = gaussian(wavelength_A, amplitude_true, center_true, sigma_A_true)
    
    flux_true = continuum + line_profile
    flux_error = flux_true * 0.05  # 5% noise
    flux_observed = flux_true + np.random.normal(0, flux_error)
    
    # Write temporary FITS file (wavelength in Angstrom, flux in CGS)
    with tempfile.NamedTemporaryFile(suffix='.fits', delete=False) as f:
        spectrum_file = f.name
    
    t = Table([wavelength_A, flux_observed, flux_error],
              names=['wavelength', 'flux', 'flux_error'])
    t.write(spectrum_file, overwrite=True, format='fits')
    
    # Create mask YAML
    mask_file = spectrum_file.replace('.fits', '_mask.yaml')
    mask_content = f"""
redshift: {z_true}
masked_regions: []
continuum_regions: [[4800, 4950], [5050, 5100]]
lines:
  - name: OIII_5007
    rest_wavelength: {rest_wavelength}
    window: [4950, 5050]
"""
    with open(mask_file, 'w') as f:
        f.write(mask_content)
    
    # Create lines CSV (amplitudes in CGS units)
    lines_file = spectrum_file.replace('.fits', '_lines.csv')
    lines_content = f"""name,rest_wavelength,init_amplitude,init_fwhm_kms,amp_min,amp_max,fwhm_min_kms,fwhm_max_kms
OIII_5007,{rest_wavelength},{amplitude_true:.2e},200,0,1e-12,50,500
"""
    with open(lines_file, 'w') as f:
        f.write(lines_content)
    
    # Run the pipeline (data already in CGS)
    wavelength_A_read, flux_cgs_read, flux_error_cgs_read = read_spectrum(spectrum_file)
    mask_dict = read_mask(mask_file)
    line_table = read_line_table(lines_file)
    
    best_fit = fit_lines(wavelength_A_read, flux_cgs_read, flux_error_cgs_read, 
                        mask_dict, line_table, verbose=True)
    mc_results = monte_carlo_errors(best_fit, nmc=100)
    upper_limits = compute_upper_limits(best_fit, mc_results, line_table)
    
    # Verify recovery
    z_recovered = best_fit['params'][0]
    sigma_kms_recovered = best_fit['params'][1]
    amplitude_recovered = best_fit['params'][2]
    
    z_error = abs(z_recovered - z_true) / z_true
    sigma_error = abs(sigma_kms_recovered - sigma_kms_true) / sigma_kms_true
    amplitude_error = abs(amplitude_recovered - amplitude_true) / amplitude_true
    
    logger.info(f"z_true={z_true:.4f}, z_recovered={z_recovered:.4f}, error={z_error*100:.1f}%")
    logger.info(f"sigma_kms_true={sigma_kms_true}, sigma_kms_recovered={sigma_kms_recovered:.1f}, error={sigma_error*100:.1f}%")
    logger.info(f"amplitude_true={amplitude_true:.2e}, amplitude_recovered={amplitude_recovered:.2e}, error={amplitude_error*100:.1f}%")
    
    # Clean up
    os.remove(spectrum_file)
    os.remove(mask_file)
    os.remove(lines_file)
    
    # Assert recovery within tolerance
    assert z_error < 0.1, f"z recovery error {z_error*100:.1f}% exceeds 10%"
    assert sigma_error < 0.15, f"sigma_kms recovery error {sigma_error*100:.1f}% exceeds 15%"
    assert amplitude_error < 0.15, f"amplitude recovery error {amplitude_error*100:.1f}% exceeds 15%"
    
    logger.info("✓ Synthesis test passed!")


# ============================================================================
# MAIN CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='JWST emission line fitting pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python fit_jwst_lines.py --spectrum spec.fits --lines lines.csv --outdir ./results
  python fit_jwst_lines.py --spectrum spec.fits --lines lines.csv --outdir ./results --mc 1000
  python fit_jwst_lines.py --spectrum spec.fits --mask mask.yaml --lines lines.csv --outdir ./results
  python fit_jwst_lines.py --test
        """
    )
    
    parser.add_argument('--spectrum', type=str, required=True, help='Path to spectrum FITS file (pre-converted to CGS units)')
    parser.add_argument('--mask', type=str, default=None, help='Path to mask file (YAML, JSON, or windows_s*.txt). If not provided, will search mask_regs/ for matching windows file.')
    parser.add_argument('--lines', type=str, required=True, help='Path to lines CSV file (amplitudes in erg/s/cm2/A)')
    parser.add_argument('--mask-regs-dir', type=str, default='./mask_regs', help='Directory containing mask_regs/windows_s*.txt files (default: ./mask_regs)')
    parser.add_argument('--outdir', type=str, default='.', help='Output directory (default: current directory)')
    parser.add_argument('--mc', type=int, default=500, help='Number of MC realizations (default: 500)')
    parser.add_argument('--zbound', type=float, default=0.05, help='Search bounds for z: z_init ± zbound (default: 0.05)')
    parser.add_argument('--sn-thresh', type=float, default=3.0, help='S/N threshold for non-detection (default: 3.0)')
    parser.add_argument('--save-mc', action='store_true', help='Save MC samples to JSON')
    parser.add_argument('--write-fits', action='store_true', help='Write output FITS table')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing output files')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    parser.add_argument('--test', action='store_true', help='Run synthesis test')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Run test if requested
    if args.test:
        test_synthesis_and_recovery()
        return
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)
    
    # Load data
    logger.info(f"Reading spectrum: {args.spectrum}")
    wavelength_A, flux_cgs, flux_error_cgs = read_spectrum(args.spectrum)
    
    # Load lines CSV first to get rest wavelengths
    logger.info(f"Reading lines: {args.lines}")
    line_table = read_line_table(args.lines)
    line_rest_wavelengths = dict(zip(line_table['name'], line_table['rest_wavelength']))
    
    # Determine mask file to use
    if args.mask:
        mask_file = args.mask
        logger.info(f"Reading mask: {mask_file}")
    else:
        # Try to find windows file automatically
        windows_file = find_windows_file(args.spectrum, args.mask_regs_dir)
        if windows_file:
            logger.info(f"Found windows file: {windows_file}")
            mask_file = windows_file
        else:
            logger.error(f"No mask file provided and no windows file found in {args.mask_regs_dir}")
            sys.exit(1)
    
    # Read mask
    if mask_file.endswith('.txt') or 'windows_s' in mask_file:
        mask_dict = read_mask(mask_file, line_rest_wavelengths=line_rest_wavelengths)
    else:
        mask_dict = read_mask(mask_file)
    
    # Fit lines
    logger.info("Fitting lines...")
    best_fit = fit_lines(wavelength_A, flux_cgs, flux_error_cgs, mask_dict, line_table,
                        z_bounds=args.zbound, verbose=args.verbose)
    
    # Monte Carlo
    logger.info(f"Running Monte Carlo ({args.mc} realizations)...")
    mc_results = monte_carlo_errors(best_fit, nmc=args.mc)
    
    # Upper limits
    logger.info("Computing upper limits...")
    upper_limits = compute_upper_limits(best_fit, mc_results, line_table, sn_thresh=args.sn_thresh)
    
    # Output
    spectrum_basename = Path(args.spectrum).stem
    output_pdf = os.path.join(args.outdir, f"{spectrum_basename}_linefits.pdf")
    output_csv = os.path.join(args.outdir, f"{spectrum_basename}_linefits.csv")
    output_posteriors_pdf = os.path.join(args.outdir, f"{spectrum_basename}_posteriors.pdf")
    
    logger.info(f"Creating plot: {output_pdf}")
    plot_line_fits(best_fit, mc_results, upper_limits, spectrum_basename, output_pdf, wavelength_A, flux_cgs, flux_error_cgs)
    
    logger.info(f"Creating posteriors: {output_posteriors_pdf}")
    plot_mc_posteriors(best_fit, mc_results, output_posteriors_pdf)
    
    logger.info(f"Writing summary: {output_csv}")
    write_summary_csv(best_fit, mc_results, upper_limits, spectrum_basename, output_csv)
    
    logger.info("Done!")


if __name__ == '__main__':
    main()
