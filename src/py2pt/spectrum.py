# spectrum.py

import numpy as np
from tqdm import tqdm
from scipy.signal import savgol_filter

from .constants import *


def translational_density_of_states(vt, molecule_mass, dt, temperature, FILTERING=False, filter_window=5):
    """
    Compute the mass-weighted power spectrum of a velocity array.
    
    Parameters
    ----------
    vt : np.ndarray
        Translational (center of mass) velocity array, shape (n_frames, 3)
    molecule_mass : float
        Molecular mass
    dt : float
        Time step between frames in ps
    temperature : float
        Temperature in K
    FILTERING : bool, optional
        Whether to apply Blackman window and Savitsky-Golay filtering
    filter_window : int, optional
        Window size for Savitsky-Golay filter if FILTERING is True
        
    Returns
    -------
    freqs : np.ndarray
        Frequency array
    tdos_sum : np.ndarray
        Density of states array
    """
    conv1 = angstrom**2 * amu / eV / ps**2
    n_frames, n_dim = vt.shape
    fft_normalization = dt / n_frames
    
    if FILTERING:
        window = np.blackman(n_frames)
    else:
        window = np.ones(n_frames)
    
    # Vectorized FFT: window all 3 components at once
    windowed = vt * window[:, None]  # (n_frames, 3)
    fft_results = np.fft.rfft(windowed, axis=0)  # (n_freqs, 3)
    power = np.abs(fft_results)**2  # (n_freqs, 3)
    
    # Sum over components, weight by mass
    tdos_sum = np.sum(power, axis=1) * fft_normalization / np.mean(window**2) * molecule_mass
    
    freqs = np.fft.rfftfreq(n_frames, d=dt)
    if FILTERING:
        tdos_sum = savgol_filter(tdos_sum, window_length=filter_window, polyorder=3)
    tdos_sum = tdos_sum * 2/(kB*temperature) * conv1
    return freqs, tdos_sum


def vibrational_density_of_states(vel, masses, dt, temperature, FILTERING=False, filter_window=5):
    """
    Compute the mass-weighted power spectrum of a velocity array.
    
    Parameters
    ----------
    vel : np.ndarray
        Velocity array, shape (n_frames, n_atoms, 3)
    masses : np.ndarray
        Atom masses, shape (n_atoms,)
    dt : float
        Time step between frames in ps
    temperature : float
        Temperature in K
    FILTERING : bool, optional
        Whether to apply Blackman window and Savitsky-Golay filtering
    filter_window : int, optional
        Window size for Savitsky-Golay filter if FILTERING is True
        
    Returns
    -------
    freqs : np.ndarray
        Frequency array
    vdos_sum : np.ndarray
        Density of states array
    """
    conv1 = angstrom**2 * amu / eV / ps**2
    n_frames, n_atoms, n_dim = vel.shape
    fft_normalization = dt / n_frames
    
    if FILTERING:
        window = np.blackman(n_frames)
    else:
        window = np.ones(n_frames)
    
    # Vectorized FFT: window all signals at once
    windowed = vel * window[:, None, None]  # (n_frames, n_atoms, 3)
    fft_results = np.fft.rfft(windowed, axis=0)  # (n_freqs, n_atoms, 3)
    power = np.abs(fft_results)**2  # (n_freqs, n_atoms, 3)
    
    # Weight by masses and sum over atoms and dimensions
    power_norm = power * fft_normalization / np.mean(window**2)
    vdos_sum = np.sum(power_norm * masses[None, :, None], axis=(1, 2))  # (n_freqs,)
    
    freqs = np.fft.rfftfreq(n_frames, d=dt)
    if FILTERING:
        vdos_sum = savgol_filter(vdos_sum, window_length=filter_window, polyorder=3)
    vdos_sum = vdos_sum * 2/(kB*temperature) * conv1
    return freqs, vdos_sum


def rotational_density_of_states(omega, I_lk, dt, temperature, FILTERING=False, filter_window=5):
    """
    Compute the rotational density of states rDOS_sum(nu) from inertia-weighted
    angular velocities for a single molecule.
    
    The angular velocity input is expected to be the inertia-weighted quantity
    anguv = Σ_k pomega[k] · evt[i][k] · sqrt(I_k), as used in the reference
    implementation (Gong, J. Chem. Phys. 139, 2013). This ensures ⟨anguv²⟩ = kB·T
    for each component, so the FFT power spectrum directly gives the DoS without
    additional sqrt(I) scaling.
    
    Parameters
    ----------
    omega : np.ndarray
        Inertia-weighted angular velocities (anguv) with shape (n_frames, 3)
    I_lk : np.ndarray
        Principal moments of inertia — either shape (3,) for fixed values
        or (n_frames, 3) for the full time series (kept for API compatibility,
        no longer used in the computation)
    dt : float 
        Time step between frames in ps
    temperature : float
        Temperature in K
    FILTERING : bool, optional
        Whether to apply Blackman window
    filter_window : int, optional
        Window size for Savitsky-Golay filter
        
    Returns
    -------
    freqs : np.ndarray
        Frequency array
    rDOS_sum : np.ndarray
        Rotational density of states
        
    Raises
    ------
    ValueError
        If omega has wrong shape
    """
    conv1 = angstrom**2 * amu / eV / ps**2
    n_frames, n_dim = omega.shape
    
    if omega.ndim != 2:
        raise ValueError("omega must have shape (n_frames, 3) for single molecule")
    if n_dim != 3:
        raise ValueError("omega must have 3 components")
        
    fft_normalization = dt / n_frames
    
    if FILTERING:
        window = np.blackman(n_frames)
    else:
        window = np.ones(n_frames)
    
    # Vectorized FFT: window all 3 components at once
    windowed = omega * window[:, None]  # (n_frames, 3)
    fft_results = np.fft.rfft(windowed, axis=0)  # (n_freqs, 3)
    power = np.abs(fft_results)**2  # (n_freqs, 3)
    
    # Sum over components
    rDOS_sum = np.sum(power, axis=1) * fft_normalization / np.mean(window**2)
    
    freqs = np.fft.rfftfreq(n_frames, d=dt)
    if FILTERING:
        rDOS_sum = savgol_filter(rDOS_sum, window_length=filter_window, polyorder=3)
    rDOS_sum = rDOS_sum * 2/(kB*temperature) * conv1
    return freqs, rDOS_sum
