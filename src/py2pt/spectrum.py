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
    mass : np.float
        Molecular masses, float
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
    n_freqs = n_frames // 2 + 1  # for rfft
    fft_normalization = dt / n_frames
    tdos_sum = np.zeros(n_freqs)
    if FILTERING:
        window = np.blackman(n_frames)
    else:
        window = np.ones(n_frames)
    for k in range(n_dim):
        windowed_signal = vt[:, k] * window
        fft_result = np.fft.rfft(windowed_signal)
        power_raw = np.abs(fft_result)**2
        power_norm = power_raw*fft_normalization/np.mean(window**2)
        tdos_sum += power_norm * molecule_mass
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
    n_freqs = n_frames // 2 + 1  # for rfft
    fft_normalization = dt / n_frames
    vdos_sum = np.zeros(n_freqs)
    if FILTERING:
        window = np.blackman(n_frames)
    else:
        window = np.ones(n_frames)
    for j in range(n_atoms):
        for k in range(n_dim):
            windowed_signal = vel[:, j, k] * window
            fft_result = np.fft.rfft(windowed_signal)
            power_raw = np.abs(fft_result)**2
            power_norm = power_raw*fft_normalization/np.mean(window**2)
            vdos_sum += power_norm * masses[j]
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
        
    n_freqs = n_frames // 2 + 1
    fft_normalization = dt / n_frames
    if FILTERING:
        window = np.blackman(n_frames)
    else:
        window = np.ones(n_frames)
    
    rDOS_sum = np.zeros(n_freqs)
    # omega is already inertia-weighted (anguv = omega * sqrt(I)), so no additional scaling
    for k in range(n_dim):
        windowed_signal = omega[:, k] * window
        fft_result = np.fft.rfft(windowed_signal)
        power_raw = np.abs(fft_result) ** 2
        power_norm = power_raw * fft_normalization/np.mean(window**2)
        rDOS_sum += power_norm
    freqs = np.fft.rfftfreq(n_frames, d=dt)
    if FILTERING:
        rDOS_sum = savgol_filter(rDOS_sum, window_length=filter_window, polyorder=3)
    rDOS_sum = rDOS_sum * 2/(kB*temperature) * conv1
    return freqs, rDOS_sum 