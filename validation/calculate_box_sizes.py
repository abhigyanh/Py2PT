#!/usr/bin/env python3
"""Calculate box sizes for SPC water phase points and prepare solvate commands."""

import numpy as np
import os
import shutil
import subprocess

# Constants
n_molecules = 512
mw_spce = 18.01528  # g/mol
avogadro = 6.022e23  # mol^-1
mass_per_molecule = mw_spce / avogadro  # g
mass_total = n_molecules * mass_per_molecule  # g

# Phase points from table2.png (liquid phase only)
phase_points = [
    (273.16, 0.9998),
    (285.15, 0.9993),
    (313.15, 0.9925),
    (333.15, 0.9833),
    (353.15, 0.9718),
    (373.15, 0.9579),
    (423.15, 0.9166),
    (473.15, 0.8651),
    (523.15, 0.7994),
    (573.15, 0.7128),
    (613.15, 0.6105),
    (633.15, 0.5283),
    (647.29, 0.3170),
]

base_dir = "/home/abhi/Projects/Py2PT/validation/SPC-512"
vlcurve_dir = "/home/abhi/Projects/Py2PT/validation/SPC-VLcurve"

print("Calculating box sizes and preparing solvate commands...")
print("=" * 80)

for T, rho in phase_points:
    # Calculate box size
    # rho = mass / volume => volume = mass / rho
    # volume in cm^3, then convert to nm^3 (1 cm^3 = 1e21 nm^3)
    volume_cm3 = mass_total / rho  # cm^3
    volume_nm3 = volume_cm3 * 1e21  # nm^3
    box_nm = volume_nm3 ** (1/3)
    
    # Directory name
    dir_name = f"T{T:.2f}_rho{rho:.6f}"
    target_dir = os.path.join(vlcurve_dir, dir_name)
    
    print(f"\nT={T:7.2f}K, rho={rho:10.6f} g/cm3")
    print(f"  Box size: {box_nm:.6f} nm (cubic)")
    print(f"  Directory: {target_dir}")
    
    # Generate solvate command
    solvate_cmd = f'gmx solvate -cp solvate.gro -cs spc.gro -o solvate_new.gro -box {box_nm:.6f} {box_nm:.6f} {box_nm:.6f}'
    print(f"  Command: {solvate_cmd}")
