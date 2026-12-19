#!/bin/bash
# Script to set up phase point directories for Py2PT validation

set -e

# Source directory
SRC_DIR="/home/abhi/Projects/Py2PT/validation/SPC-512"

# Phase points (T, rho)
declare -a TEMPS=(273.16 285.15 313.15 333.15 353.15 373.15 423.15 473.15 523.15 573.15 613.15 633.15 647.29)
declare -a RHOS=(0.9998 0.9993 0.9925 0.9833 0.9718 0.9579 0.9166 0.8651 0.7994 0.7128 0.6105 0.5283 0.3170)

for i in "${!TEMPS[@]}"; do
    T=${TEMPS[$i]}
    RHO=${RHOS[$i]}
    
    # Create directory
    DIR_NAME="T${T}_rho${RHO}"
    TARGET_DIR="/home/abhi/Projects/Py2PT/validation/SPC-VLcurve/${DIR_NAME}"
    mkdir -p "${TARGET_DIR}/entropy"
    
    echo "Setting up ${TARGET_DIR}..."
    
    # Copy run scripts and config files (excluding trajectories)
    cp "${SRC_DIR}/config.min.mdp" "${TARGET_DIR}/"
    cp "${SRC_DIR}/config.eq.mdp" "${TARGET_DIR}/"
    cp "${SRC_DIR}/config.prod.mdp" "${TARGET_DIR}/"
    cp "${SRC_DIR}/topol.top" "${TARGET_DIR}/"
    cp "${SRC_DIR}/run-min.sh" "${TARGET_DIR}/"
    cp "${SRC_DIR}/run-eq.sh" "${TARGET_DIR}/"
    cp "${SRC_DIR}/run-prod.sh" "${TARGET_DIR}/"
    cp "${SRC_DIR}/gmx-energy.sh" "${TARGET_DIR}/"
    cp "${SRC_DIR}/SPC.gro" "${TARGET_DIR}/" 2>/dev/null || true  # SPC topology
    
    # Copy entropy config
    cp "${SRC_DIR}/entropy/Py2PT.yml" "${TARGET_DIR}/entropy/"
    
    # Copy run script for py2pt
    cp "${SRC_DIR}/entropy/run-py2pt.sh" "${TARGET_DIR}/entropy/"
    
    # Update temperature in Py2PT.yml
    sed -i "s/temperature: .*/temperature: ${T}/" "${TARGET_DIR}/entropy/Py2PT.yml"
    
    # Update temperature in config files using Python for reliable replacement
    python3 -c "
import sys
T = float('${T}')
files = ['${TARGET_DIR}/config.eq.mdp', '${TARGET_DIR}/config.prod.mdp']
for f in files:
    with open(f, 'r') as fh:
        content = fh.read()
    if 'config.eq.mdp' in f:
        content = content.replace('ref-t                   = 298.15', f'ref-t                   = {T}')
    content = content.replace('ref-t                   = 298.15', f'ref-t                   = {T}')
    with open(f, 'w') as fh:
        fh.write(content)
if 'config.eq.mdp' in files[0]:
    with open(files[0], 'r') as fh:
        content = fh.read()
    content = content.replace('gen-temp                = 298.15', f'gen-temp                = {T}')
    with open(files[0], 'w') as fh:
        fh.write(content)
"
    
    echo "  Done: ${TARGET_DIR}"
done

echo "All phase points set up."
