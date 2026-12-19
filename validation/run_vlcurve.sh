#!/bin/bash
# Run GROMACS workflow and Py2PT analysis for all SPC water phase points

set -e

BASE_DIR="/home/abhi/Projects/Py2PT/validation/SPC-VLcurve"
GMX_SPC="/usr/local/gromacs/share/gromacs/top/spc216.gro"
VENV="/home/abhi/Projects/Py2PT/.venv/bin/activate"

# Phase points: T, rho, box_nm
declare -a TEMPS=(273.16 285.15 313.15 333.15 353.15 373.15 423.15 473.15 523.15 573.15 613.15 633.15 647.29)
declare -a RHOS=(0.9998 0.9993 0.9925 0.9833 0.9718 0.9579 0.9166 0.8651 0.7994 0.7128 0.6105 0.5283 0.3170)
declare -a BOXES=(2.483623 2.484037 2.489697 2.497438 2.507251 2.519320 2.556604 2.606361 2.675893 2.780145 2.927486 3.072061 3.642255)

for i in "${!TEMPS[@]}"; do
    T=${TEMPS[$i]}
    RHO=${RHOS[$i]}
    BOX=${BOXES[$i]}
    
    DIR_NAME="T${T}_rho${RHO}"
    TARGET_DIR="${BASE_DIR}/${DIR_NAME}"
    
    echo "========================================"
    echo "Processing: ${TARGET_DIR}"
    echo "T=${T}K, rho=${RHO} g/cm3, box=${BOX} nm"
    echo "========================================"
    
    cd "${TARGET_DIR}"
    
    # Step 1: Solvate
    echo "Step 1: Solvating..."
    gmx solvate -cs "${GMX_SPC}" -o solvate.gro -box "${BOX}" "${BOX}" "${BOX}" -scale 0 -maxsol 512 -nobackup 2>&1 | grep -E "(Density|Number of solvent molecules)"
    
    # Step 2: Energy minimization
    echo "Step 2: Energy minimization..."
    bash run-min.sh 2>&1 | grep -E "(converged|completed)"
    
    # Step 3: Equilibration
    echo "Step 3: Equilibration..."
    bash run-eq.sh 2>&1 | grep -E "(completed|Performance)"
    
    # Step 4: Production MD
    echo "Step 4: Production MD..."
    bash run-prod.sh 2>&1 | grep -E "(completed|Performance)"
    
    # Step 5: Make trajectory whole
    echo "Step 5: Making trajectory whole..."
    echo "System" | gmx trjconv -s prod.tpr -f traj.trr -o traj.whole.trr -pbc whole -nobackup 2>&1 | grep -E "Selected"
    
    # Step 6: Run Py2PT
    echo "Step 6: Running Py2PT..."
    cd entropy
    source "${VENV}"
    bash run-py2pt.sh 2>&1 | grep -A10 "TWO-PHASE THERMODYNAMICS RESULTS"
    cd ..
    
    echo ""
done

echo "All phase points completed!"
