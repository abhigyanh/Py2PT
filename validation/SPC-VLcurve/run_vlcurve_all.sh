#!/bin/bash
# Run full GROMACS + Py2PT workflow for all 27 SPC water phase points
# Directory naming: state_point-1 through state_point-27
# Each point runs Py2PT with both renormalize: false and renormalize: before_f

set -e

DRY_RUN=false
if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "DRY RUN MODE: Will create directories, copy templates, solvate — no MD or Py2PT"
fi

BASE_DIR="/home/abhi/Projects/Py2PT/validation/SPC-VLcurve"
TEMPLATE_DIR="${BASE_DIR}/template"
GMX_SPC="/usr/local/gromacs/share/gromacs/top/spc216.gro"
VENV="/home/abhi/Projects/Py2PT/.venv/bin/activate"
REF_CSV="${BASE_DIR}/reference_table2.csv"

# Store previous box size for scaling
PREV_BOX=""

echo "========================================"
echo "Running full SPC water validation workflow"
echo "Starting from state point 20 (uses scaled gro from previous)"
echo "========================================"

# Read CSV and process each state point (skip header)
tail -n +2 "${REF_CSV}" | while IFS=',' read -r id T rho S_2PT f_tr f_rot; do
    DIR_NAME="state_point-${id}"
    TARGET_DIR="${BASE_DIR}/${DIR_NAME}"
    
    # Calculate box size (needed for scaling logic)
    BOX_NM=$(python3 -c "
import math
mass_g = 512 * 18.01528 * 1.66054e-24
rho_g_cm3 = ${rho}
V_cm3 = mass_g / rho_g_cm3
V_nm3 = V_cm3 * 1e21
a_nm = V_nm3 ** (1.0/3.0)
print(f'{a_nm:.6f}')
")
    
    # Skip state points 1-19 (already completed)
    if [[ ${id} -lt 20 ]]; then
        echo "Skipping state point ${id} (already completed)"
        PREV_BOX="${BOX_NM}"
        continue
    fi
    
    echo ""
    echo "========================================"
    echo "State Point ${id}: T=${T}K, rho=${rho} g/cm3"
    echo "========================================"
    
    # Create target directory and copy entire template
    mkdir -p "${TARGET_DIR}"
    cd "${TARGET_DIR}"
    cp -rv "${TEMPLATE_DIR}"/* .
    
    # Replace <<temp>> placeholder with actual temperature in all files
    find . -type f -exec sed -i "s/<<temp>>/${T}/g" {} +
    
    # Step 1: Initialize system
    if [[ ${id} -ge 20 ]] && [[ -n "${PREV_BOX}" ]] && [[ "${PREV_BOX}" != "0" ]]; then
        # For state points >= 20, scale the equilibrated gro from previous state point
        PREV_GRO="${BASE_DIR}/state_point-$((id-1))/eq.gro"
        if [[ -f "${PREV_GRO}" ]]; then
            SCALE_FACTOR=$(python3 -c "print(${BOX_NM}/${PREV_BOX})")
            echo "Step 1: Scaling eq.gro from SP$((id-1)) (box ${PREV_BOX} -> ${BOX_NM}) by ${SCALE_FACTOR}..."
            gmx editconf -f "${PREV_GRO}" -o solvate.gro -scale "${SCALE_FACTOR}" "${SCALE_FACTOR}" "${SCALE_FACTOR}" -nobackup 2>&1 | tail -1
        else
            echo "Step 1: Solvating (no prev gro)..."
            gmx solvate -cs "${GMX_SPC}" -o solvate.gro -box "${BOX_NM}" "${BOX_NM}" "${BOX_NM}" -scale 0 -maxsol 512 -nobackup 2>&1 | grep -E "(Density|Number of solvent molecules)" || true
        fi
    else
        echo "Step 1: Solvating..."
        gmx solvate -cs "${GMX_SPC}" -o solvate.gro -box "${BOX_NM}" "${BOX_NM}" "${BOX_NM}" -scale 0 -maxsol 512 -nobackup 2>&1 | grep -E "(Density|Number of solvent molecules)" || true
    fi
    PREV_BOX="${BOX_NM}"
    
    if [[ "${DRY_RUN}" == "false" ]]; then
        # Step 2: Energy minimization
        echo "Step 2: Energy minimization..."
        bash run-min.sh 2>&1 | grep -E "(converged|completed)" || true
        
        # Step 3: Equilibration
        echo "Step 3: Equilibration..."
        bash run-eq.sh 2>&1 | grep -E "(completed|Performance)" || true
        
        # Step 4: Production MD
        echo "Step 4: Production MD..."
        bash run-prod.sh 2>&1 | grep -E "(completed|Performance)" || true
        
        # Step 5: Make trajectory whole
        echo "Step 5: Making trajectory whole..."
        echo "System" | gmx trjconv -s prod.tpr -f traj.trr -o traj.whole.trr -pbc whole -nobackup 2>&1 | grep -E "Selected" || true
        
        # Step 6a: Run Py2PT with renormalize: false (baseline)
        echo "Step 6a: Running Py2PT (baseline, renormalize: false)..."
        cd entropy-no-renormalize
        source "${VENV}"
        py2pt -c Py2PT.yml 2>&1 | tee Py2PT.log | grep -A10 "TWO-PHASE THERMODYNAMICS RESULTS" || true
        cd ..
        
        # Step 6b: Run Py2PT with renormalize: before_f
        echo "Step 6b: Running Py2PT (renormalize: before_f)..."
        cd entropy-renormalize
        py2pt -c Py2PT.yml 2>&1 | tee Py2PT.log | grep -A10 "TWO-PHASE THERMODYNAMICS RESULTS" || true
        cd ..
    else
        echo "Skipping MD and Py2PT (dry run)"
    fi
    
    echo "Completed: State Point ${id}"
done

echo ""
echo "========================================"
echo "All 27 state points completed!"
echo "========================================"
echo ""
echo "Results location:"
echo "  Baseline:   entropy/ (renormalize: false)"
echo "  Renormalized: entropy-renormalize/ (renormalize: before_f)"
