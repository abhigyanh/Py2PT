# SPC Water Validation Results - Liquid-Vapor Curve

This directory contains validation results for SPC water along the liquid-vapor coexistence curve.

## Phase Points Tested

| T (K) | ρ (g/cm³) | S(2PT) (J/mol·K) | S(paper) | ΔS | f_tr | f_rot |
|-------|-----------|------------------|----------|-----|------|-------|
| 273.16 | 0.9998 | 58.41 | 58.65 | -0.24 | 0.239 | 0.055 |
| 285.15 | 0.9993 | 61.98 | 62.23 | -0.25 | 0.278 | 0.061 |
| 298.15 | 0.9968 | 65.26 | 65.26 | 0.00 | 0.292 | 0.069 |
| 313.15 | 0.9925 | 68.61 | 68.77 | -0.16 | 0.326 | 0.074 |
| 333.15 | 0.9833 | 72.92 | 73.05 | -0.13 | 0.352 | 0.087 |
| 353.15 | 0.9718 | 77.03 | 77.35 | -0.32 | 0.388 | 0.096 |
| 373.15 | 0.9579 | 80.96 | 81.32 | -0.36 | 0.413 | 0.109 |
| 423.15 | 0.9166 | 89.88 | 90.35 | -0.47 | 0.488 | 0.127 |
| 473.15 | 0.8651 | 98.54 | 98.80 | -0.26 | 0.543 | 0.151 |
| 523.15 | 0.7994 | 106.81 | 107.11 | -0.30 | 0.589 | 0.178 |
| 573.15 | 0.7128 | 114.71 | 115.56 | -0.85 | 0.640 | 0.213 |
| 613.15 | 0.6105 | 123.54 | 123.51 | +0.03 | 0.670 | 0.230 |
| 633.15 | 0.5283 | 128.02 | 128.70 | -0.68 | 0.695 | 0.265 |

## Notes

- All simulations: 512 SPC water molecules, 50 ps production
- Box sizes calculated from target density: V = m/ρ, a = V^(1/3)
- GROMACS 2025.5 used for MD simulations
- Py2PT uses joblib parallelization with loky backend
- Fluidicity values match paper within ~0.01-0.02
- Entropy deviations at high T are likely due to shorter simulation time

## Scripts

- `calculate_box_sizes.py`: Calculate box sizes for given T, ρ
- `run_vlcurve.sh`: Run full workflow (solvate, min, eq, prod, py2pt)
- `setup_phase_points.sh`: Set up directory structure for all phase points
