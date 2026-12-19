# Py2PT — Agent Context

## Project Overview
Py2PT implements the **Two-Phase Thermodynamics (2PT)** method for computing density of states (DOS) spectra and absolute thermodynamic properties (entropy, internal energy, zero-point energy) from MD trajectories.

It decomposes the translational and rotational degrees of freedom into **gas-like** (diffusive/free) and **solid-like** (localized/librational) components using the **fluidicity parameter** `f ∈ [0,1]`.

### Key Physics
- **Fluidicity (f)**: fraction of gas-like modes; `f=0` is purely solid, `f=1` is purely gas.
- **Delta (Δ)**: dimensionless parameter relating zero-frequency DoS to fluidicity via a hard-sphere equation of state.
- **DoS decomposition**: `DoS_total = DoS_gas + DoS_solid`. Each component uses a distinct energy weighting function.
- **Vibrational modes**: treated as fully solid-like (quantum harmonic oscillators).
- **Zero-point energy (ZPE)**: integrated from the vibrational DoS with weight `hν/2`.

## Repository Structure
```
src/py2pt/
├── __init__.py          # Package init; version loading with fallback
├── main.py              # CLI entry point; orchestrates full 2PT workflow
├── constants.py         # Physical constants (kB, h, eVtoJ, etc.) and unit conversions
├── velocity.py          # Velocity decomposition + DoS computation per residue (joblib parallel)
├── spectrum.py          # Power spectrum → density of states conversion
├── fluidicity.py        # Delta calculation + fluidicity root-finding
├── entropy.py           # 2PT entropy from gas/solid DoS decomposition
├── energy.py            # 2PT energy + zero-point energy from DoS
├── output.py            # Plotting and file I/O utilities
└── test/                # Test scripts and validation utilities
    └── fluidicity_check.py
    └── inverse_fluidicity.py
```

## Module Summary

| Module | Purpose | Key Functions |
|---|---|---|
| `main.py` | CLI entry point; config loading, trajectory I/O, full pipeline orchestration | `main()` |
| `constants.py` | Physical constants, unit conversions | `kB`, `h`, `eVtoJ`, `amu`, `eV`, `ps`, `angstrom`, `c` |
| `velocity.py` | Decompose velocities; compute DoS per residue (joblib parallel) | `decompose_trajectory_velocities()`, `jit_decompose_velocity_core()` |
| `spectrum.py` | Convert velocity/omega time series → DoS spectra | `translational_density_of_states()`, `vibrational_density_of_states()`, `rotational_density_of_states()` |
| `fluidicity.py` | Compute Δ and solve fluidicity equation | `calculate_delta()`, `calculate_fluidicity()` |
| `entropy.py` | Decompose DoS into gas/solid components; compute entropy | `decompose_translational_dos()`, `decompose_rotational_dos()`, `decompose_vibrational_dos()` |
| `energy.py` | Compute internal energy and ZPE from DoS | `calculate_translational_energy()`, `calculate_rotational_energy()`, `calculate_vibrational_energy()`, `calculate_zero_point_energy()` |
| `output.py` | Plot spectra and histograms; save results to files | `plot_spectra()`, `save_spectra_txt()`, `plot_histogram()` |

## Dependencies
- Python ≥ 3.11
- MDAnalysis (trajectory I/O)
- NumPy, SciPy (numerics)
- Numba (`@njit`) for JIT-accelerated velocity decomposition core
- Matplotlib (plotting)
- PyYAML (config file parsing)
- tqdm (progress bars)
- joblib (parallel processing backend)

## CLI Usage
```bash
py2pt -c Py2PT.yml      # with config file
py2pt                   # uses default Py2PT.yml
```

## Known Issues / Bugs

### Resolved
1. ✅ **Missing `import tqdm`** — Fixed in `main.py`.
2. ✅ **Inverted `kinetic` formula** — Fixed; now uses `1.5 * n * kB * T * eVtoJ * (1 - f_tr/2 - f_rot/2)`.
3. ✅ **Renormalize logic** — Fixed; config values normalized to lowercase strings.
4. ✅ **`calculate_fluidicity_old()`** — Removed; polynomial root method is robust.
5. ✅ **Root-finding failure** — Fixed; `calculate_fluidicity()` uses polynomial root finding, no longer needs `bisect`.
6. ✅ **`redundant/inertia.py`** — All functions were dead code; directory marked for removal.

### Remaining
1. **Ice phase fluidicity** — Solid-phase ice may still have convergence issues with the Carnahan-Starling EOS at very low fluidicity.
2. **High-temperature entropy deviation** — At T > 500K, Py2PT entropy can deviate by 1-2 J/mol·K from reference values; likely due to shorter simulation times (50 ps vs reference).

## Current Status
- **Docstrings**: All 8 core modules fully documented (module-level + every function).
- **Precision fix**: `constants.py` uses `math.e` instead of hardcoded `2.718`.
- **Version safety**: `__init__.py` handles `PackageNotFoundError` when running in dev mode.
- **Parallelization**: `velocity.py` uses joblib with loky backend for residue-level parallel processing.
- **Validation**: Full liquid-vapor coexistence curve validated (13 phase points, T=273-647K).
- **TODO**: See `todo.txt` for remaining tasks.

## Recent Changes
- Complete docstring audit and update for all core modules.
- Fixed `e` precision in `constants.py` (`2.718` → `math.e`).
- Added `try/except` fallback for `__version__` in `__init__.py`.
- Fixed invalid `\sqrt` escape in `fluidicity.py` docstring.
- Replaced `np.trapz` with `scipy.integrate.trapezoid` (NumPy 2.x compatibility).
- Replaced `ProcessPoolExecutor` with `joblib.Parallel` for residue parallelization.
- Implemented `anguv` (inertia-weighted angular velocity) for correct DoS calculation.
- Fixed rotational DoS decomposition (clamping strategy matching reference implementation).
- Fixed translational DoS edge case (f_tr=0 → NaN at nu=0).
- Fixed inverted kinetic energy formula in `main.py`.
- Added `validate()` function to `main.py` for automatic validation checks.
- Full validation along liquid-vapor coexistence curve (13 phase points, T=273-647K).
- Added `validation/calculate_box_sizes.py` and `validation/run_vlcurve.sh` for batch processing.
