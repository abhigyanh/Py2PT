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
├── velocity.py          # Velocity decomposition + DoS computation per residue
├── spectrum.py          # Power spectrum → density of states conversion
├── fluidicity.py        # Delta calculation + fluidicity root-finding
├── entropy.py           # 2PT entropy from gas/solid DoS decomposition
├── energy.py            # 2PT energy + zero-point energy from DoS
├── output.py            # Plotting and file I/O utilities
└── redundant/
    └── inertia.py       # DEAD CODE — unused, marked for removal
```

## Module Summary

| Module | Purpose | Key Functions |
|---|---|---|
| `main.py` | CLI entry point; config loading, trajectory I/O, full pipeline orchestration | `main()` |
| `constants.py` | Physical constants, unit conversions | `kB`, `h`, `eVtoJ`, `amu`, `eV`, `ps`, `angstrom`, `c` |
| `velocity.py` | Decompose atomic velocities into COM translation, rotation, vibration; compute DoS | `decompose_trajectory_velocities()` |
| `spectrum.py` | Convert velocity/omega time series → DoS spectra | `translational_density_of_states()`, `vibrational_density_of_states()`, `rotational_density_of_states()` |
| `fluidicity.py` | Compute Δ and solve fluidicity equation | `calculate_delta()`, `calculate_fluidicity()`, `calculate_fluidicity_old()` |
| `entropy.py` | Decompose DoS into gas/solid components; compute entropy | `decompose_translational_dos()`, `decompose_rotational_dos()`, `decompose_vibrational_dos()` |
| `energy.py` | Compute internal energy and ZPE from DoS | `calculate_translational_energy()`, `calculate_rotational_energy()`, `calculate_vibrational_energy()`, `calculate_zero_point_energy()` |
| `output.py` | Plot spectra and histograms; save results to files | `plot_spectra()`, `save_spectra_txt()`, `plot_histogram()` |

## Dependencies
- Python ≥ 3.10
- MDAnalysis (trajectory I/O)
- NumPy, SciPy (numerics)
- Numba (`@njit`) for JIT-accelerated velocity decomposition core
- Matplotlib (plotting)
- PyYAML (config file parsing)
- tqdm (progress bars)

## CLI Usage
```bash
py2pt -c Py2PT.yml      # with config file
py2pt                   # uses default Py2PT.yml
```

## Known Issues / Bugs

### Critical (will crash at runtime)
1. **Missing `import tqdm`** in `main.py` — `tqdm` is used but never imported. Add `from tqdm import tqdm` or `import tqdm`.
2. **Inverted `kinetic` formula** in `main.py` (~line 212) — the energy conversion involving `eVtoJ` appears inverted. Verify: should it be `* eVtoJ` or `/ eVtoJ`?

### Warnings (will produce incorrect results)
3. **Renormalize logic** mixes bool and str: `'before_f'` / `'after_f'` strings compared against boolean config values. See `main.py` renormalize block.
4. **`calculate_fluidicity_old()`** in `fluidicity.py` is legacy; deprecated in favor of `calculate_fluidicity()` polynomial root method. Both still present.
5. **Root-finding failure** for solid-phase ice: `scipy.optimize.root_scalar(..., method='bisect')` raises `ValueError: f(a) and f(b) must have different signs`. Switch to `'brentq'` or another robust method.

### Dead Code
6. **`redundant/inertia.py`** — all functions (`calculate_molecule_inertia_tensor`, `calculate_average_moments`, `calculate_time_averaged_moments`, `sample_and_average_principal_moments`) are unused anywhere in the codebase. Marked for removal.

## Current Status
- **Docstrings**: All 8 core modules fully documented (module-level + every function).
- **Precision fix**: `constants.py` uses `math.e` instead of hardcoded `2.718`.
- **Version safety**: `__init__.py` handles `PackageNotFoundError` when running in dev mode.
- **TODO**: See `todo.txt` for remaining tasks.

## Recent Changes
- Complete docstring audit and update for all core modules.
- Fixed `e` precision in `constants.py` (`2.718` → `math.e`).
- Added `try/except` fallback for `__version__` in `__init__.py`.
- Fixed invalid `\sqrt` escape in `fluidicity.py` docstring.
