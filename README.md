# Py2PT — Two-Phase Thermodynamics

Py2PT implements the **Two-Phase Thermodynamics (2PT)** method for computing density of states (DOS) spectra and absolute thermodynamic properties from molecular dynamics trajectories.

## Physics Overview

The method decomposes translational and rotational degrees of freedom into **gas-like** (diffusive/free) and **solid-like** (localized/librational) components using the **fluidicity parameter** `f ∈ [0,1]`:

- `f = 0` → purely solid behavior
- `f = 1` → purely gas behavior

### Key Concepts

- **Fluidicity (f)**: Fraction of gas-like modes, solved via hard-sphere equation of state
- **Delta (Δ)**: Dimensionless parameter linking zero-frequency DoS to fluidicity
- **DoS decomposition**: `DoS_total = DoS_gas + DoS_solid`
- **Vibrational modes**: Treated as fully solid-like quantum harmonic oscillators
- **Zero-point energy (ZPE)**: Integrated from vibrational DoS with weight `hν/2`

## Installation

**Option 1: pip only**

```bash
pip install .
# or with uv
uv pip install .
```

**Option 2: conda + pip** (recommended for better dependency control)

```bash
conda env create -f environment.yml
conda activate py2pt
pip install .
```

## Usage

```bash
py2pt -c config.yml        # with config file
py2pt                      # uses default Py2PT.yml
```

### Configuration File

```yaml
trajectory: path/to/d trajectory
output: results/
renormalize: true            # false or before_f
temperature: 300             # reference temperature (K)
fluidicity_method: root      # root (default) or bisect
```

## Module Structure

| Module | Purpose |
|--------|---------|
| `velocity.py` | Velocity decomposition + DoS per residue (joblib parallel) |
| `spectrum.py` | Velocity/omega time series → DoS spectra conversion |
| `fluidicity.py` | Delta calculation + fluidicity root-finding |
| `entropy.py` | DoS decomposition into gas/solid components |
| `energy.py` | Internal energy + zero-point energy from DoS |
| `output.py` | Plotting and file I/O utilities |

## Dependencies

- Python ≥ 3.11
- MDAnalysis (trajectory I/O)
- NumPy, SciPy (numerics)
- Numba (`@njit`) for JIT-accelerated velocity decomposition
- Matplotlib (plotting)
- PyYAML (config parsing)
- tqdm (progress bars)
- joblib (parallel processing)

## Validation

The package is validated against SPC water across the liquid-vapor coexistence curve (27 phase points, T=273-647K). Results are stored in `validation/SPC-VLcurve/`.

## License

This project is for research and educational purposes.
