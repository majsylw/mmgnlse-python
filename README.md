![CI](https://github.com/majsylw/mmgnlse-python/workflows/CI/badge.svg)
[![DOI](https://zenodo.org/badge/github/512468854.svg)](https://doi.org/10.5281/zenodo.25284451)
![Visits](https://badges.pufler.dev/visits/majsylw/mmgnlse-python)

# GMMNLSE Python Solver

A modular Python solver for simulating broadband optical pulse propagation in single-mode and multimode fibers using the **Generalized Multimode Nonlinear Schrödinger Equation (GMMNLSE)**.

Built on a clean, extensible architecture supporting multiple numerical integrators, adaptive step-size control, sparse nonlinear overlap tensors ($S_{ijkl}$), stimulated Raman scattering, self-steepening, and pluggable CPU/GPU backends.

---

## Features

- **Multiple Numerical Solvers**:
  - **Adaptive RK4IP (`rk4ip`)**: 4th-order Runge–Kutta in the Interaction Picture with embedded 3rd-order error estimation, FSAL (First Same As Last) caching, and automatic step-size control.
  - **Fixed RK4IP (`rk4ip_fixed`)**: Fixed-step interaction-picture integrator with direct frequency-domain nonlinear RHS evaluation.
  - **Adaptive SSFM (`ssfm_adaptive`)**: Symmetrized Split-Step Fourier Method with embedded RK4(3) local error estimation and automatic step-size control.
  - **Fixed SSFM (`ssfm`)**: Symmetrized Split-Step Fourier Method with 4th-order Runge–Kutta nonlinear integration.
  - **Adaptive MPA (`mpa` & `mpa_vectorized`)**: Massively Parallel Algorithm with under-relaxation and recursive step-halving for stiff multimode nonlinear dynamics.
- **Full Nonlinear & Dispersive Physics**:
  - Arbitrary dispersion profiles from wavelength-dependent effective refractive indices $n_{\text{eff}}(\lambda)$ or Taylor expansion coefficients ($\beta_2 \dots \beta_{10}$) with differential modal group delay ($\Delta\beta_1$).
  - Sparse & cuBLAS-batched four-wave mixing / Kerr overlap tensor evaluation ($S_{ijkl}$) across NumPy, Numba JIT, and PyTorch (CUDA/MPS/CPU).
  - Multiple silica Raman response models: scalar **Blow–Wood** (`"blowwood"`), **Hollenbeck–Cantrell** (`"holltrell"`), **Lin–Agrawal** (`"linagrawal"`), and full vectorial **Lin–Agrawal Polarisation Raman** (`"polarisation"`, separating isotropic $h_a(t)$ and anisotropic orthogonal $h_b(t)$ scattering for birefringent CGNLSE fibers).
  - Choice of frequency-domain nonlinear prefactors (`config.nonlinear_model`): standard linear optical shock / self-steepening $(1 + \Omega/\omega_0)$ (`"gnlse"`) or exact **Envelope-UPPE** modal waveguide scaling $(\omega/\omega_0)^2 [\beta_m(\omega_0)/\beta_m(\omega)]$ (`"envelope_uppe"`) for multi-octave supercontinuum and dispersive-wave accuracy.
- **Validation & Benchmarking Suite**:
  - Built-in physical conservation and accuracy metrics (relative field/spectrum error, smoothed spectral envelope error, temporal centroid shift, energy error, and photon-number conservation).
  - Different FFT backends (`NumPy`, `SciPy`, `pyFFTW`).
  - Parallel multi-core **Numba** JIT kernels (`backend="numba"`) for sparse Kerr and Raman tensor assembly/contraction.
  - GPU support with torch.
![supercontinuum](./data/dudley_supercontinuum_6solvers.png)
---

## Repository Structure

```text
mmgnlse-python/
├── pyproject.toml
├── requirements.txt
├── README.md
│
├── src/
│   └── gmmnlse/
│       ├── core/
│       │   ├── config.py              # Dataclasses for SimulationConfig, Fiber, Pulse, and operators
│       │   ├── constants.py           # Physical constants (speed of light c in m/ps)
│       │   ├── fft_backend.py         # Pluggable FFT backends (NumPy, SciPy, pyFFTW, PyTorch CUDA/MPS)
│       │   ├── mmgnlse.py             # Main MMGNLSE solver orchestrator and stepping loop
│       │   ├── metrics.py             # Accuracy and conservation metrics
│       │   └── operators.py           # Functions to build needed operators
│       │
│       ├── solvers/
│       │   ├── rk4ip.py               # Fixed and adaptive embedded RK4(3) Interaction Picture solvers
│       │   ├── ssfm.py                # Fixed and adaptive embedded RK4(3) Split-Step Fourier solvers
│       │   └── mpa.py                 # Slice-wise and vectorized Massively Parallel Algorithm (MPA) solvers
│       │
│       ├── nonlinear/
│       │   ├── kerr.py                # Sparse Kerr accumulation (NumPy, vectorized MPA, parallel Numba)
│       │   ├── raman.py               # Sparse Raman convolution (NumPy, parallel Numba) & silica models
│       │   ├── shock.py               # Self-steepening / optical shock prefactor and frequency operator
│       │   └── rhs.py                 # Time- and frequency-domain nonlinear RHS assembly
│       │
│       ├── fiber/
│       │   ├── dispersion.py          # Taylor & n_eff dispersion, loss extrapolation
│       │   ├── synthetic.py           # Synthetic multimode fiber generator for solver validation
│       │   ├── pulse.py               # Multimode pulse builders (Gaussian, Super-Gaussian, Sech)
│       │   └── material.py            # GeO2-doped silica Sellmeier & spectral attenuation models
│       │
│       ├── utils/
│       │   └── io.py
│       │
│       ├── examples/
│       │   ├── 01_supercontinuum_generation.py
│       │   ├── 02_gvd_pulse_broadening.py
│       │   ├── 03_soliton_propagation.py
│       │   ├── 04_multimode_soliton_propagation.py
│       │   ├── 05_grin10_beam_self_cleaning.py
│       │   ├── 06_om4_6modes_uppe_extension.py
│       │   ├── 07_birefringent_soliton_trapping.py
│       │   └── 08_vector_mi_compare.py
│       │
│       └── benchmarks/
│           ├── benchmark_fft.py
│           ├── benchmark_fibers.py
│           ├── benchmark_gpu.py
│           ├── benchmark_kerr.py
│           └── benchmark_rhs.py
│
└── tests/
    ├── conftest.py
    ├── test_metrics.py
    ├── test_physics_models.py
    ├── test_polarisation_raman.py
    └── test_solvers.py
```

---

## Installation

### Requirements
- Python 3.10+
- `numpy`
- `scipy`
- `matplotlib`
- Optional: `numba` (CPU JIT acceleration for sparse Kerr loops and Raman tensor assembly/contraction), `pyfftw` (multi-threaded FFTs), `torch` (GPU acceleration)

```bash
git clone https://github.com/WUST-FOG/mmgnlse-python
cd mmgnlse-python

# Install the package in editable mode with dev tools
#pip install -e ".[all]"
# or without
pip install -e .
```
---

## Physics Examples

Runnable simulation scripts are included in [`examples/`](src/gmmnlse/examples), spanning single-mode analytical validation benchmarks, synthetic multimode soliton dynamics, graded-index (GRIN) fibers, and birefringent polarization coupling:

* **[`01_supercontinuum_generation.py`](src/gmmnlse/examples/README.md#1-octave-spanning-supercontinuum-generation-01_supercontinuum_generationpy)** — 6-solver comparison of octave-spanning supercontinuum generation in a photonic crystal fiber (Dudley et al., *Rev. Mod. Phys.* 2006).
* **[`02_gvd_pulse_broadening.py`](src/gmmnlse/examples/README.md#2-analytical-gvd-pulse-broadening-02_gvd_pulse_broadeningpy)** — Linear Gaussian pulse broadening over $3L_D$ verified against exact analytical dispersion theory (Agrawal, *Nonlinear Fiber Optics*).
* **[`03_soliton_propagation.py`](src/gmmnlse/examples/README.md#3-fundamental-soliton-n1-propagation-03_soliton_propagationpy)** — Fundamental soliton ($N = 1$) propagation across $5z_0$ balancing anomalous GVD and Kerr SPM (Hasegawa & Tappert, *Appl. Phys. Lett.* 1973).
* **[`04_multimode_soliton_propagation.py`](src/gmmnlse/examples/README.md#4-multimode-soliton-propagation-with-differential-group-delay-04_multimode_soliton_propagationpy)** — 3-mode soliton propagation with modal walk-off, Kerr, and Raman effects on CUDA (Renninger & Wise, *Nat. Commun.* 2013).
* **[`05_grin10_beam_self_cleaning.py`](src/gmmnlse/examples/README.md#5-grin10-normal-dispersion-beam-self-cleaning-05_grin10_beam_self_cleaningpy)** — 1030 nm normal-dispersion spectral broadening and Kerr spatial beam self-cleaning across 10 modes (Krupa et al., *Nat. Photonics* 2017).
* **[`06_om4_6modes_uppe_extension.py`](src/gmmnlse/examples/README.md#6-om4-6-mode-supercontinuum--dispersive-waves-06_om4_6modes_uppe_extensionpy)** — 1550 nm anomalous-dispersion soliton fission and resonant dispersive-wave emission across 6 modes in an OM4 GRIN fiber with exact MM-UPPE modal waveguide scaling $(\omega/\omega_0)^2 [\beta_m(\omega_0)/\beta_m(\omega)]$(Wright et al., *Phys. Rev. Lett.* 2015).
* **[`07_birefringent_soliton_trapping.py`](src/gmmnlse/examples/README.md#7-birefringent-soliton-trapping--orthogonal-raman-07_birefringent_soliton_trappingpy)** — Coupled GNLSE soliton trapping, XPM frequency shifts, and orthogonal Raman ($h_b$) energy transfer (Stefańska et al., *Opt. Lett.* 2022).
* **[`08_vector_mi_compare.py`](src/gmmnlse/examples/README.md#8-vector-modulation-instability-in-normal-dispersion-08_vector_mi_comparepy)** — Spontaneous vector modulation instability in circularly polarized eigenmodes comparing pure Kerr vs. vectorial Raman (Zołnacz et al., *Opt. Express* 2021).

See [`examples/README.md`](src/gmmnlse/examples/README.md) for physical parameters, literature references, and run commands.

---

## Benchmarks & Validation Summary

All benchmarks were measured in `complex128` precision on a 16-thread CPU paired with an NVIDIA T1200 GPU.

### Key Performance Highlights
* **GPU Acceleration (`torch` CUDA vs. `numba` CPU):** Achieves **4.5×–6.4×** end-to-end speedups across adaptive and fixed integrators, with isolated nonlinear RHS kernels running **9.4×** faster (`5.2 ms` vs. `49.3 ms`).
* **10-Mode Graded-Index Fiber (`GRIN10`, 1030 nm, $N=8192$):**
  * **`mpa_vectorized` (CUDA):** **11.43 s** — **4.51× faster** than `rk4ip_adaptive` (`51.53 s`) and **28× faster** than fixed-step `ssfm` (`322.52 s`) via cuBLAS 3D tensor contractions.
  * **`rk4ip_adaptive` / `ssfm_adaptive` (CUDA):** **51.53 s** — delivers **~5×10⁻⁹** photon-number conservation error (4–5 orders of magnitude tighter than MPA at `tol=1e-4`).
* **6-Mode OM4 Fiber (`OM4_6`, 1550 nm, $N=8192$):** `mpa_vectorized` completes in **2.73 s** (`1.70×` faster than `rk4ip_adaptive` at `4.64 s` and `9.4×` faster than fixed-step `ssfm` at `25.63 s`).
* **CPU FFT Acceleration:** `scipy` (`1.32×`) and `pyfftw` (`1.43×`) speed up multi-threaded CPU runs over `numpy.fft` with machine-precision agreement (`~10⁻¹⁶`).

See [`benchmarks/README.md`](src/gmmnlse/benchmarks/README.md) for the complete 5-part hardware breakdown (single-mode supercontinuum validation, Numba vs. NumPy, FFT backends, CPU vs. GPU scaling, and graded-index fiber benchmarks).


---

## Solver & Backend Selection Guide

### 1. Choosing a Solver (`config.solver`)

| Solver (`config.solver`) | Method | Best Use Case | Key Parameters |
| :--- | :--- | :--- | :--- |
| **`"rk4ip_adaptive"`** | Embedded RK4(3) Interaction Picture | **Default high-accuracy solver** (< 10⁻⁸ photon error) for CPU & GPU | `tol` (`1e-4`–`1e-5`), `deltaZ` (`save_period`) |
| **`"ssfm_adaptive"`** | Embedded RK4(3) Split-Step Fourier | Fast adaptive solver for single-mode and few-mode runs | `tol` (`1e-4`–`3e-4`), `deltaZ` (`save_period`) |
| **`"mpa_vectorized"`** | Adaptive batched 3D MPA (Picard) | **Fastest GPU solver** for multimode runs (`num_modes >= 6`) | `M` (`4`–`8`), `deltaZ` (`save_period / M`), `tol`, `n_tot_max` |
| **`"mpa"`** | Adaptive slice-wise MPA (Picard) | Cache-friendly multimode MPA when VRAM or L3 cache is limited | `M` (`4`–`8`), `deltaZ` (`save_period / M`), `tol`, `n_tot_max` |
| **`"rk4ip_fixed"`** | Fixed-step RK4 Interaction Picture | Uniform step-size interaction-picture baseline | `deltaZ` |
| **`"ssfm"`** | Fixed-step Symmetrized RK4 Split-Step | Uniform step-size convergence testing | `deltaZ` |

---

### 2. Choosing Compute & FFT Backends (`config.backend` & `config.fft_backend`)

| Hardware Setup | `backend` | `fft_backend` | `device` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA GPU (CUDA)** | `"torch"` | `"torch"` | `"cuda"` (or `"cuda:1"`) | **Fastest overall** (4×–9× over CPU); full `complex128` support |
| **Apple Silicon (M1–M4)** | `"torch"` | `"torch"` | `"mps"` | Native Metal GPU acceleration (uses `complex64` precision) |
| **Multi-Core CPU (Zero C-deps)** | `"numba"` | `"scipy"` | — | Best out-of-the-box CPU performance using PocketFFT workers |
| **Multi-Core CPU (Max Speed)** | `"numba"` | `"pyfftw"` | — | Fastest CPU FFT once FFTW plan wisdom is cached |
| **Pure Python / Reference** | `"numpy"` | `"numpy"` | — | Deterministic bit-exact baseline for unit testing |

---

## Quick Start: Recommended Configurations

Copy and adapt one of the presets below depending on your hardware and accuracy requirements.

### Preset A: Maximum GPU Speed for Multimode Fibers (`mpa_vectorized`)
Best for parameter sweeps and large mode counts (`num_modes >= 6`) on NVIDIA CUDA GPUs.

```python
from gmmnlse.core.config import SimulationConfig

M_mpa = 4  # Number of parallel axial slices per macro-step
sim = SimulationConfig(
    f0=193.41,                      # Center frequency [THz] (1550 nm)
    fr=0.18,                        # Silica Raman fraction (0.0 to disable)
    sw=True,                        # Enable self-steepening (optical shock)
    solver="mpa_vectorized",
    backend="torch",
    fft_backend="torch",
    device="cuda",                  # Auto-selects cuda -> mps -> cpu if omitted
    M=M_mpa,
    n_tot_max=10,
    n_tot_min=1,
    save_period=save_period,
    deltaZ=save_period / M_mpa,     # Must satisfy M * deltaZ <= save_period
    tol=1e-4,                       # Tighten to 1e-5 for higher photon conservation
)
```

### Preset B: High-Precision GPU Reference (`rk4ip_adaptive`)
Best when studying long-distance soliton fission, dispersive wave generation, or tight photon conservation (< 10⁻⁸ error) on GPU.

```python
from gmmnlse.core.config import SimulationConfig

sim = SimulationConfig(
    f0=193.41,                      # Center frequency [THz]
    fr=0.18,
    sw=True,
    solver="rk4ip_adaptive",
    backend="torch",
    fft_backend="torch",
    device="cuda",                  # Use "mps" on Apple Silicon or "cuda:1" for 2nd GPU
    save_period=save_period,
    deltaZ=save_period,             # Macro-interval; solver adapts sub-steps internally
    tol=1e-4,
)
```

### Preset C: High-Speed Multi-Core CPU (`numba` + `scipy` / `pyfftw`)
Best when running without a dedicated GPU.

```python
from gmmnlse.core.config import SimulationConfig

sim = SimulationConfig(
    f0=291.06,                      # Center frequency [THz] (1030 nm)
    fr=0.18,
    sw=True,
    solver="rk4ip_adaptive",        # Or "ssfm_adaptive" for single/few-mode fibers
    backend="numba",
    fft_backend="scipy",            # Or "pyfftw" if pyFFTW is installed
    save_period=save_period,
    deltaZ=save_period,
    tol=1e-4,
)
```

---
## I/O & Post-Processing Quick Start (`gmmnlse.utils.io`)

`gmmnlse.utils.io` handles MATLAB `.mat` files (both v5/v7 and v7.3 HDF5) and NumPy `.npz` archives without performing implicit unit conversions—leaving physical unit scaling explicit in your driver script.

### 1. Loading Precomputed Fiber Data (`betas.mat` & `S_tensors`)

```python
import numpy as np
from gmmnlse.core.config import Fiber
from gmmnlse.utils.io import load_wiselab_fiber_raw

# Load raw arrays from a fiber directory (no unit conversions applied)
raw = load_wiselab_fiber_raw("data/GRIN10", num_modes=10)

# Example: Convert WiseLabAEP units (fs^n/mm -> ps^n/m) in your driver
betas_raw = raw["betas"][:, :10]
orders = np.arange(betas_raw.shape[0])[:, None]
betas_ps_m = betas_raw * ((0.001) ** (orders - 1))

# Support both 'SR' (WiseLabAEP) and 'S_ijkl' (custom generators)
sr_key = "S_ijkl" if "S_ijkl" in raw else "SR"
SR = raw[sr_key][:10, :10, :10, :10]

fiber = Fiber(
    SR=SR,
    neff=np.zeros((2, 10)),
    lambdas=np.array([800e-9, 1600e-9]),
    alpha=np.zeros((1, 2)),
    n0=1.45,
    n2=2.6e-20,
    L0=0.20,
)
fiber.betas = betas_ps_m[2:, :].T  # Pass [beta_2, beta_3, ...] in ps^n/m
```

### 2. Saving & Reloading Simulation Results (`.npz` or `.mat`)

`save_simulation` and `load_simulation` automatically select the format based on the file extension (`.npz` or `.mat`) and preserve complex fields, grid axes, and JSON metadata.

```python
import numpy as np
from gmmnlse.utils.io import load_simulation, save_simulation

# Save output, coordinate grids, and metadata after running MMGNLSE
save_simulation(
    "results/grin10_run.npz",  # Or "results/grin10_run.mat" for MATLAB export
    prop_output,
    extra_data={"t": t_grid, "f": f_grid, "z": z_axis},
    metadata={"fiber": "GRIN10", "wavelength_nm": 1030.0, "solver": "mpa_vectorized"},
)

# Reload later in a separate analysis/plotting script
res = load_simulation("results/grin10_run.npz")
fields = res["fields"]       # Complex temporal field: shape (N, num_modes, z_saves + 1)
f_grid = res["f"]            # Frequency grid [THz]
z_axis = res["z"]            # Propagation distance [m]
meta = res["metadata"]       # Restored metadata dictionary

# Compute fractional mode energy evolution along z
mode_energy = np.sum(np.abs(fields) ** 2, axis=0) * res["dt"]
mode_fraction = mode_energy / np.sum(mode_energy, axis=0, keepdims=True)
```

---
## Validation Metrics (`src/gmmnlse/core/metrics.py`)

Because broadband supercontinuum dynamics exhibit rapid carrier-envelope phase oscillations and minor soliton timing shifts across solvers, `metrics.py` provides both strict $L_2$ and physically invariant metrics:

- `relative_field_error(field_ref, field)`: Complex time-domain $L_2$ norm error.
- `relative_spectrum_error(field_ref, field)`: Spectral intensity $L_2$ norm error.
- `smoothed_spectrum_error(field_ref, field, smooth_bins=15)`: Spectral envelope error insensitive to fine interference fringes.
- `temporal_centroid_error_fs(field_ref, field, dt)`: Power-weighted temporal center-of-mass shift (in fs) to verify Raman soliton deceleration.
- `relative_energy_error(field_ref, field)`: Total pulse energy difference.
- `photon_number_error(field_init, field_final, omegas, f0)`: Relative conservation of total photon number $\sum |A(\omega)|^2 / (\omega_0 + \omega)$, which remains invariant under stimulated Raman scattering.

---

## Running Tests & Benchmarks

```bash
# Run automated unit and solver verification suite
pytest -v

# Run individual performance benchmarks
python -m gmmnlse.benchmarks.benchmark_kerr
python -m gmmnlse.benchmarks.benchmark_rhs
```

---

## Origins and Acknowledgments

### Project Background

The `mmgnlse-python` project originated in 2020 during my PhD
research as an effort to develop a Python implementation of
numerical methods for simulating nonlinear light propagation
in multimode optical fibers.

The initial development was inspired by
[GMMNLSE-Solver-FINAL](https://github.com/WiseLabAEP/GMMNLSE-Solver-FINAL/tree/master),
a MATLAB/CUDA-based solver for the generalized multimode
nonlinear Schrödinger equation (GMMNLSE).

Since then, the project has evolved into an independently
developed Python package, incorporating a modular,
object-oriented architecture, Python-specific numerical
optimizations, and multiple propagation algorithms.

## Scientific and Software Acknowledgments

The development of this package has been informed by the
following open-source projects:

- **SCGBookCode** 
  [jtravs/SCGBookCode](https://github.com/jtravs/SCGBookCode)

  The single-mode propagation example was inspired by the MATLAB
  code accompanying the book *Supercontinuum Generation in
  Optical Fibers*, edited by J. M. Dudley and J. R. Taylor.

- **GMMNLSE-Solver-FINAL** 
  [WiseLabAEP/GMMNLSE-Solver-FINAL](https://github.com/WiseLabAEP/GMMNLSE-Solver-FINAL/tree/master)

  Provided the initial scientific and computational inspiration
  for implementing GMMNLSE numerical methods in Python.

- **MMTools** 
  [AaHaHaa/MMTools](https://github.com/AaHaHaa/MMTools/tree/main)

  Provided additional insights into numerical propagation
  algorithms and computational approaches for multimode
  nonlinear optical simulations.

- **cgnlse** 
  [WUST-FOG/cgnlse-python](https://github.com/WUST-FOG/cgnlse-python/tree/main)

  The birefringent fibers propagation examples

The numerical methods have been independently implemented
in Python. The package does not incorporate source code
or CUDA kernels from these repositories.

### Reproduced Examples

Selected simulation examples from GMMNLSE-Solver-FINAL
have been recreated to support numerical validation:

- **GRIN10:** Recreated using the existing MATLAB `.mat`
  input data files.
- **OM4_6:** Recreated using input data recalculated with
  alternative mode solvers.

These examples provide a basis for comparing the Python
implementation with the original MATLAB-based simulations.

### Project Status

This project is independently developed and is not currently under active maintenance. 
Future contributions and improvements are welcome.

## References

1. J. M. Dudley, G. Genty, and S. Coen,
   "Supercontinuum generation in photonic crystal fiber,"
   *Reviews of Modern Physics*, **78**, 1135–1184 (2006).

2. J. Hult,
   "A fourth-order Runge–Kutta in the interaction picture
   method for simulating supercontinuum generation in
   optical fibers,"
   *Journal of Lightwave Technology*, **25**,
   3770–3775 (2007).

3. L. G. Wright et al.,
   "Multimode nonlinear fiber optics: massively parallel
   numerical solver, tutorial, and outlook,"
   *IEEE Journal of Selected Topics in Quantum Electronics*,
   **24**, 1–16 (2018).

4. Y.-H. Chen et al.,
   *MMTools*,
   [GitHub repository](https://github.com/AaHaHaa/MMTools/tree/main).
   Reference implementation for interaction-picture adaptive
   stepping and broadband numerical propagation schemes.

### License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.

---

## Citation

If you use `mmgnlse-python` in your research, please cite:

```
@software{Majchrowska_mmgnlse_python_2026,
  author    = {Majchrowska, Sylwia},
  title     = {{mmgnlse-python: Python Solver for the Generalized
                Multimode Nonlinear Schrödinger Equation}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25284451},
  url       = {https://doi.org/10.5281/zenodo.25284451}
}
```

For reproducibility, please cite the specific software version
used in your simulations. 

Citation metadata is available in [CITATION.cff](CITATION.cff).
