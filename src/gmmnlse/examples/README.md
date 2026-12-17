# Simulation Examples

This directory contains runnable examples demonstrating single-mode analytical validation, multimode scalar propagation, and full vectorial polarization dynamics.

---

## Part I: Single-Mode & Synthetic Multimode Benchmarks

### 1. Octave-Spanning Supercontinuum Generation (`01_supercontinuum_generation.py`)
* **Literature Reference:** J. M. Dudley, G. Genty, and S. Coen, *"Supercontinuum generation in photonic crystal fiber,"* **Rev. Mod. Phys.** 78, 1135–1184 (2006).
* **Physics Demonstrated:** Benchmarks all 6 numerical solvers (`ssfm`, `ssfm_adaptive`, `rk4ip_fixed`, `rk4ip_adaptive`, `mpa`, `mpa_vectorized`) on extreme soliton fission, Raman self-frequency shift, and dispersive-wave generation spanning more than an optical octave.
* **Key Parameters:** $50\text{ fs}$, $10\text{ kW}$ pulse at $835\text{ nm}$ propagating through a $15\text{ cm}$ photonic crystal fiber (PCF).
* **Run Command:**
  ```bash
  python -m gmmnlse.examples.01_supercontinuum_generation
  ```

---

### 2. Analytical GVD Pulse Broadening (`02_gvd_pulse_broadening.py`)
* **Literature Reference:** G. P. Agrawal, *Nonlinear Fiber Optics*, 6th ed., Chapter 3 (*Group-Velocity Dispersion*), Academic Press (2019).
* **Physics Demonstrated:** Verifies the linear dispersion operator against the exact analytical Gaussian pulse broadening and chirp formula $\tau(z) / \tau_0 = \sqrt{1 + (z / L_D)^2}$ over three dispersion lengths ($3L_D$).
* **Run Command:**
  ```bash
  python -m gmmnlse.examples.02_gvd_pulse_broadening
  ```

---

### 3. Fundamental Soliton ($N = 1$) Propagation (`03_soliton_propagation.py`)
* **Literature Reference:** A. Hasegawa and F. Tappert, *"Transmission of stationary nonlinear optical pulses in dispersive dielectric fibers. I. Anomalous dispersion,"* **Appl. Phys. Lett.** 23, 142–144 (1973); G. P. Agrawal, *Nonlinear Fiber Optics*, Chapter 5.
* **Physics Demonstrated:** Verifies exact phase-preserving balance between anomalous group-velocity dispersion ($\beta_2 < 0$) and Kerr self-phase modulation ($\gamma > 0$) across five soliton periods ($5z_0$) without temporal or spectral distortion.
* **Run Command:**
  ```bash
  python -m gmmnlse.examples.03_soliton_propagation
  ```

---

### 4. Multimode Soliton Propagation with Differential Group Delay (`04_multimode_soliton_propagation.py`)
* **Literature Reference:** W. H. Renninger and F. W. Wise, *"Optical solitons in graded-index multimode fibres,"* **Nat. Commun.** 4, 1719 (2013); L. G. Wright, D. N. Christodoulides, and F. W. Wise, *"Controllable spatiotemporal nonlinear effects in multimode fibres,"* **Nat. Photonics** 9, 306–310 (2015).
* **Physics Demonstrated:** Nonlinear propagation of a $50\text{ fs}$, $5.5\text{ kW}$ sech pulse at $835\text{ nm}$ in a synthetic 3-mode fiber over three soliton periods ($3z_0$). Demonstrates mode-dependent dispersion, differential group delay (modal walk-off), Kerr cross-phase modulation, and Raman scattering, producing logarithmic intensity/spectral plots (down to $-20\text{ dB}$) and saving results on CUDA/PyTorch.
* **Run Command:**
  ```bash
  python -m gmmnlse.examples.04_multimode_soliton_propagation
  ```

---

## Part II: Realistic Graded-Index & Birefringent Fiber Simulations

### 5. GRIN10 Normal-Dispersion Beam Self-Cleaning (`05_grin10_beam_self_cleaning.py`)
* **Literature Reference:** K. Krupa et al., *"Spatial beam self-cleaning in multimode fibres,"* **Nat. Photonics** 11, 237–241 (2017); L. G. Wright et al., *"Self-organized instability in graded-index multimode fibres,"* **Nat. Photonics** 10, 771–776 (2016).
* **Physics Demonstrated:** Normal-dispersion ($\beta_2 > 0$) spectral broadening and nonlinear Kerr **spatial beam self-cleaning** (irreversible energy condensation from higher-order modes into the fundamental $\text{LP}_{01}$ mode) across 10 modes in a parabolic GRIN fiber.
* **Key Parameters:** $1030\text{ nm}$ pump, $150\text{ fs}$ Gaussian pulse, $100\text{ kW}$ peak power across 10 modes, $L = 0.50\text{ m}$ ($N = 8192$).
* **Run Command:**
  ```bash
  python examples/05_grin10_beam_self_cleaning.py
  ```
> **Notes:**
> - **Input data**: `*.mat` files containing `betas` and `SR_tensor` 
>                    was calculated based on information given in
>                    [WiseLabAEP/GMMNLSE-Solver-FINAL/Fibers/GRIN10](https://github.com/WiseLabAEP/GMMNLSE-Solver-FINAL/tree/master/Fibers/GRIN10)
>                    check your units before running simulations
---

### 6. OM4 6-Mode Supercontinuum & Dispersive Waves (`06_om4_6modes_uppe_extension.py`)
* **Literature Reference:** L. G. Wright, S. Wabnitz, D. N. Christodoulides, and F. W. Wise, *"Ultrabroadband dispersive radiation by spatiotemporal oscillation of multimode waves,"* **Phys. Rev. Lett.** 115, 223902 (2015); WiseLabAEP `GMMNLSE-Solver`.
* **Physics Demonstrated:** High-order multimode soliton compression, fission, Raman self-frequency shift, intermodal four-wave mixing, and blue-shifted resonant dispersive-wave emission (~$278\text{ THz}$ / ~$1080\text{ nm}$) across 6 modes in an OM4 graded-index fiber.
* **Key Parameters:** $1550\text{ nm}$ pump, $100\text{ fs}$ Sech pulse, $40\text{ kW}$ peak power across 6 modes (`[35%, 20%, 20%, 10%, 10%, 5%]`), $L = 1.0\text{ m}$ ($N = 16384$).
* **Run Command:**
  ```bash
  python examples/06_om4_6modes_uppe_extension.py
  ```
> **Notes:**
> - **Input data**: `*.mat` files containing `betas` and `SR_tensor` 
>                    was calculated based on information given in
>                    [AaHaHaa/MMTools/GMMNLSE/Fibers/OM4_wavelength1550nm](https://github.com/AaHaHaa/MMTools/tree/main/GMMNLSE/Fibers/OM4_wavelength1550nm)
>                    check your units before running simulations
---

### 7. Birefringent Soliton Trapping & Orthogonal Raman (`07_birefringent_soliton_trapping.py`)
* **Literature Reference:** K. Stefańska, S. Majchrowska, K. Gemza, G. Soboń, J. Sotor, P. Mergo, K. Tarnowski, and T. Martynkien, *"Soliton trapping and orthogonal Raman scattering in a birefringent microstructured fiber,"* **Opt. Lett.** 47(16), 4183–4186 (2022); `WUST-FOG/cgnlse-python`.
* **Physics Demonstrated:** Coupled GNLSE (CGNLSE) propagation of two orthogonally polarized modes ($A_x, A_y$) with full Lin–Agrawal vectorial Raman scattering ($h_a + h_b$, `raman_model="polarisation"`). Demonstrates group-velocity locking via opposing XPM frequency shifts despite linear walk-off ($\Delta\beta_1 = 0.35\text{ ps/m}$), anisotropic Raman energy transfer from the fast axis into the slow axis, and Stokes parameter ($S_0, S_1, S_2, S_3$) evolution.
* **Key Parameters:** $1560\text{ nm}$ pump, $120\text{ fs}$ Sech pulse polarized at $45^\circ$ ($350\text{ W}$ total peak power, $L = 2.0\text{ m}$).
* **Run Command:**
  ```bash
  python examples/07_birefringent_soliton_trapping.py
  ```

---

### 8. Vector Modulation Instability in Normal Dispersion (`08_vector_mi_compare.py`)
* **Literature Reference:** K. Zołnacz, A. Anuszkiewicz, M. Napiórkowski, R. Kasztelanic, P. Mergo, and K. Tarnowski, *"Vector modulation instability in highly birefringent fibers with circularly polarized eigenmodes,"* **Opt. Express** 29(9), 13231–13244 (2021); `WUST-FOG/cgnlse-python`.
* **Physics Demonstrated:** Spontaneous vector modulation instability (MI) in circularly polarized eigenmodes ($A_+, A_-$) in the normal dispersion regime ($\beta_2 > 0$), where XPM ($4/3\,\gamma$) exceeds SPM ($2/3\,\gamma$). Compares pure Kerr MI sidebands ($f_R = 0$) against analytical MI gain curves $g_\pm(\Omega)$ and Raman-assisted cascaded Stokes amplification ($f_R = 0.245$, `raman_model="polarisation"`).
* **Key Parameters:** $1064\text{ nm}$ quasi-CW $15\text{ ps}$ Gaussian pump ($600\text{ W}$ total peak power, $\beta_2 = +0.015\text{ ps}^2/\text{m}$, $L = 2.0\text{ m}$).
* **Run Command:**
  ```bash
  python examples/08_vector_mi_compare.py
  ```
