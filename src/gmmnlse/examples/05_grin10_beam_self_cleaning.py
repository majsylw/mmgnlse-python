import math
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.special import eval_hermite

from gmmnlse.core.config import Fiber, SimulationConfig
from gmmnlse.core.constants import c
from gmmnlse.core.mmgnlse import MMGNLSE
from gmmnlse.fiber.pulse import build_pulse
from gmmnlse.utils.io import load_wiselab_fiber_raw, save_simulation


def build_grin10_spatial_modes(
    core_radius_um: float = 25.0,
    na: float = 0.20,
    n0: float = 1.45,
    wavelength_um: float = 1.030,
    grid_size: int = 128,
    window_um: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate the first 10 orthonormal 2D Hermite-Gaussian spatial modes F_m(x, y)
    for a parabolic graded-index (GRIN) fiber (groups p = nx + ny = 0, 1, 2, 3).
    """
    # Fundamental mode field radius w0 in a parabolic GRIN fiber
    k0 = 2.0 * np.pi / wavelength_um
    w0_um = np.sqrt((2.0 * core_radius_um) / (k0 * na))

    coords = np.linspace(-window_um / 2.0, window_um / 2.0, grid_size)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    xi = np.sqrt(2.0) * X / w0_um
    yi = np.sqrt(2.0) * Y / w0_um
    gauss = np.exp(-(X**2 + Y**2) / (w0_um**2))

    # Standard 10-mode ordering by mode group (nx + ny = 0, 1, 2, 3)
    mode_orders = [
        (0, 0),                          # Group 0 (1 mode: LP01)
        (1, 0), (0, 1),                  # Group 1 (2 modes: LP11a, LP11b)
        (2, 0), (1, 1), (0, 2),          # Group 2 (3 modes: LP21a, LP02, LP21b)
        (3, 0), (2, 1), (1, 2), (0, 3),  # Group 3 (4 modes)
    ]

    modes = np.zeros((len(mode_orders), grid_size, grid_size), dtype=np.float64)
    for idx, (nx, ny) in enumerate(mode_orders):
        norm = 1.0 / (w0_um * np.sqrt(np.pi * (2.0 ** (nx + ny - 1)) * math.factorial(nx) * math.factorial(ny)))
        modes[idx] = norm * eval_hermite(nx, xi) * eval_hermite(ny, yi) * gauss

    return coords, coords, modes

def reconstruct_beam_profile_2d(
    fields_z: np.ndarray,
    modes_xy: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Compute time-integrated transverse fluence I(x, y) [J/um^2] at a single z-slice,
    including coherent intermodal interference terms.
    """
    # Modal coherence matrix C_mn = integral(A_m(t) * conj(A_n(t)) dt), shape (M, M)
    C_mn = (fields_z.T @ np.conj(fields_z)) * dt
    # Contract C_mn with F_m(x, y) * F_n(x, y) -> real I(x, y)
    I_xy = np.real(np.einsum("mn,mxy,nxy->xy", C_mn, modes_xy, modes_xy, optimize=True))
    return np.maximum(I_xy, 0.0)

def build_grin10_fiber(fiber_dir: Path, num_modes: int, fiber_length: float, n2: float = 2.6e-20) -> Fiber:
    """Load raw WiseLabAEP GRIN10 files via io.py and convert units (fs^n/mm -> ps^n/m)."""
    raw = load_wiselab_fiber_raw(fiber_dir, num_modes=num_modes)

    # Convert betas from fs^n/mm to ps^n/m: factor = 0.001^(n - 1) for n = 0, 1, 2, ...
    betas_raw = raw["betas"][:, :num_modes]
    orders = np.arange(betas_raw.shape[0])[:, None]
    betas_ps_m = betas_raw * ((0.001) ** (orders - 1))

    SR = raw["SR"][:num_modes, :num_modes, :num_modes, :num_modes]

    fiber = Fiber(
        SR=SR,
        neff=np.zeros((2, num_modes)),
        lambdas=np.array([800e-9, 1600e-9]),
        alpha=np.zeros((1, 2)),
        n0=1.45,
        n2=n2,
        L0=fiber_length,
    )
    # Pass [beta_2, beta_3, ...] in ps^n/m with shape (num_modes, num_orders - 2)
    fiber.betas = betas_ps_m[2:, :].T
    fiber.beta1_rel = betas_ps_m[1, :] - betas_ps_m[1, 0]
    return fiber

def main():
    # physical & grid parameters
    wavelength_m = 1030e-9
    f0 = c / wavelength_m          # ~291.06 THz
    num_modes = 10
    fiber_length = 0.50            # 50 cm

    script_dir = Path(__file__).resolve().parent
    fiber_dir = (script_dir / "../../../data/GRIN10").resolve()
    fiber = build_grin10_fiber(fiber_dir, num_modes=num_modes, fiber_length=fiber_length, n2=2.6e-20)

    # multimode gaussian pulse (150 fs, 150 kW)
    N_grid = 2**13                 # 8192 points
    time_window = 10.0             # ps
    tfwhm = 0.15                   # ps
    P0 = 150000.0                  # 150 kW

    power_weights = np.array([0.40, 0.15, 0.15, 0.08, 0.08, 0.04, 0.04, 0.02, 0.02, 0.02])
    rng = np.random.default_rng(7)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=num_modes))
    coeffs = np.sqrt(power_weights) * phases

    pulse = build_pulse(
        shape="Gaussian",
        peak_power=P0,
        tfwhm=tfwhm,
        time_window=time_window,
        num_modes=num_modes,
        N=N_grid,
        coeffs=coeffs,
    )

    # solver configuration
    z_saves = 100
    save_period = fiber_length / z_saves
    sim = SimulationConfig(
        f0=f0,
        fr=0.18,
        sw=True,
        solver="rk4ip_adaptive",
        backend="torch",
        fft_backend="torch",
        save_period=save_period,
        deltaZ=save_period,
        tol=1e-4,
    )

    # run simulation & save output
    out_grin10 = MMGNLSE(fiber=fiber, pulse=pulse, config=sim).run()
    print(f"GRIN10 completed in {out_grin10['seconds']:.2f} s")

    fields = out_grin10["fields"]
    t_grid = np.linspace(-time_window / 2, time_window / 2, N_grid)
    f_grid = f0 + np.linspace(-N_grid / 2, N_grid / 2 - 1, N_grid) / (N_grid * pulse.dt)
    z_axis = np.linspace(0, fiber_length, fields.shape[2])

    save_simulation(
        script_dir / "results/grin10_1030nm_torch.npz",
        out_grin10,
        extra_data={"t": t_grid, "f": f_grid, "z": z_axis},
        metadata={"fiber": "GRIN10", "wavelength_nm": 1030.0, "P0_W": P0, "num_modes": num_modes},
    )

    # Nonlinear mode energy redistribution (Beam Self-Cleaning)
    mode_energies = np.sum(np.abs(fields) ** 2, axis=0) * pulse.dt
    mode_fractions = mode_energies / np.sum(mode_energies, axis=0, keepdims=True)

    plt.figure(figsize=(10, 4))
    for m in range(num_modes):
        plt.plot(z_axis * 100, mode_fractions[m, :], label=f"Mode {m}")
    plt.xlabel("Propagation Distance (cm)")
    plt.ylabel("Fractional Mode Energy")
    plt.title("GRIN10 (1030 nm): Nonlinear Mode Energy Redistribution")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(script_dir / "results/grin10_modes_torch.png", dpi=150)
    plt.show()

    # ============================================================
    # 2D Spatial Beam Profile Evolution I(x, y, z)
    # ============================================================
    x_um, y_um, modes_xy = build_grin10_spatial_modes(
        core_radius_um=25.0,
        na=0.20,
        n0=fiber.n0,
        wavelength_um=wavelength_m * 1e6,
        grid_size=128,
        window_um=45.0,
    )

    n_saves = fields.shape[2]
    z_indices = [0, n_saves // 3, (2 * n_saves) // 3, n_saves - 1]
    z_axis = np.linspace(0.0, fiber.L0, n_saves)

    profiles = [reconstruct_beam_profile_2d(fields[:, :, idx], modes_xy, pulse.dt) for idx in z_indices]
    vmax = max(np.max(p) for p in profiles)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), gridspec_kw={"height_ratios": [2.2, 1]})
    mid = len(y_um) // 2

    for col, (z_idx, I_xy) in enumerate(zip(z_indices, profiles)):
        ax_img = axes[0, col]
        im = ax_img.imshow(
            I_xy / vmax,
            extent=[x_um[0], x_um[-1], y_um[0], y_um[-1]],
            origin="lower",
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
        )
        ax_img.set_title(f"z = {z_axis[z_idx] * 100:.1f} cm")
        ax_img.set_xlabel("x (µm)")
        if col == 0:
            ax_img.set_ylabel("y (µm)")

        # Bottom row: 1D horizontal cross-section I(x, y=0)
        ax_cut = axes[1, col]
        ax_cut.plot(x_um, I_xy[mid, :] / vmax, color="tab:orange", linewidth=1.6)
        ax_cut.fill_between(x_um, 0.0, I_xy[mid, :] / vmax, color="tab:orange", alpha=0.25)
        ax_cut.set_ylim([0.0, 1.05])
        ax_cut.set_xlim([x_um[0], x_um[-1]])
        ax_cut.set_xlabel("x (µm)")
        if col == 0:
            ax_cut.set_ylabel("Normalized I(x, 0)")
        ax_cut.grid(True, alpha=0.3)

    cbar = fig.colorbar(im, ax=axes[0, :], shrink=0.85, pad=0.02)
    cbar.set_label("Normalized Spatial Fluence I(x, y)")
    fig.suptitle("GRIN10 Spatial Kerr Beam Self-Cleaning: Transverse Profile I(x, y, z)", fontsize=13)
    plt.savefig(script_dir / "results/grin10_spatial_beam_cleaning.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
