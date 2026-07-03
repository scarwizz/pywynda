"""
Example 1: Linear Mass-Spring-Damper (MSD) — Over-Parameterised Library
=========================================================================
Physics
-------
    ẋ₁ = x₂
    ẋ₂ = -(k/m)x₁ - (b/m)x₂

True parameters: m = 1.0 kg, k = 84.0 N/m, b = 0.9 Ns/m

Regressor library (over-parameterised)
---------------------------------------
    Φ(y) = [y₁, y₂, y₁², y₂², y₁³, y₁y₂]ᵀ   (6 basis functions)

Ψ is block-diagonal (2 × 12): each equation has its own 6-parameter block.

Verification
------------
* Nonlinear terms (indices 2-5, 8-11) must converge to 0.
* Linear terms recover k/m ≈ 84 and b/m ≈ 0.9 within 400 steps.

Reference: MethodsX 12 (2024) 102625 — Section 4.1
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding="utf-8")  # ensure Unicode prints on Windows
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Path bootstrap: allows running from repo root or examples/ directory
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from pywynda import WyNDAObserver  # noqa: E402

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1.  System Constants
# ============================================================
M, K, B = 1.0, 84.0, 0.9
DT      = 0.001          # 1 ms
T_END   = 5.0            # 5 s
N_STEPS = int(T_END / DT)   # 5 000
NOISE_STD_POS = 0.02     # σ on position only — reduced to correct S/N ratio (Phase 1 fix)
X0      = np.array([1.0, 0.0], dtype=np.float64)

N_STATES = 2
N_BASIS  = 6             # per equation block
N_PARAMS = N_STATES * N_BASIS   # 12  (block-diagonal)

# True parameter vector θ* ∈ ℝ¹²
# Block 0 — x₁ eq: ẋ₁ = x₂   → [0, 1, 0, 0, 0, 0]
# Block 1 — x₂ eq: ẋ₂ = -(k/m)x₁ - (b/m)x₂  → [-84, -0.9, 0, 0, 0, 0]
TRUE_THETA: np.ndarray = np.array(
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
     -K / M, -B / M, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)


# ============================================================
# 2.  Data Generation — RK4 via scipy.integrate.solve_ivp
# ============================================================
def _msd_ode(_t: float, x: np.ndarray) -> list[float]:
    return [x[1], -(K / M) * x[0] - (B / M) * x[1]]


def generate_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate MSD ODE (RK45) and corrupt position with Gaussian noise.

    Returns
    -------
    t       : (N_STEPS,)   time vector
    X_true  : (N_STEPS, 2) noise-free states
    Y       : (N_STEPS, 2) noisy measurements (σ=0.02 on position)
    """
    t_eval = np.arange(N_STEPS, dtype=np.float64) * DT
    sol = solve_ivp(
        _msd_ode, (0.0, t_eval[-1] + DT), X0,
        method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12,
    )
    X_true = sol.y.T.copy()   # (N_STEPS, 2)

    rng = np.random.default_rng(seed)
    Y = X_true.copy()
    Y[:, 0] += rng.standard_normal(N_STEPS) * NOISE_STD_POS
    return t_eval, X_true, Y


# ============================================================
# 3.  Regressor Library — Block-Diagonal Polynomial Basis
# ============================================================
def _phi(y: np.ndarray) -> np.ndarray:
    """Single 6-entry basis vector (scaled by dt)."""
    y1, y2 = float(y[0]), float(y[1])
    return DT * np.array([y1, y2, y1 ** 2, y2 ** 2, y1 ** 3, y1 * y2])


def build_psi(y: np.ndarray) -> np.ndarray:
    """
    Construct the (2 × 12) block-diagonal regressor Ψ(y).

    Row 0 occupies columns  0..5  → x₁ parameters.
    Row 1 occupies columns  6..11 → x₂ parameters.
    """
    phi = _phi(y)
    Psi = np.zeros((N_STATES, N_PARAMS), dtype=np.float64)
    Psi[0, :N_BASIS]       = phi
    Psi[1, N_BASIS:]       = phi
    return Psi


def build_psi_sequence(Y: np.ndarray) -> np.ndarray:
    return np.array([build_psi(Y[k]) for k in range(len(Y))])


# ============================================================
# 4.  Observer Factory
# ============================================================
def make_observer() -> WyNDAObserver:
    return WyNDAObserver(
        n_states=N_STATES,
        n_params=N_PARAMS,
        lambda_x=0.9995,
        lambda_theta=0.998,
        P_x0=2000.0 * np.eye(N_STATES),
        P_theta0=1000.0 * np.eye(N_PARAMS),
        R_x=NOISE_STD_POS ** 2 * np.eye(N_STATES),
        R_theta=5e-4 * np.eye(N_STATES),   # must be (n × n)
        x0_hat=np.zeros(N_STATES),
        theta0_hat=np.zeros(N_PARAMS),
    )


# ============================================================
# 5.  Main Execution
# ============================================================
def run_example() -> dict:
    print("\n" + "=" * 64)
    print("  Example 1 — MSD with Over-Parameterised Library")
    print("=" * 64)

    t, X_true, Y = generate_data()
    Psi_seq      = build_psi_sequence(Y)
    obs          = make_observer()

    x_hat_log    = np.empty((N_STEPS, N_STATES),  dtype=np.float64)
    theta_hat_log = np.empty((N_STEPS, N_PARAMS), dtype=np.float64)

    for k in range(N_STEPS):
        st = obs.step(y=Y[k], Psi=Psi_seq[k])
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

    # ── Metrics ──────────────────────────────────────────────
    eps_x     = np.linalg.norm(X_true - x_hat_log, axis=1)
    eps_theta = np.linalg.norm(TRUE_THETA - theta_hat_log, axis=1)

    th_400  = theta_hat_log[399]
    th_final = theta_hat_log[-1]

    print(f"\n  θ̂ at step 400   → −k/m ≈ {th_400[6]:+.3f}  −b/m ≈ {th_400[7]:+.3f}")
    print(f"  θ̂ at step 5000  → −k/m ≈ {th_final[6]:+.4f}  −b/m ≈ {th_final[7]:+.4f}")
    print(f"\n  True  −k/m = {-K/M:.4f} | −b/m = {-B/M:.4f}")
    print(f"\n  Nonlinear terms (x₂ block, idx 8-11):  {th_final[8:12].round(4)}")
    print(f"  Nonlinear terms (x₁ block, idx 2-5):   {th_final[2:6].round(4)}")
    print(f"\n  ε_x(5000)  = {eps_x[-1]:.6f}")
    print(f"  ε_θ(5000)  = {eps_theta[-1]:.6f}")

    _plot(t, X_true, Y, x_hat_log, theta_hat_log, eps_x, eps_theta)

    return {
        "example": 1,
        "n_steps": N_STEPS,
        "k_m_hat": float(-th_final[6]),
        "b_m_hat": float(-th_final[7]),
        "eps_x_final":     float(eps_x[-1]),
        "eps_theta_final": float(eps_theta[-1]),
    }


# ============================================================
# 6.  Plot
# ============================================================
def _plot(t, X_true, Y, x_hat, theta_hat, eps_x, eps_theta):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        r"Example 1 — MSD Over-Parameterised Observer"
        "\n"
        r"$m=1\ \mathrm{kg},\ k=84\ \mathrm{N/m},\ b=0.9\ \mathrm{Ns/m}$"
        r"$\quad|\quad\sigma_\mathrm{pos}=1.0$",
        fontsize=11, fontweight="bold",
    )

    # Position
    ax = axes[0, 0]
    ax.plot(t, Y[:, 0], color="silver", lw=0.4, alpha=0.6, label=r"$y_1$ (noisy)")
    ax.plot(t, X_true[:, 0], "k--", lw=1.2, label=r"$x_1$ true")
    ax.plot(t, x_hat[:, 0], color="crimson", lw=1.2, label=r"$\hat{x}_1$")
    ax.set(xlabel="Time (s)", ylabel="Position (m)", title="State: Position")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Velocity
    ax = axes[0, 1]
    ax.plot(t, X_true[:, 1], "k--", lw=1.2, label=r"$x_2$ true")
    ax.plot(t, x_hat[:, 1], color="steelblue", lw=1.2, label=r"$\hat{x}_2$")
    ax.set(xlabel="Time (s)", ylabel="Velocity (m/s)", title="State: Velocity")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Error norms
    ax = axes[0, 2]
    ax.semilogy(t, eps_x + 1e-12, color="crimson", lw=1.2, label=r"$\varepsilon_x$")
    ax.semilogy(t, eps_theta + 1e-12, color="darkorange", lw=1.2, label=r"$\varepsilon_\theta$")
    ax.set(xlabel="Time (s)", ylabel="Error (log scale)", title="Estimation Errors")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, which="both")

    # Linear params (k/m, b/m)
    ax = axes[1, 0]
    ax.axhline(-K / M, color="black", ls="--", lw=1.2,
               label=rf"True $-k/m = {-K/M:.1f}$")
    ax.axhline(-B / M, color="dimgray", ls="--", lw=1.2,
               label=rf"True $-b/m = {-B/M:.2f}$")
    ax.plot(t, theta_hat[:, 6], color="crimson", lw=1.2,
            label=r"$\hat{\theta}_7\ (-k/m)$")
    ax.plot(t, theta_hat[:, 7], color="steelblue", lw=1.2,
            label=r"$\hat{\theta}_8\ (-b/m)$")
    ax.set(xlabel="Time (s)", ylabel="Parameter value",
           title="Linear Terms Convergence")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Nonlinear terms (x₂ block, should → 0)
    ax = axes[1, 1]
    nl_cols  = [8, 9, 10, 11]
    nl_labels = [r"$\hat{\theta}_9\ (y_1^2)$", r"$\hat{\theta}_{10}\ (y_2^2)$",
                 r"$\hat{\theta}_{11}\ (y_1^3)$", r"$\hat{\theta}_{12}\ (y_1y_2)$"]
    colors = ["tomato", "darkorange", "goldenrod", "seagreen"]
    for idx, lb, c in zip(nl_cols, nl_labels, colors):
        ax.plot(t, theta_hat[:, idx], color=c, lw=1.0, label=lb)
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.set(xlabel="Time (s)", ylabel="Parameter value",
           title=r"Nonlinear (Spurious) Terms $\rightarrow 0$")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    # Phase portrait
    ax = axes[1, 2]
    ax.plot(X_true[:, 0], X_true[:, 1], "k--", lw=0.9, label="True")
    ax.plot(x_hat[:, 0], x_hat[:, 1], color="crimson", lw=0.9, label="Estimated")
    ax.set(xlabel="Position (m)", ylabel="Velocity (m/s)",
           title="Phase Portrait")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = PLOTS_DIR / "ex1_msd_convergence.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ Plot saved → {out}")


# ============================================================
if __name__ == "__main__":
    run_example()
