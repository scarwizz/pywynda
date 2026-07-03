"""
Example 3: Control Systems & Persistency of Excitation (PE)
============================================================
State-space system:
    ẋ = A·x + B·u
    A = [[-10, 20], [-0.4, -2]],   B = [[0], [2]]

Regressor library (7 terms per equation → 14 params total):
    Φ(y, u) = [y₁, y₂, y₁·u, y₂·u, y₁·y₂, u, u²]ᵀ

Two scenarios are run on the SAME system to contrast PE effects:

  Scenario A — NO PE:  u(k) = 2.0 (constant)
      Expected: parameters FAIL to converge (insufficient excitation).

  Scenario B — WITH PE: u(t) = 4·sin(2π·2·t)
      Expected: all 14 parameters converge to true values.

True θ* (14 elements):
  x₁ block:  [-10, 20,  0,  0,  0, 0, 0]   (only y₁ and y₂ active)
  x₂ block:  [-0.4, -2, 0,  0,  0, 2, 0]   (y₁, y₂, and u active)

Reference: MethodsX 12 (2024) 102625 — Section 4.3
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

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from pywynda import WyNDAObserver  # noqa: E402

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1.  System Constants
# ============================================================
A_MAT = np.array([[-10.0, 20.0], [-0.4, -2.0]])
B_VEC = np.array([0.0, 2.0])

DT     = 0.001    # 1 ms
T_END  = 5.0      # 5 s
N_STEPS = int(T_END / DT)

N_STATES = 2
N_BASIS  = 7     # [y₁, y₂, y₁u, y₂u, y₁y₂, u, u²]
N_PARAMS = N_STATES * N_BASIS   # 14

# True θ* ∈ ℝ¹⁴
# x₁ eq: ẋ₁ = -10x₁ + 20x₂    → y₁=-10, y₂=20, others=0
# x₂ eq: ẋ₂ = -0.4x₁ - 2x₂ + 2u → y₁=-0.4, y₂=-2, u=2, others=0
TRUE_THETA = np.array(
    [-10.0, 20.0,  0.0, 0.0, 0.0, 0.0, 0.0,    # x₁ block
     -0.4,  -2.0,  0.0, 0.0, 0.0, 2.0, 0.0],   # x₂ block
    dtype=np.float64,
)


# ============================================================
# 2.  Data Generation
# ============================================================
def generate_data(
    u_func,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate the LTI system with control input u_func(t) via RK45.

    Returns
    -------
    t      : (N_STEPS,)
    X_true : (N_STEPS, 2)
    U      : (N_STEPS,)    scalar input at each step
    Y      : (N_STEPS, 2)  noisy measurements
    """
    t_eval = np.arange(N_STEPS, dtype=np.float64) * DT
    U = np.array([u_func(ti) for ti in t_eval], dtype=np.float64)

    def ctrl_ode(t, x):
        u = u_func(t)
        return list(A_MAT @ x + B_VEC * u)

    sol = solve_ivp(
        ctrl_ode, (0.0, t_eval[-1] + DT), [1.0, 0.0],
        method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12,
    )
    X_true = sol.y.T.copy()

    rng = np.random.default_rng(seed)
    Y = X_true + rng.standard_normal(X_true.shape) * 0.01
    return t_eval, X_true, U, Y


# ============================================================
# 3.  Regressor Library
# ============================================================
def build_psi(y: np.ndarray, u: float) -> np.ndarray:
    """
    (2 × 14) block-diagonal Ψ(y, u).
    Basis per block: [y₁, y₂, y₁·u, y₂·u, y₁·y₂, u, u²]
    """
    y1, y2 = float(y[0]), float(y[1])
    u      = float(u)
    phi    = DT * np.array([y1, y2, y1*u, y2*u, y1*y2, u, u**2])
    Psi    = np.zeros((N_STATES, N_PARAMS), dtype=np.float64)
    Psi[0, :N_BASIS]  = phi
    Psi[1, N_BASIS:]  = phi
    return Psi


def build_psi_sequence(Y: np.ndarray, U: np.ndarray) -> np.ndarray:
    return np.array([build_psi(Y[k], U[k]) for k in range(len(Y))])


# ============================================================
# 4.  Observer Factory
# ============================================================
def make_observer() -> WyNDAObserver:
    return WyNDAObserver(
        n_states=N_STATES,
        n_params=N_PARAMS,
        lambda_x=0.9990,
        lambda_theta=0.9995,
        P_x0=500.0 * np.eye(N_STATES),
        P_theta0=1000.0 * np.eye(N_PARAMS),
        R_x=1e-4 * np.eye(N_STATES),
        R_theta=1e-4 * np.eye(N_STATES),
        x0_hat=np.zeros(N_STATES),
        theta0_hat=np.zeros(N_PARAMS),
    )


# ============================================================
# 5.  Run one scenario
# ============================================================
def run_scenario(label: str, u_func, seed: int = 42) -> dict:
    t, X_true, U, Y = generate_data(u_func, seed=seed)
    Psi_seq          = build_psi_sequence(Y, U)
    obs              = make_observer()

    x_hat_log    = np.empty((N_STEPS, N_STATES))
    theta_hat_log = np.empty((N_STEPS, N_PARAMS))
    for k in range(N_STEPS):
        st = obs.step(y=Y[k], Psi=Psi_seq[k])
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

    eps_x     = np.linalg.norm(X_true - x_hat_log, axis=1)
    eps_theta = np.linalg.norm(TRUE_THETA - theta_hat_log, axis=1)
    return dict(
        label=label, t=t, X_true=X_true, U=U,
        x_hat=x_hat_log, theta_hat=theta_hat_log,
        eps_x=eps_x, eps_theta=eps_theta,
    )


# ============================================================
# 6.  Main Execution
# ============================================================
def run_example() -> dict:
    print("\n" + "=" * 64)
    print("  Example 3 — Control Systems & Persistency of Excitation")
    print("=" * 64)

    # Scenario A: constant input (no PE)
    print("\n  [A] No-PE Scenario: u(k) = 2.0 (constant)")
    res_A = run_scenario("No PE: u = 2.0", lambda _t: 2.0, seed=42)

    # Scenario B: sinusoidal input (with PE)
    omega_pe = 2.0 * np.pi * 2.0   # 2 Hz
    print("\n  [B] With-PE Scenario: u(t) = 4·sin(2πt) ")
    res_B = run_scenario("With PE: u = 4·sin(2πt)",
                         lambda t: 4.0 * np.sin(omega_pe * t), seed=43)

    # ── Print diagnostics ────────────────────────────────────
    for res in (res_A, res_B):
        print(f"\n  [{res['label']}]")
        th = res["theta_hat"][-1]
        print(f"    ε_θ(final) = {res['eps_theta'][-1]:.4f}")
        print(f"    −A₁₁(x₁→y₁): {th[0]:+.4f}  true=-10.00")
        print(f"    +A₁₂(x₁→y₂): {th[1]:+.4f}  true=+20.00")
        print(f"    B₂ (x₂→u):   {th[N_BASIS+5]:+.4f}  true=+2.00")

    # ── Convergence verdict ──────────────────────────────────
    eps_A_final = float(res_A["eps_theta"][-1])
    eps_B_final = float(res_B["eps_theta"][-1])

    print(f"\n  Convergence verdict:")
    print(f"    Scenario A ε_θ: {eps_A_final:.4f} "
          f"({'FAILED to converge (expected)' if eps_A_final > 5 else 'Converged'}) ")
    print(f"    Scenario B ε_θ: {eps_B_final:.4f} "
          f"({'Converged ✓' if eps_B_final < 5 else 'Did not converge'})")

    _plot(res_A, res_B)

    return {
        "example": 3,
        "no_pe_eps_theta": eps_A_final,
        "pe_eps_theta":    eps_B_final,
    }


# ============================================================
# 7.  Plot
# ============================================================
def _plot(res_A: dict, res_B: dict):
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(
        "Example 3 — Control Systems: PE vs No-PE Comparison\n"
        r"$\dot{x} = Ax + Bu$, $A=[[-10,20],[-0.4,-2]]$, $B=[[0],[2]]$",
        fontsize=11, fontweight="bold",
    )

    t = res_A["t"]

    for col, res in enumerate((res_A, res_B)):
        lbl = res["label"]
        clr = "crimson" if col == 0 else "steelblue"

        # State x₁
        ax = axes[0, col]
        ax.plot(t, res["X_true"][:, 0], "k--", lw=1.2, label=r"$x_1$ true")
        ax.plot(t, res["x_hat"][:, 0],  color=clr, lw=1.2, label=r"$\hat{x}_1$")
        ax.set(xlabel="Time (s)", ylabel="$x_1$",
               title=f"Position — {lbl}")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        # Parameter ε_θ (log)
        ax = axes[1, col]
        ax.semilogy(t, res["eps_theta"] + 1e-12, color=clr, lw=1.2)
        ax.set(xlabel="Time (s)", ylabel=r"$\varepsilon_\theta$ (log)",
               title=f"Param. Error — {lbl}")
        ax.grid(True, alpha=0.3, which="both")

        # Key parameter estimates
        ax = axes[2, col]
        th = res["theta_hat"]
        ax.axhline(-10.0, color="k",      ls="--", lw=1, label="True $-A_{11}=-10$")
        ax.axhline( 20.0, color="gray",   ls="--", lw=1, label="True $A_{12}=20$")
        ax.axhline(  2.0, color="green",  ls="--", lw=1, label="True $B_2=2$")
        ax.plot(t, th[:, 0],           color="black",   lw=1, label=r"$\hat{\theta}_1$ ($-A_{11}$)")
        ax.plot(t, th[:, 1],           color="dimgray", lw=1, label=r"$\hat{\theta}_2$ ($A_{12}$)")
        ax.plot(t, th[:, N_BASIS + 5], color="green",   lw=1, label=r"$\hat{\theta}_{13}$ ($B_2$)")
        ax.set(xlabel="Time (s)", ylabel="Parameter",
               title=f"System Params — {lbl}")
        ax.legend(fontsize=6); ax.grid(True, alpha=0.3)
        if col == 0:
            ax.set_ylim(-35, 35)   # clip no-PE wild oscillations

    fig.tight_layout()
    out = PLOTS_DIR / "ex3_control_pe.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ Plot saved → {out}")


if __name__ == "__main__":
    run_example()
