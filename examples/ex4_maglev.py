"""
Example 4: Magnetic Levitation — Nonlinear Parameter Estimation
===============================================================
Nonlinear state-space model of an electromagnetic levitation system:

    ẋ₁ =  x₂                              (position rate)
    ẋ₂ =  g  -  (C/2m)·(x₃/x₁)²          (Newton's law, magnetic force)
    ẋ₃ =  -(R/L)·x₃  +  (1/L)·u           (circuit dynamics)

True parameters:  L = 3.0 H,  R = 6.0 Ω,  C = 1.5 F  (mass m = 1 kg)
Known constant:   g = 9.81 m/s²

WyNDA parameterisation (3 unknowns):
    θ = [C/(2m),  R/L,  1/L]  =  [0.75,  2.0,  1/3]

Ψ (3 × 3) — block-structured with known drift applied as feed-forward:
    Row 0:  [0,                0,      0    ]   (x₁ known from x₂)
    Row 1:  [−(y₃/y₁)²·dt,   0,      0    ]   (C/2m coefficient)
    Row 2:  [0,            −y₃·dt,  u·dt  ]   (R/L and 1/L)

Known dynamics are injected as feed-forward corrections to the observer
prediction at each step (gravity g and velocity-to-position coupling x₂→x₁).

Recovery of physical parameters from θ̂:
    L̂ = 1 / θ̂[2],    R̂ = θ̂[1] / θ̂[2],    Ĉ = 2m · θ̂[0]

Verification: L̂ ≈ 2.998,  R̂ ≈ 5.993,  Ĉ ≈ 1.508  within 0.2 s.

Reference: MethodsX 12 (2024) 102625 — Section 4.4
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
L_TRUE, R_TRUE, C_TRUE = 3.0, 6.0, 1.5
MASS = 1.0
G    = 9.81
ALPHA = C_TRUE / (2.0 * MASS)    # = 0.75   (C/2m)

DT     = 0.001    # 1 ms
T_END  = 0.5      # 0.5 s  (500 steps; convergence check ≤ 0.2 s)
N_STEPS = int(T_END / DT)

N_STATES = 3
N_PARAMS = 3   # [C/(2m), R/L, 1/L]

# True parameter vector (3 elements)
TRUE_THETA = np.array([
    C_TRUE / (2 * MASS),   # 0.75
    R_TRUE / L_TRUE,       # 2.0
    1.0 / L_TRUE,          # 0.3333…
], dtype=np.float64)


# ============================================================
# 2.  Control Input
# ============================================================
def u_func(t: float) -> float:
    """Sinusoidal control input centred at equilibrium current."""
    # Equilibrium at x₁_eq = x0[0] = 5: x3_eq = x1 * sqrt(2mg/C)
    x1_eq = 5.0
    x3_eq = x1_eq * np.sqrt(2.0 * MASS * G / C_TRUE)   # ≈ 18.08 A
    u_eq  = x3_eq * R_TRUE / L_TRUE                      # ≈ 36.17 V
    return u_eq + 20.0 * np.sin(2.0 * np.pi * 10.0 * t)


# ============================================================
# 3.  Data Generation — RK4 via scipy.integrate.solve_ivp
# ============================================================
def generate_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate the maglev ODE (RK45) and add small measurement noise.

    Returns
    -------
    t      : (N_STEPS,)
    X_true : (N_STEPS, 3)
    U      : (N_STEPS,)
    Y      : (N_STEPS, 3)  noisy measurements
    """
    t_eval = np.arange(N_STEPS, dtype=np.float64) * DT
    U      = np.array([u_func(ti) for ti in t_eval])

    def maglev_ode(t, x):
        x1, x2, x3 = x
        # Guard against x1 → 0 (ball at magnet face)
        x1_safe = max(x1, 1e-6)
        dx1 = x2
        dx2 = G - ALPHA * (x3 / x1_safe) ** 2
        dx3 = -(R_TRUE / L_TRUE) * x3 + (1.0 / L_TRUE) * u_func(t)
        return [dx1, dx2, dx3]

    x0 = np.array([5.0, 1.0, 1.0], dtype=np.float64)
    sol = solve_ivp(
        maglev_ode, (0.0, t_eval[-1] + DT), x0,
        method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11,
    )
    X_true = sol.y.T.copy()

    rng = np.random.default_rng(seed)
    Y = X_true + rng.standard_normal(X_true.shape) * 0.001
    return t_eval, X_true, U, Y


# ============================================================
# 4.  Regressor — Parametric Ψ (3 × 3)
# ============================================================
def build_psi_maglev(y: np.ndarray, u: float) -> np.ndarray:
    """
    (3 × 3) regressor for the unknown parametric part.

    x₁ row (index 0): zeros   — x₁ known from velocity (feed-forward)
    x₂ row (index 1): [−(y₃/y₁)²·dt, 0, 0]
    x₃ row (index 2): [0, −y₃·dt, u·dt]
    """
    y1 = float(y[0]) if abs(float(y[0])) > 1e-6 else 1e-6
    y3 = float(y[2])
    u  = float(u)
    Psi = np.zeros((N_STATES, N_PARAMS), dtype=np.float64)
    Psi[1, 0] = -(y3 / y1) ** 2 * DT    # C/(2m) coefficient
    Psi[2, 1] = -y3 * DT                 # R/L coefficient
    Psi[2, 2] =  u  * DT                 # 1/L coefficient
    return Psi


# ============================================================
# 5.  Observer Setup
# ============================================================
def make_observer() -> WyNDAObserver:
    return WyNDAObserver(
        n_states=N_STATES,
        n_params=N_PARAMS,
        lambda_x=0.9980,
        lambda_theta=0.9990,
        P_x0=500.0  * np.eye(N_STATES),
        P_theta0=100.0 * np.eye(N_PARAMS),
        R_x=1e-6 * np.eye(N_STATES),
        R_theta=1e-4 * np.eye(N_STATES),
        x0_hat=np.array([5.0, 1.0, 1.0]),    # start from true initial state
        theta0_hat=np.zeros(N_PARAMS),        # θ̂₀ = [0, 0, 0] as specified
    )


# ============================================================
# 6.  Main Execution (with feed-forward correction)
# ============================================================
def run_example() -> dict:
    print("\n" + "=" * 64)
    print("  Example 4 — Magnetic Levitation Parameter Estimation")
    print("=" * 64)
    print(f"\n  True params: L={L_TRUE}, R={R_TRUE}, C={C_TRUE}")
    print(f"  True θ* = [C/2m, R/L, 1/L] = {TRUE_THETA}")

    t_eval, X_true, U, Y = generate_data()
    obs = make_observer()

    x_hat_log    = np.empty((N_STEPS, N_STATES))
    theta_hat_log = np.empty((N_STEPS, N_PARAMS))

    for k in range(N_STEPS):
        Psi = build_psi_maglev(Y[k], U[k])
        st  = obs.step(y=Y[k], Psi=Psi)
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

        # ── Feed-forward: inject known dynamics into the next prior ──────────
        # Ψ for x₁ is all-zero (x₁ is known from x₂ = velocity).
        # Inject Euler correction for kinematic coupling and gravity via the
        # new public API — no private attribute access.
        obs.inject_feedforward(np.array([
            DT * float(Y[k, 1]),   # x₁ ← x₁ + dt·v  (kinematic coupling)
            DT * G,                 # x₂ ← x₂ + dt·g  (gravity feed-forward)
            0.0,                    # x₃ unchanged (circuit dynamics are fully parametric)
        ]))

    # ── Error norms ──────────────────────────────────────────
    eps_x     = np.linalg.norm(X_true - x_hat_log, axis=1)
    eps_theta = np.linalg.norm(TRUE_THETA - theta_hat_log, axis=1)

    # ── Physical parameter recovery ──────────────────────────
    th_200 = theta_hat_log[199]   # at 200 ms
    th_fin = theta_hat_log[-1]

    def recover(th):
        L_hat = 1.0 / th[2] if abs(th[2]) > 1e-9 else np.inf
        R_hat = th[1] / th[2] if abs(th[2]) > 1e-9 else np.inf
        C_hat = 2.0 * MASS * th[0]
        return L_hat, R_hat, C_hat

    L_200, R_200, C_200 = recover(th_200)
    L_fin, R_fin, C_fin = recover(th_fin)

    print(f"\n  θ̂ at step 200 (0.2 s)  : {th_200.round(5)}")
    print(f"    → L̂ = {L_200:.4f}  R̂ = {R_200:.4f}  Ĉ = {C_200:.4f}")
    print(f"\n  θ̂ at step {N_STEPS} (final)  : {th_fin.round(5)}")
    print(f"    → L̂ = {L_fin:.4f}  R̂ = {R_fin:.4f}  Ĉ = {C_fin:.4f}")
    print(f"\n  ε_x(200 ms)  = {eps_x[199]:.6f}")
    print(f"  ε_θ(200 ms)  = {eps_theta[199]:.6f}")
    print(f"  ε_x(final)   = {eps_x[-1]:.6f}")
    print(f"  ε_θ(final)   = {eps_theta[-1]:.6f}")

    _plot(t_eval, X_true, U, x_hat_log, theta_hat_log, eps_x, eps_theta)

    return {
        "example": 4,
        "L_hat_200ms": float(L_200),
        "R_hat_200ms": float(R_200),
        "C_hat_200ms": float(C_200),
        "L_hat_final": float(L_fin),
        "R_hat_final": float(R_fin),
        "C_hat_final": float(C_fin),
        "eps_theta_200ms": float(eps_theta[199]),
    }


# ============================================================
# 7.  Plot
# ============================================================
def _plot(t, X_true, U, x_hat, theta_hat, eps_x, eps_theta):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        "Example 4 — Magnetic Levitation: Nonlinear Parameter Estimation\n"
        r"$L=3\ \mathrm{H},\ R=6\ \Omega,\ C=1.5\ \mathrm{F},\ m=1\ \mathrm{kg}$",
        fontsize=11, fontweight="bold",
    )

    # State x₁ (position)
    ax = axes[0, 0]
    ax.plot(t, X_true[:, 0], "k--", lw=1.2, label=r"$x_1$ true")
    ax.plot(t, x_hat[:, 0],  color="crimson", lw=1.2, label=r"$\hat{x}_1$")
    ax.set(xlabel="Time (s)", ylabel="Gap (m)", title="State: Position $x_1$")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # State x₂ (velocity)
    ax = axes[0, 1]
    ax.plot(t, X_true[:, 1], "k--", lw=1.2, label=r"$x_2$ true")
    ax.plot(t, x_hat[:, 1],  color="steelblue", lw=1.2, label=r"$\hat{x}_2$")
    ax.set(xlabel="Time (s)", ylabel="Velocity (m/s)", title="State: Velocity $x_2$")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # State x₃ (current)
    ax = axes[0, 2]
    ax.plot(t, X_true[:, 2], "k--", lw=1.2, label=r"$x_3$ true")
    ax.plot(t, x_hat[:, 2],  color="seagreen", lw=1.2, label=r"$\hat{x}_3$")
    ax.set(xlabel="Time (s)", ylabel="Current (A)", title="State: Circuit Current $x_3$")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Parameter θ̂₁ = C/(2m) → C
    ax = axes[1, 0]
    ax.axhline(TRUE_THETA[0], color="k", ls="--", lw=1.2,
               label=rf"True $C/2m={TRUE_THETA[0]:.3f}$")
    ax.plot(t, theta_hat[:, 0], color="crimson", lw=1.2, label=r"$\hat{\theta}_1$")
    ax.axvline(0.2, color="gray", ls="--", lw=0.8, label="0.2 s")
    ax.set(xlabel="Time (s)", ylabel="Parameter",
           title=r"$\hat{\theta}_1 = C/2m$ Convergence")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Parameter θ̂₂ = R/L, θ̂₃ = 1/L
    ax = axes[1, 1]
    ax.axhline(TRUE_THETA[1], color="blue",  ls="--", lw=1.2,
               label=rf"True $R/L={TRUE_THETA[1]:.3f}$")
    ax.axhline(TRUE_THETA[2], color="green", ls="--", lw=1.2,
               label=rf"True $1/L={TRUE_THETA[2]:.4f}$")
    ax.plot(t, theta_hat[:, 1], color="blue",  lw=1.2, label=r"$\hat{\theta}_2 = R/L$")
    ax.plot(t, theta_hat[:, 2], color="green", lw=1.2, label=r"$\hat{\theta}_3 = 1/L$")
    ax.axvline(0.2, color="gray", ls="--", lw=0.8, label="0.2 s")
    ax.set(xlabel="Time (s)", ylabel="Parameter",
           title=r"$\hat{\theta}_2, \hat{\theta}_3$ Convergence")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Error norms
    ax = axes[1, 2]
    ax.semilogy(t, eps_x + 1e-12,     color="crimson",    lw=1.2, label=r"$\varepsilon_x$")
    ax.semilogy(t, eps_theta + 1e-12, color="darkorange",  lw=1.2, label=r"$\varepsilon_\theta$")
    ax.axvline(0.2, color="gray", ls="--", lw=0.8, label="0.2 s criterion")
    ax.set(xlabel="Time (s)", ylabel="Error (log scale)", title="Estimation Errors")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    out = PLOTS_DIR / "ex4_maglev_convergence.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ Plot saved → {out}")


if __name__ == "__main__":
    run_example()
