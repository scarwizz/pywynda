"""
Example 2: Nonlinear & Chaotic / Biological Systems
====================================================
Four subsystems in one file, each with its own observer instance:

  2a. Lorenz Attractor      — σ=10, ρ=28, β=3        (chaotic)
  2b. Rössler Attractor     — a=0.1, b=0.1, c=14      (fractal chaotic)
  2c. Lotka–Volterra        — α=1, β=0.2, δ=0.1, γ=0.2 (predator-prey)
  2d. Van der Pol Oscillator — μ=1.2                   (nonlinear damping)

All systems use RK4 integration (scipy.integrate.solve_ivp), block-diagonal
Ψ libraries, and produce per-system convergence plots.

Reference: MethodsX 12 (2024) 102625 — Section 4.2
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
# Helper: build block-diagonal Ψ from a 1-D basis vector φ
# ============================================================
def block_psi(phi: np.ndarray, n_states: int) -> np.ndarray:
    """
    Given φ ∈ ℝ^m, build Ψ ∈ ℝ^{n × nm} (block-diagonal).
    Row i is nonzero only in columns [i·m : (i+1)·m].
    """
    m   = len(phi)
    Psi = np.zeros((n_states, n_states * m), dtype=np.float64)
    for i in range(n_states):
        Psi[i, i * m:(i + 1) * m] = phi
    return Psi


# ============================================================
# 2a. LORENZ ATTRACTOR
# ============================================================
_LORENZ = dict(sigma=10.0, rho=28.0, beta=3.0)


def run_lorenz() -> dict:
    """
    Identify σ, ρ, β of the Lorenz system.

    Basis (10 terms):  [1, p, q, r, p², q², r², pq, pr, qr]
    Parameters:        30  (3 states × 10 basis)
    Δt = 1 ms,  T = 4 s  (4 000 steps; convergence expected ≤ 2 000)
    """
    sigma, rho, beta = _LORENZ["sigma"], _LORENZ["rho"], _LORENZ["beta"]
    DT, T_END = 0.001, 4.0
    n_steps   = int(T_END / DT)
    n_states, n_basis = 3, 10
    n_params  = n_states * n_basis    # 30

    # True θ* (30):
    # ṗ = -σp + σq       → block 0: [0,-10, 10,  0, 0,0,0, 0,-1, 0] — wait:
    # ṙ = pq - βr        → block 2: [0, 0,  0, -β, 0,0,0, 1, 0, 0]
    # q̇ = ρp - q - pr   → block 1: [0,ρ, -1,  0, 0,0,0, 0,-1, 0]
    true_theta = np.zeros(n_params)
    # Block 0 (ṗ):  basis [1,p,q,r,p²,q²,r²,pq,pr,qr] → p=-σ, q=+σ
    true_theta[1] = -sigma;  true_theta[2] = sigma
    # Block 1 (q̇): p=+ρ, q=-1, pr=-1  (index 8 in block)
    true_theta[10 + 1] = rho;  true_theta[10 + 2] = -1.0;  true_theta[10 + 8] = -1.0
    # Block 2 (ṙ):  r=-β, pq=+1  (index 7 in block)
    true_theta[20 + 3] = -beta;  true_theta[20 + 7] = 1.0

    print("\n  [2a] Lorenz Attractor — σ=10, ρ=28, β=3")

    # ── ODE & data ──────────────────────────────────────────
    def lorenz_ode(_t, x):
        p, q, r = x
        return [sigma * (q - p), rho * p - p * r - q, p * q - beta * r]

    t_eval = np.arange(n_steps, dtype=np.float64) * DT
    sol    = solve_ivp(lorenz_ode, (0.0, t_eval[-1] + DT), [-8.0, 7.0, 27.0],
                       method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    X_true = sol.y.T.copy()  # (n_steps, 3)

    rng = np.random.default_rng(7)
    Y   = X_true + rng.standard_normal(X_true.shape) * 0.01

    # ── Ψ sequence ──────────────────────────────────────────
    def phi_lorenz(y):
        p, q, r = y
        return DT * np.array([1, p, q, r, p**2, q**2, r**2, p*q, p*r, q*r])

    Psi_seq = np.array([block_psi(phi_lorenz(Y[k]), n_states) for k in range(n_steps)])

    # ── Observer ────────────────────────────────────────────
    obs = WyNDAObserver(
        n_states=n_states, n_params=n_params,
        lambda_x=0.990, lambda_theta=0.9990,
        P_x0=50.0  * np.eye(n_states),
        P_theta0=5000.0 * np.eye(n_params),
        R_x=1e-4 * np.eye(n_states),
        R_theta=1e-3 * np.eye(n_states),
        x0_hat=np.zeros(n_states),
        theta0_hat=np.zeros(n_params),
    )

    x_hat_log    = np.empty((n_steps, n_states))
    theta_hat_log = np.empty((n_steps, n_params))
    for k in range(n_steps):
        st = obs.step(y=Y[k], Psi=Psi_seq[k])
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

    eps_theta = np.linalg.norm(true_theta - theta_hat_log, axis=1)
    th_2000   = theta_hat_log[1999]
    th_final  = theta_hat_log[-1]

    print(f"    ε_θ at step 2000  : {eps_theta[1999]:.4f}")
    print(f"    ε_θ at step {n_steps}: {eps_theta[-1]:.4f}")
    print(f"    σ̂ = {-th_2000[1]:.3f}  (true: {sigma})   "
          f"ρ̂ = {th_2000[10+1]:.3f}  (true: {rho})   "
          f"β̂ = {-th_2000[20+3]:.3f}  (true: {beta})")

    # ── Plot ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Example 2a — Lorenz Attractor (σ=10, ρ=28, β=3)", fontweight="bold")
    t = t_eval

    # Attractor trajectory
    ax = axes[0]
    ax.plot(X_true[:, 0], X_true[:, 2], "k", lw=0.4, alpha=0.5, label="True $(p,r)$")
    ax.plot(x_hat_log[:, 0], x_hat_log[:, 2], "r", lw=0.4, alpha=0.5, label="Estimated")
    ax.set(xlabel="p", ylabel="r", title="Phase Plane (p–r)")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Key parameter estimates
    ax = axes[1]
    ax.axhline(-sigma, color="blue",  ls="--", lw=1, label=rf"True $-\sigma={-sigma}$")
    ax.axhline( rho,   color="green", ls="--", lw=1, label=rf"True $\rho={rho}$")
    ax.axhline(-beta,  color="red",   ls="--", lw=1, label=rf"True $-\beta={-beta}$")
    ax.plot(t, theta_hat_log[:, 1],       color="blue",  lw=1, label=r"$\hat{\sigma}$ (neg)")
    ax.plot(t, theta_hat_log[:, 10 + 1],  color="green", lw=1, label=r"$\hat{\rho}$")
    ax.plot(t, theta_hat_log[:, 20 + 3],  color="red",   lw=1, label=r"$\hat{\beta}$ (neg)")
    ax.set(xlabel="Time (s)", ylabel="Parameter", title="Key Parameter Convergence")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    # Error
    ax = axes[2]
    ax.semilogy(t, eps_theta + 1e-12, color="darkorange", lw=1.2)
    ax.axvline(2.0, color="gray", ls="--", lw=1, label="2 s mark")
    ax.set(xlabel="Time (s)", ylabel=r"$\varepsilon_\theta$ (log)", title="Parameter Error")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    out = PLOTS_DIR / "ex2a_lorenz.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Plot saved → {out}")

    return {"system": "Lorenz", "eps_theta_2000": float(eps_theta[1999]),
            "sigma_hat": float(-th_final[1]), "rho_hat": float(th_final[10+1]),
            "beta_hat": float(-th_final[20+3])}


# ============================================================
# 2b. RÖSSLER ATTRACTOR
# ============================================================
def run_rossler() -> dict:
    """
    Identify a, b, c of the Rössler system.

    ṗ = -q - r
    q̇ = p + a·q              a = 0.1
    ṙ = b + r(p - c)          b = 0.1, c = 14.0

    Basis (10 terms): [1, p, q, r, p², q², r², pq, pr, qr]  → 30 params
    Δt = 1 ms,  T = 14 s  (14 000 steps; convergence check at ≤ 11 000)
    """
    a, b, c = 0.1, 0.1, 14.0
    DT, T_END = 0.001, 14.0
    n_steps   = int(T_END / DT)
    n_states, n_basis = 3, 10
    n_params  = n_states * n_basis    # 30

    # True θ* (30):  basis [1, p, q, r, p², q², r², pq, pr, qr]
    # ṗ = -q - r           → q=-1, r=-1
    # q̇ = p + a·q         → p=+1, q=+a
    # ṙ = b + r·p - c·r   → const=b, r=-c, pr=+1
    true_theta = np.zeros(n_params)
    true_theta[2] = -1.0;   true_theta[3] = -1.0          # ṗ block (0..9)
    true_theta[10 + 1] = 1.0;  true_theta[10 + 2] = a     # q̇ block (10..19)
    true_theta[20] = b;  true_theta[20 + 3] = -c;  true_theta[20 + 8] = 1.0  # ṙ block (20..29)

    print("\n  [2b] Rössler Attractor — a=0.1, b=0.1, c=14.0")

    def rossler_ode(_t, x):
        p, q, r = x
        return [-q - r, p + a * q, b + r * (p - c)]

    t_eval = np.arange(n_steps, dtype=np.float64) * DT
    sol    = solve_ivp(rossler_ode, (0.0, t_eval[-1] + DT), [0.1, 0.1, 0.1],
                       method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    X_true = sol.y.T.copy()

    rng = np.random.default_rng(13)
    Y   = X_true + rng.standard_normal(X_true.shape) * 0.01

    def phi_rossler(y):
        p, q, r = y
        return DT * np.array([1, p, q, r, p**2, q**2, r**2, p*q, p*r, q*r])

    Psi_seq = np.array([block_psi(phi_rossler(Y[k]), n_states) for k in range(n_steps)])

    obs = WyNDAObserver(
        n_states=n_states, n_params=n_params,
        lambda_x=0.9990, lambda_theta=0.99970,
        P_x0=20.0  * np.eye(n_states),
        P_theta0=2000.0 * np.eye(n_params),
        R_x=1e-4 * np.eye(n_states),
        R_theta=5e-4 * np.eye(n_states),
        x0_hat=np.zeros(n_states),
        theta0_hat=np.zeros(n_params),
    )

    x_hat_log    = np.empty((n_steps, n_states))
    theta_hat_log = np.empty((n_steps, n_params))
    for k in range(n_steps):
        st = obs.step(y=Y[k], Psi=Psi_seq[k])
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

    eps_theta = np.linalg.norm(true_theta - theta_hat_log, axis=1)
    th_11000  = theta_hat_log[10999]
    th_final  = theta_hat_log[-1]

    print(f"    ε_θ at step 11000 : {eps_theta[10999]:.4f}")
    print(f"    ε_θ at step {n_steps}: {eps_theta[-1]:.4f}")
    print(f"    â = {th_11000[10+2]:.4f}  (true: {a})   "
          f"b̂ = {th_11000[20]:.4f}  (true: {b})   "
          f"ĉ = {-th_11000[20+3]:.4f}  (true: {c})")

    t = t_eval
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Example 2b — Rössler Attractor (a=0.1, b=0.1, c=14)", fontweight="bold")

    ax = axes[0]
    ax.plot(X_true[:, 0], X_true[:, 1], "k", lw=0.3, alpha=0.5, label="True $(p,q)$")
    ax.plot(x_hat_log[:, 0], x_hat_log[:, 1], "r", lw=0.3, alpha=0.5, label="Estimated")
    ax.set(xlabel="p", ylabel="q", title="Phase Plane (p–q)")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.axhline(a, color="blue",  ls="--", lw=1, label=rf"True $a={a}$")
    ax.axhline(b, color="green", ls="--", lw=1, label=rf"True $b={b}$")
    ax.axhline(-c, color="red",  ls="--", lw=1, label=rf"True $-c={-c}$")
    ax.plot(t, theta_hat_log[:, 10+2],  color="blue",  lw=1, label=r"$\hat{a}$")
    ax.plot(t, theta_hat_log[:, 20],    color="green", lw=1, label=r"$\hat{b}$")
    ax.plot(t, theta_hat_log[:, 20+3],  color="red",   lw=1, label=r"$-\hat{c}$")
    ax.axvline(11.0, color="gray", ls="--", lw=1, label="11 s mark")
    ax.set(xlabel="Time (s)", ylabel="Parameter", title="Key Parameter Convergence")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.semilogy(t, eps_theta + 1e-12, color="darkorange", lw=1.2)
    ax.axvline(11.0, color="gray", ls="--", lw=1, label="11 s mark")
    ax.set(xlabel="Time (s)", ylabel=r"$\varepsilon_\theta$ (log)", title="Parameter Error")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    out = PLOTS_DIR / "ex2b_rossler.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Plot saved → {out}")

    return {"system": "Rossler", "eps_theta_11000": float(eps_theta[10999]),
            "a_hat": float(th_final[10+2]), "b_hat": float(th_final[20]),
            "c_hat": float(-th_final[20+3])}


# ============================================================
# 2c. LOTKA–VOLTERRA (Predator–Prey)
# ============================================================
def run_lotka_volterra() -> dict:
    """
    Identify α, β, δ, γ of the Lotka–Volterra system.

    ṗ = αp - βpq      α=1.0, β=0.2
    q̇ = δpq - γq      δ=0.1, γ=0.2

    Basis (6 terms): [1, p, q, p², q², pq]  → 12 params  (2 × 6)
    Δt = 0.01 s,  T = 18 s  (1 800 steps; convergence check at ≤ 1 400)
    """
    alpha, beta, delta, gamma = 1.0, 0.2, 0.1, 0.2
    DT, T_END = 0.01, 18.0
    n_steps   = int(T_END / DT)
    n_states, n_basis = 2, 6
    n_params  = n_states * n_basis   # 12

    # True θ* (12): basis [1, p, q, p², q², pq]
    # ṗ = α·p - β·pq  → p=α, pq=-β
    # q̇ = δ·pq - γ·q → q=-γ, pq=δ
    true_theta = np.zeros(n_params)
    true_theta[1] = alpha;    true_theta[5] = -beta       # ṗ block (0..5)
    true_theta[6 + 2] = -gamma;  true_theta[6 + 5] = delta  # q̇ block (6..11)

    print("\n  [2c] Lotka–Volterra — α=1.0, β=0.2, δ=0.1, γ=0.2")

    def lv_ode(_t, x):
        p, q = x
        return [alpha * p - beta * p * q, delta * p * q - gamma * q]

    t_eval = np.arange(n_steps, dtype=np.float64) * DT
    sol    = solve_ivp(lv_ode, (0.0, t_eval[-1] + DT), [10.0, 5.0],
                       method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    X_true = sol.y.T.copy()

    rng = np.random.default_rng(21)
    Y   = X_true + rng.standard_normal(X_true.shape) * 0.05

    def phi_lv(y):
        p, q = y
        return DT * np.array([1.0, p, q, p**2, q**2, p*q])

    Psi_seq = np.array([block_psi(phi_lv(Y[k]), n_states) for k in range(n_steps)])

    obs = WyNDAObserver(
        n_states=n_states, n_params=n_params,
        lambda_x=0.990, lambda_theta=0.9950,
        P_x0=200.0  * np.eye(n_states),
        P_theta0=500.0 * np.eye(n_params),
        R_x=1e-3 * np.eye(n_states),
        R_theta=1e-3 * np.eye(n_states),
        x0_hat=np.zeros(n_states),
        theta0_hat=np.zeros(n_params),
    )

    x_hat_log    = np.empty((n_steps, n_states))
    theta_hat_log = np.empty((n_steps, n_params))
    for k in range(n_steps):
        st = obs.step(y=Y[k], Psi=Psi_seq[k])
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

    eps_theta = np.linalg.norm(true_theta - theta_hat_log, axis=1)
    th_1400   = theta_hat_log[1399]
    th_final  = theta_hat_log[-1]

    print(f"    ε_θ at step 1400  : {eps_theta[1399]:.4f}")
    print(f"    ε_θ at step {n_steps}: {eps_theta[-1]:.4f}")
    print(f"    α̂={th_1400[1]:.3f}  β̂={-th_1400[5]:.3f}  "
          f"δ̂={th_1400[6+5]:.3f}  γ̂={-th_1400[6+2]:.3f}  "
          f"(true: α=1.0, β=0.2, δ=0.1, γ=0.2)")

    t = t_eval
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Example 2c — Lotka–Volterra (α=1, β=0.2, δ=0.1, γ=0.2)",
                 fontweight="bold")

    ax = axes[0]
    ax.plot(t, X_true[:, 0], "k--",    lw=1,   label="Prey true")
    ax.plot(t, X_true[:, 1], "b--",    lw=1,   label="Pred. true")
    ax.plot(t, x_hat_log[:, 0], "r",   lw=0.9, label="Prey est.")
    ax.plot(t, x_hat_log[:, 1], "m",   lw=0.9, label="Pred. est.")
    ax.axvline(14.0, color="gray", ls="--", lw=0.8, label="14 s")
    ax.set(xlabel="Time (s)", ylabel="Population", title="Prey–Predator Tracking")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    ax = axes[1]
    for (idx, lb, clr) in [(1, r"$\hat{\alpha}$", "red"), (5, r"$-\hat{\beta}$", "orange"),
                           (6+5, r"$\hat{\delta}$", "blue"), (6+2, r"$-\hat{\gamma}$", "purple")]:
        ax.plot(t, theta_hat_log[:, idx], color=clr, lw=1, label=lb)
    for (val, clr) in [(alpha, "red"), (-beta, "orange"), (delta, "blue"), (-gamma, "purple")]:
        ax.axhline(val, color=clr, ls="--", lw=0.8)
    ax.axvline(14.0, color="gray", ls="--", lw=1, label="14 s")
    ax.set(xlabel="Time (s)", ylabel="Parameter", title="Parameter Convergence")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.semilogy(t, eps_theta + 1e-12, color="darkorange", lw=1.2)
    ax.axvline(14.0, color="gray", ls="--", lw=1, label="14 s mark")
    ax.set(xlabel="Time (s)", ylabel=r"$\varepsilon_\theta$ (log)", title="Parameter Error")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    out = PLOTS_DIR / "ex2c_lotka_volterra.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Plot saved → {out}")

    return {"system": "LotkaVolterra", "eps_theta_1400": float(eps_theta[1399]),
            "alpha_hat": float(th_final[1]), "beta_hat": float(-th_final[5]),
            "delta_hat": float(th_final[6+5]), "gamma_hat": float(-th_final[6+2])}


# ============================================================
# 2d. VAN DER POL OSCILLATOR
# ============================================================
def run_vanderpol() -> dict:
    """
    Identify μ of the Van der Pol oscillator.

    ṗ = q
    q̇ = μ(1-p²)q - p  =  -p + μq - μp²q

    Basis (8 terms): [1, p, q, p², q², pq, p²q, pq²]  → 16 params (2 × 8)
    Δt = 0.01 s,  T = 15 s  (1 500 steps; convergence check at ≤ 1 200)
    """
    mu = 1.2
    DT, T_END = 0.01, 15.0
    n_steps   = int(T_END / DT)
    n_states, n_basis = 2, 8
    n_params  = n_states * n_basis   # 16

    # True θ* (16): basis [1, p, q, p², q², pq, p²q, pq²]
    # ṗ = q           → q=1.0
    # q̇ = -p + μq - μp²q → p=-1, q=μ, p²q=-μ
    true_theta = np.zeros(n_params)
    true_theta[2] = 1.0                                        # ṗ block (0..7)
    true_theta[8 + 1] = -1.0                                   # q̇ block (8..15): p
    true_theta[8 + 2] =  mu                                    # q
    true_theta[8 + 6] = -mu                                    # p²q  (index 6 in basis)

    print("\n  [2d] Van der Pol Oscillator — μ=1.2")

    def vdp_ode(_t, x):
        p, q = x
        return [q, mu * (1 - p**2) * q - p]

    t_eval = np.arange(n_steps, dtype=np.float64) * DT
    sol    = solve_ivp(vdp_ode, (0.0, t_eval[-1] + DT), [2.0, 0.0],
                       method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    X_true = sol.y.T.copy()

    rng = np.random.default_rng(33)
    Y   = X_true + rng.standard_normal(X_true.shape) * 0.01

    def phi_vdp(y):
        p, q = y
        return DT * np.array([1.0, p, q, p**2, q**2, p*q, p**2*q, p*q**2])

    Psi_seq = np.array([block_psi(phi_vdp(Y[k]), n_states) for k in range(n_steps)])

    obs = WyNDAObserver(
        n_states=n_states, n_params=n_params,
        lambda_x=0.990, lambda_theta=0.9950,
        P_x0=50.0  * np.eye(n_states),
        P_theta0=500.0 * np.eye(n_params),
        R_x=1e-4 * np.eye(n_states),
        R_theta=1e-3 * np.eye(n_states),
        x0_hat=np.array([1.0, 0.0]),
        theta0_hat=np.zeros(n_params),
    )

    x_hat_log    = np.empty((n_steps, n_states))
    theta_hat_log = np.empty((n_steps, n_params))
    for k in range(n_steps):
        st = obs.step(y=Y[k], Psi=Psi_seq[k])
        x_hat_log[k]    = st.x_hat
        theta_hat_log[k] = st.theta_hat

    eps_theta = np.linalg.norm(true_theta - theta_hat_log, axis=1)
    th_1200   = theta_hat_log[1199]
    th_final  = theta_hat_log[-1]

    print(f"    ε_θ at step 1200  : {eps_theta[1199]:.4f}")
    print(f"    ε_θ at step {n_steps}: {eps_theta[-1]:.4f}")
    print(f"    μ̂ (from q block q-coeff) = {th_1200[8+2]:.4f}  (true: {mu})")
    print(f"    μ̂ (from q block p²q-coeff, neg) = {-th_1200[8+6]:.4f}  (true: {mu})")

    t = t_eval
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Example 2d — Van der Pol Oscillator (μ={mu})", fontweight="bold")

    ax = axes[0]
    ax.plot(X_true[:, 0], X_true[:, 1], "k--", lw=0.8, alpha=0.7, label="True")
    ax.plot(x_hat_log[:, 0], x_hat_log[:, 1], "r", lw=0.8, alpha=0.7, label="Estimated")
    ax.set(xlabel="p", ylabel="q", title="Phase Portrait (Limit Cycle)")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.axhline(mu,  color="blue",  ls="--", lw=1, label=rf"True $\mu={mu}$")
    ax.axhline(-mu, color="red",   ls="--", lw=1, label=rf"True $-\mu={-mu}$")
    ax.plot(t, theta_hat_log[:, 8+2],  color="blue", lw=1,
            label=r"$\hat{\theta}_{q}$ (q-coeff in q̇)")
    ax.plot(t, theta_hat_log[:, 8+6],  color="red",  lw=1,
            label=r"$\hat{\theta}_{p^2q}$ ($p^2q$-coeff in q̇, neg)")
    ax.axvline(12.0, color="gray", ls="--", lw=0.8, label="12 s")
    ax.set(xlabel="Time (s)", ylabel="Parameter", title=r"$\mu$ Identification")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.semilogy(t, eps_theta + 1e-12, color="darkorange", lw=1.2)
    ax.axvline(12.0, color="gray", ls="--", lw=1, label="12 s mark")
    ax.set(xlabel="Time (s)", ylabel=r"$\varepsilon_\theta$ (log)", title="Parameter Error")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    out = PLOTS_DIR / "ex2d_vanderpol.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Plot saved → {out}")

    return {"system": "VanDerPol", "eps_theta_1200": float(eps_theta[1199]),
            "mu_hat_q": float(th_final[8+2]),
            "mu_hat_p2q": float(-th_final[8+6])}


# ============================================================
# Main runner
# ============================================================
def run_example() -> dict:
    print("\n" + "=" * 64)
    print("  Example 2 — Nonlinear & Chaotic / Biological Systems")
    print("=" * 64)
    results = {}
    results.update(run_lorenz())
    results.update(run_rossler())
    results.update(run_lotka_volterra())
    results.update(run_vanderpol())
    return results


if __name__ == "__main__":
    run_example()
