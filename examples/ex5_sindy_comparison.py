"""
Example 5: WyNDA vs. Batch SINDy -- Online Tracking of Sudden Parameter Drift
===============================================================================
System: Mass-Spring-Damper with PE forcing and piecewise spring constant.

    x1_dot = x2
    x2_dot = -(k(t)/m)*x1 - (b/m)*x2 + u(t)/m

    Phase 1 (0.0 <= t < 2.5 s):  k = 84.0 N/m
    Phase 2 (2.5 <= t <= 5.0 s): k = 40.0 N/m  (sudden stiffness loss)

Algorithms (both run on the SAME trajectory)
--------------------------------------------
A) WyNDA  -- online streaming adaptive observer.
   Exponential forgetting (lambda_theta=0.998, tau~0.5s) discounts pre-drift
   data so the new k is identified within ~2 s of the drift onset.

B) SINDy  -- batch ridge-regression mimic (no sklearn/scipy.optimize).
   Re-fits every 200 steps over the ENTIRE historical window [0..k].
   Pre-drift data permanently contaminates the regression: the estimate
   converges to a weighted mean of k_init and k_final, never reaching 40.

Reference: MethodsX 12 (2024) 102625 vs SINDy [Brunton 2016]
"""
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
from pywynda import WyNDAObserver

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Physical constants ──────────────────────────────────────────────────────
M        = 1.0
B        = 0.9
K_INIT   = 84.0
K_FINAL  = 40.0
T_DRIFT  = 2.5
DT       = 0.001
T_END    = 5.0
N_STEPS  = int(T_END / DT)
N_STATES = 2
N_BASIS  = 6        # [x1, x2, x1^2, x2^2, x1*x2, u]
N_PARAMS = N_STATES * N_BASIS   # 12
SIGMA_NOISE  = 0.05
SINDY_BATCH  = 200
SINDY_ALPHA  = 1e-3
LATENCY_TOL  = 5.0
DRIFT_STEP   = int(T_DRIFT / DT)


def k_of_t(t: float) -> float:
    return K_INIT if t < T_DRIFT else K_FINAL


def u_force(t: float) -> float:
    """Multi-frequency PE excitation (two incommensurate sinusoids)."""
    return 3.0 * np.sin(2.0 * np.pi * 1.5 * t) + 2.0 * np.sin(2.0 * np.pi * 3.7 * t)


def generate_data(seed: int = 0):
    t_eval = np.arange(N_STEPS, dtype=np.float64) * DT
    U = np.array([u_force(ti) for ti in t_eval])

    def msd_ode(t, x):
        k = k_of_t(t)
        u = u_force(t)
        return [x[1], -(k / M) * x[0] - (B / M) * x[1] + u / M]

    sol = solve_ivp(msd_ode, (0.0, t_eval[-1] + DT), [2.0, 0.0],
                    method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12, max_step=DT)
    X_true = sol.y.T.copy()
    rng = np.random.default_rng(seed)
    Y = X_true + rng.standard_normal(X_true.shape) * SIGMA_NOISE
    K_true_vec = np.array([k_of_t(ti) for ti in t_eval])
    return t_eval, X_true, Y, U, K_true_vec


def phi_raw(y: np.ndarray, u: float) -> np.ndarray:
    x1, x2 = float(y[0]), float(y[1])
    return np.array([x1, x2, x1**2, x2**2, x1 * x2, float(u)])


def build_psi_wynda(y: np.ndarray, u: float) -> np.ndarray:
    """WyNDA block-diagonal Psi (2 x 12), DT-scaled."""
    p = phi_raw(y, u) * DT
    Psi = np.zeros((N_STATES, N_PARAMS), dtype=np.float64)
    Psi[0, :N_BASIS] = p
    Psi[1, N_BASIS:] = p
    return Psi


def make_wynda_observer() -> WyNDAObserver:
    """
    lambda_theta=0.998 gives forgetting tau = DT/(1-0.998) = 0.5 s.
    Data older than 3*tau = 1.5 s is down-weighted by ~95%.
    This enables adaptation to a step-change drift within ~1-2 s.
    R_theta=5e-3 prevents P_theta runaway during the sudden-drift transient.
    """
    return WyNDAObserver(
        n_states=N_STATES, n_params=N_PARAMS,
        lambda_x=0.9995,
        lambda_theta=0.998,
        P_x0=100.0 * np.eye(N_STATES),
        P_theta0=500.0 * np.eye(N_PARAMS),
        R_x=SIGMA_NOISE**2 * np.eye(N_STATES),
        R_theta=5e-3 * np.eye(N_STATES),
        x0_hat=np.zeros(N_STATES),
        theta0_hat=np.zeros(N_PARAMS),
    )


def sindy_batch_solve(Y_hist: np.ndarray, U_hist: np.ndarray) -> np.ndarray:
    """
    SINDy over full history [0..k] via ridge-regularised NumPy solve.
    No sklearn, no scipy.optimize -- Zero-Optimization compliant.
    Derivatives estimated by central finite differences on noisy Y.
    Returns Xi: (n_basis x n_states).  Xi[0, 1] = -(k/m).
    """
    N = len(Y_hist)
    if N < 5:
        return np.zeros((N_BASIS, N_STATES))
    Theta = np.vstack([phi_raw(Y_hist[i], U_hist[i]) for i in range(N)])
    X_dot = np.zeros((N, N_STATES))
    X_dot[1:-1] = (Y_hist[2:] - Y_hist[:-2]) / (2.0 * DT)
    X_dot[0]    = (Y_hist[1]  - Y_hist[0])   / DT
    X_dot[-1]   = (Y_hist[-1] - Y_hist[-2])  / DT
    A   = Theta.T @ Theta + SINDY_ALPHA * np.eye(N_BASIS)
    Rhs = Theta.T @ X_dot
    return np.linalg.solve(A, Rhs)


def extract_k_wynda(theta_hat: np.ndarray) -> float:
    """
    theta_hat[N_BASIS] = -(k/m) in the block-diagonal DT-scaled formulation.
    k_hat = -theta_hat[N_BASIS] * M.
    """
    return -float(theta_hat[N_BASIS]) * M


def extract_k_sindy(Xi: np.ndarray) -> float:
    """Xi[0, 1] = -(k/m) in the SINDy formulation.  k_hat = -Xi[0,1]*M."""
    return -float(Xi[0, 1]) * M


def run_example() -> dict:
    print("\n" + "=" * 68)
    print("  Example 5 -- WyNDA vs. Batch SINDy: Non-Stationary Drift")
    print("=" * 68)
    print(f"\n  System : MSD | k: {K_INIT} N/m -> {K_FINAL} N/m at t={T_DRIFT} s")
    print(f"  WyNDA  : lambda_theta=0.998  (forgetting tau=0.5 s)")
    print(f"  SINDy  : ridge alpha={SINDY_ALPHA}, batch update every {SINDY_BATCH} steps\n")

    t_eval, X_true, Y, U, K_true_vec = generate_data(seed=0)

    theta_hat_log      = np.empty((N_STEPS, N_PARAMS))
    x_hat_log          = np.empty((N_STEPS, N_STATES))
    k_wynda_log        = np.full(N_STEPS, np.nan)
    k_sindy_log        = np.full(N_STEPS, np.nan)
    sindy_update_steps = []
    sindy_xi_last      = np.zeros((N_BASIS, N_STATES))

    obs = make_wynda_observer()

    for k in range(N_STEPS):
        # Algorithm A: WyNDA (one sample at a time)
        Psi = build_psi_wynda(Y[k], U[k])
        st  = obs.step(y=Y[k], Psi=Psi)
        theta_hat_log[k] = st.theta_hat
        x_hat_log[k]     = st.x_hat
        k_wynda_log[k]   = extract_k_wynda(st.theta_hat)

        # Algorithm B: SINDy (batch, growing window, update every SINDY_BATCH steps)
        if (k + 1) % SINDY_BATCH == 0:
            sindy_xi_last = sindy_batch_solve(Y[:k+1], U[:k+1])
            sindy_update_steps.append(k)
        k_sindy_log[k] = extract_k_sindy(sindy_xi_last)

    # ── Metrics ──────────────────────────────────────────────────────────────
    wynda_full_rmse = float(np.sqrt(np.nanmean((k_wynda_log - K_true_vec) ** 2)))
    sindy_full_rmse = float(np.sqrt(np.nanmean((k_sindy_log - K_true_vec) ** 2)))
    wynda_post_rmse = float(np.sqrt(np.nanmean((k_wynda_log[DRIFT_STEP:] - K_FINAL) ** 2)))
    sindy_post_rmse = float(np.sqrt(np.nanmean((k_sindy_log[DRIFT_STEP:] - K_FINAL) ** 2)))
    eps_x = np.linalg.norm(X_true - x_hat_log, axis=1)

    def _latency(arr):
        post = arr[DRIFT_STEP:]
        return next((i for i, v in enumerate(post) if abs(v - K_FINAL) < LATENCY_TOL), None)

    wynda_lat = _latency(k_wynda_log)
    sindy_lat = _latency(k_sindy_log)

    print("  === WyNDA ===")
    print(f"    Full-run k RMSE   : {wynda_full_rmse:7.3f} N/m")
    print(f"    Post-drift k RMSE : {wynda_post_rmse:7.3f} N/m")
    if wynda_lat is not None:
        print(f"    Detection latency : {wynda_lat} steps  ({wynda_lat * DT * 1e3:.0f} ms)")
    else:
        print(f"    Detection latency : > T_END (did not converge within {LATENCY_TOL} N/m)")
    print(f"    k_hat @ t=5.0 s   : {k_wynda_log[-1]:.2f} N/m  (true: {K_FINAL})")

    print(f"\n  === SINDy (batch, growing window) ===")
    print(f"    Full-run k RMSE   : {sindy_full_rmse:7.3f} N/m")
    print(f"    Post-drift k RMSE : {sindy_post_rmse:7.3f} N/m")
    if sindy_lat is not None:
        print(f"    Detection latency : {sindy_lat} steps  ({sindy_lat * DT * 1e3:.0f} ms)")
    else:
        print(f"    Detection latency : > T_END (expected -- historical contamination)")
    print(f"    k_hat @ t=5.0 s   : {k_sindy_log[-1]:.2f} N/m  (true: {K_FINAL})")

    if sindy_post_rmse > 0 and wynda_post_rmse > 0:
        ratio = sindy_post_rmse / wynda_post_rmse
        print(f"\n  Post-drift RMSE advantage: SINDy is {ratio:.1f}x worse than WyNDA\n")

    _plot(t_eval, X_true, x_hat_log, eps_x, K_true_vec,
          k_wynda_log, k_sindy_log, sindy_update_steps,
          wynda_full_rmse, sindy_full_rmse,
          wynda_post_rmse, sindy_post_rmse,
          wynda_lat, sindy_lat)

    return {
        "wynda_full_rmse":  wynda_full_rmse,
        "wynda_post_rmse":  wynda_post_rmse,
        "wynda_latency_ms": wynda_lat * DT * 1e3 if wynda_lat is not None else None,
        "sindy_full_rmse":  sindy_full_rmse,
        "sindy_post_rmse":  sindy_post_rmse,
        "sindy_latency_ms": sindy_lat * DT * 1e3 if sindy_lat is not None else None,
    }


def _plot(t, X_true, x_hat, eps_x, K_true,
          k_wynda, k_sindy, sindy_update_steps,
          wynda_full_rmse, sindy_full_rmse,
          wynda_post_rmse, sindy_post_rmse,
          wynda_lat, sindy_lat):

    WYNDA_CLR = "#2196F3"
    SINDY_CLR = "#F44336"
    TRUE_CLR  = "#1A1A1A"
    DRIFT_CLR = "#FF9800"

    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    fig.suptitle(
        "Example 5 -- WyNDA vs. Batch SINDy: Online Tracking of Non-Stationary Parameter Drift\n"
        "MSD: k(t) steps 84->40 N/m at t=2.5 s  |  "
        "WyNDA: streaming observer (lambda_theta=0.998, tau=0.5 s)  |  "
        "SINDy: growing-window ridge regression (batch, re-fit every 200 steps)",
        fontsize=9.5, fontweight="bold",
    )

    # ── (0,0): Full-run k(t) comparison ─────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(t, K_true,  color=TRUE_CLR,  lw=2.4, ls="--", label="True k(t)",       zorder=5)
    ax.plot(t, k_wynda, color=WYNDA_CLR, lw=1.3,           label="WyNDA k-hat",     zorder=4)
    ax.plot(t, k_sindy, color=SINDY_CLR, lw=1.3,           label="SINDy k-hat",     zorder=3)
    for step in sindy_update_steps:
        ax.axvline(t[step], color=SINDY_CLR, lw=0.3, alpha=0.22)
    ax.axvline(T_DRIFT, color=DRIFT_CLR, ls="--", lw=2.0, label="Drift onset (t=2.5 s)")
    ax.axhline(K_INIT,  color=TRUE_CLR,  ls=":", lw=0.7, alpha=0.3)
    ax.axhline(K_FINAL, color=TRUE_CLR,  ls=":", lw=0.7, alpha=0.3)
    ax.set(xlabel="Time (s)", ylabel="k-hat (N/m)", title="Spring Constant Tracking: Full 5 s Run")
    ax.set_ylim(-8, 120)
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3)
    ax.annotate(
        f"SINDy contaminated by pre-drift\nhistory: stuck near {k_sindy[-1]:.0f} N/m\n(true: {K_FINAL} N/m)",
        xy=(4.8, float(k_sindy[-1])), xytext=(3.2, 72), fontsize=7, color=SINDY_CLR,
        arrowprops=dict(arrowstyle="->", color=SINDY_CLR, lw=0.9))
    if wynda_lat is not None:
        t_lat = T_DRIFT + wynda_lat * DT
        ax.annotate(
            f"WyNDA settles:\n~{wynda_lat * DT * 1e3:.0f} ms latency",
            xy=(t_lat, K_FINAL + 2), xytext=(t_lat + 0.2, 18),
            fontsize=7, color=WYNDA_CLR,
            arrowprops=dict(arrowstyle="->", color=WYNDA_CLR, lw=0.9))

    # ── (0,1): x1 state tracking ─────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(t, X_true[:, 0], color=TRUE_CLR,  lw=1.6, ls="--", label="x1 true")
    ax.plot(t, x_hat[:, 0],  color=WYNDA_CLR, lw=1.0,           label="x1-hat (WyNDA)")
    ax.axvline(T_DRIFT, color=DRIFT_CLR, ls="--", lw=1.8)
    ax.set(xlabel="Time (s)", ylabel="Position (m)", title="State x1 Tracking (WyNDA observer)")
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3)

    # ── (0,2): x2 state tracking ─────────────────────────────────────────────
    ax = axes[0, 2]
    ax.plot(t, X_true[:, 1], color=TRUE_CLR,  lw=1.6, ls="--", label="x2 true")
    ax.plot(t, x_hat[:, 1],  color=WYNDA_CLR, lw=1.0,           label="x2-hat (WyNDA)")
    ax.axvline(T_DRIFT, color=DRIFT_CLR, ls="--", lw=1.8)
    ax.set(xlabel="Time (s)", ylabel="Velocity (m/s)", title="State x2 Tracking (WyNDA observer)")
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3)

    # ── (1,0): Post-drift zoom 2.0-4.5 s ─────────────────────────────────────
    ax = axes[1, 0]
    Z0, Z1 = int(2.0 / DT), int(4.5 / DT)
    tz = t[Z0:Z1]
    ax.plot(tz, K_true[Z0:Z1],  color=TRUE_CLR,  lw=2.4, ls="--", label="True k(t)")
    ax.plot(tz, k_wynda[Z0:Z1], color=WYNDA_CLR, lw=1.3,           label="WyNDA")
    ax.plot(tz, k_sindy[Z0:Z1], color=SINDY_CLR, lw=1.3,           label="SINDy")
    ax.axvline(T_DRIFT, color=DRIFT_CLR, ls="--", lw=2.0, label="Drift onset")
    ax.axhline(K_FINAL, color=TRUE_CLR,  ls=":", lw=0.7, alpha=0.35)
    if wynda_lat is not None:
        t_lat = T_DRIFT + wynda_lat * DT
        ax.axvline(t_lat, color=WYNDA_CLR, ls=":", lw=1.4)
        ax.text(t_lat + 0.03, K_FINAL + 5,
                f"WyNDA within {LATENCY_TOL:.0f} N/m\n({wynda_lat * DT * 1e3:.0f} ms)",
                fontsize=7, color=WYNDA_CLR)
    ax.set(xlabel="Time (s)", ylabel="k-hat (N/m)",
           title="Post-Drift Zoom [t = 2.0 to 4.5 s]",
           xlim=(2.0, 4.5), ylim=(25, 105))
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3)

    # ── (1,1): |k_hat - k_true| log-scale ────────────────────────────────────
    ax = axes[1, 1]
    err_w = np.abs(k_wynda - K_true)
    err_s = np.abs(k_sindy - K_true)
    ax.semilogy(t, err_w + 1e-3, color=WYNDA_CLR, lw=1.2, label="WyNDA |Dk|")
    ax.semilogy(t, err_s + 1e-3, color=SINDY_CLR, lw=1.2, label="SINDy |Dk|")
    ax.axvline(T_DRIFT, color=DRIFT_CLR, ls="--", lw=1.8, label="Drift onset")
    ax.axhline(LATENCY_TOL, color="gray", ls=":", lw=1.0,
               label=f"{LATENCY_TOL} N/m convergence threshold")
    ax.set(xlabel="Time (s)", ylabel="|k-hat - k_true|  (N/m, log)",
           title="Spring Constant Estimation Error (log scale)")
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3, which="both")

    # ── (1,2): Summary bar chart ──────────────────────────────────────────────
    ax = axes[1, 2]
    labels = ["Full-Run\nRMSE (N/m)", "Post-Drift\nRMSE (N/m)"]
    w_v    = [wynda_full_rmse, wynda_post_rmse]
    s_v    = [sindy_full_rmse, sindy_post_rmse]
    xp     = np.arange(2)
    bw     = 0.30
    bw_b = ax.bar(xp - bw / 2, w_v, bw, color=WYNDA_CLR, alpha=0.85, label="WyNDA")
    bs_b = ax.bar(xp + bw / 2, s_v, bw, color=SINDY_CLR, alpha=0.85, label="SINDy")
    for bar in list(bw_b) + list(bs_b):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    w_lat_s = f"{wynda_lat * DT * 1e3:.0f} ms" if wynda_lat else "> T_END"
    s_lat_s = "> T_END (never)" if sindy_lat is None else f"{sindy_lat * DT * 1e3:.0f} ms"
    if wynda_post_rmse > 0 and sindy_post_rmse > 0:
        ratio_s = f"  ({sindy_post_rmse / wynda_post_rmse:.1f}x RMSE advantage)"
    else:
        ratio_s = ""
    lat_text = (
        f"Detection latency (tol = {LATENCY_TOL:.0f} N/m):\n"
        f"  WyNDA : {w_lat_s}\n"
        f"  SINDy : {s_lat_s}\n"
        f"{ratio_s}"
    )
    ax.text(0.97, 0.97, lat_text, transform=ax.transAxes,
            fontsize=7.5, va="top", ha="right",
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    ax.set(xticks=xp, xticklabels=labels, ylabel="RMSE (N/m)",
           title="Quantitative Comparison: WyNDA vs. SINDy")
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(bottom=0)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = PLOTS_DIR / "ex5_sindy_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved -> {out}")


if __name__ == "__main__":
    run_example()
