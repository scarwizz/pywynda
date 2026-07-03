"""
pywynda.core
============

Core adaptive observer implementing the WyNDA (Wide-Array of Nonlinear
Dynamics Approximation) framework.

Mathematical Basis
------------------
The discrete-time state model is::

    x(k+1) = x(k) + Ψ(y(k), u(k)) · θ

where ``x`` is the n-dimensional state, ``θ`` is the p-dimensional parameter
vector, and ``Ψ(y,u)`` is the (n×p) regressor matrix of basis functions.
The sensor measurement model is::

    y(k) = x(k) + v(k),    v ~ N(0, R_x)

The observer updates proceed in two sub-phases per discrete step k:

**Measurement Update (Eqs. 9–14, MethodsX 2024, 102625)**

1.  K_x(k)      = P_x(k|k-1) · [P_x(k|k-1) + R_x(k)]⁻¹
2.  Ω(k)        = Γ(k|k-1) · P_θ(k|k-1) · Γᵀ(k|k-1)  +  R_θ(k)
3.  K_θ(k)      = P_θ(k|k-1) · Γᵀ(k|k-1) · Ω(k)⁻¹
4.  Γ(k|k)      = [I − K_x(k)] · Γ(k|k-1)
5.  x̄(k|k)     = x̄(k|k-1) + [K_x(k) + Γ(k|k)·K_θ(k)] · [y(k) − x̄(k|k-1)]
6.  θ̄(k|k)     = θ̄(k|k-1) − K_θ(k) · [y(k) − x̄(k|k-1)]

**Prediction Phase (Eqs. 15–19)**

7.  x̄(k+1|k)   = x̄(k|k) + Ψ(y(k),u(k)) · θ̄(k|k)
8.  θ̄(k+1|k)   = θ̄(k|k)
9.  P_x(k+1|k)  = λ_x⁻¹ · [I − K_x(k)] · P_x(k|k-1)
10. P_θ(k+1|k)  = λ_θ⁻¹ · [I − K_θ(k)·Γ(k|k-1)] · P_θ(k|k-1)
11. Γ(k+1|k)    = Γ(k|k) − Ψ(y(k), u(k))

All matrix inversions are handled via ``numpy.linalg.solve`` for numerical
stability — no explicit ``.inv()`` calls are made anywhere.

Notes
-----
* This module contains **only** mathematical observer logic.
* No plotting, no file I/O, no dataset ingestion.
* All operations are vectorised via NumPy.

References
----------
Hasan, A. (2024). WyNDA: A Method to Discover Mathematical Models of
    Nonlinear Dynamical Systems. *MethodsX*, 12, 102625.
    https://doi.org/10.1016/j.mex.2024.102625
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ObserverState:
    """Snapshot of the observer's internal state at a single time step k.

    All arrays are **post-update** (i.e., they reflect the ``k|k`` estimates
    and the ``k+1|k`` predictions ready for the next step).

    Attributes
    ----------
    x_hat : NDArray[np.float64]
        A-posteriori state estimate ``x̄(k|k)``, shape ``(n,)``.
    theta_hat : NDArray[np.float64]
        A-posteriori parameter estimate ``θ̄(k|k)``, shape ``(p,)``.
    x_pred : NDArray[np.float64]
        A-priori (one-step-ahead) state prediction ``x̄(k+1|k)``, shape ``(n,)``.
    theta_pred : NDArray[np.float64]
        A-priori parameter prediction ``θ̄(k+1|k)``, shape ``(p,)``.
    P_x : NDArray[np.float64]
        Predicted state error covariance ``P_x(k+1|k)``, shape ``(n, n)``.
    P_theta : NDArray[np.float64]
        Predicted parameter error covariance ``P_θ(k+1|k)``, shape ``(p, p)``.
    Gamma : NDArray[np.float64]
        Predicted coupling matrix ``Γ(k+1|k)``, shape ``(n, p)``.
    K_x : NDArray[np.float64]
        State observer gain ``K_x(k)``, shape ``(n, n)``.
    K_theta : NDArray[np.float64]
        Parameter observer gain ``K_θ(k)``, shape ``(p, n)``.
    innovation : NDArray[np.float64]
        Measurement residual ``y(k) − x̄(k|k-1)``, shape ``(n,)``.
    """

    x_hat: NDArray[np.float64]
    theta_hat: NDArray[np.float64]
    x_pred: NDArray[np.float64]
    theta_pred: NDArray[np.float64]
    P_x: NDArray[np.float64]
    P_theta: NDArray[np.float64]
    Gamma: NDArray[np.float64]
    K_x: NDArray[np.float64]
    K_theta: NDArray[np.float64]
    innovation: NDArray[np.float64]


@dataclass
class ObserverHistory:
    """Collected trajectory of observer outputs over a full simulation run.

    Each array's leading axis indexes discrete time step k.

    Attributes
    ----------
    x_hat : NDArray[np.float64]
        A-posteriori state estimates, shape ``(n_steps, n)``.
    theta_hat : NDArray[np.float64]
        A-posteriori parameter estimates, shape ``(n_steps, p)``.
    x_pred : NDArray[np.float64]
        One-step-ahead state predictions, shape ``(n_steps, n)``.
    theta_pred : NDArray[np.float64]
        One-step-ahead parameter predictions, shape ``(n_steps, p)``.
    K_x : NDArray[np.float64]
        State gains, shape ``(n_steps, n, n)``.
    K_theta : NDArray[np.float64]
        Parameter gains, shape ``(n_steps, p, n)``.
    innovations : NDArray[np.float64]
        Measurement residuals, shape ``(n_steps, n)``.
    """

    x_hat: NDArray[np.float64]
    theta_hat: NDArray[np.float64]
    x_pred: NDArray[np.float64]
    theta_pred: NDArray[np.float64]
    K_x: NDArray[np.float64]
    K_theta: NDArray[np.float64]
    innovations: NDArray[np.float64]


# ---------------------------------------------------------------------------
# WyNDA Observer
# ---------------------------------------------------------------------------


class WyNDAObserver:
    """Adaptive observer implementing the WyNDA framework recursion.

    This class encapsulates the full dual-gain update/prediction cycle for
    online nonlinear system identification from noisy measurements.  The
    implementation uses **only** matrix algebra (no optimisation, no
    regression library, no neural network framework).

    Parameters
    ----------
    n_states : int
        Dimension ``n`` of the state vector ``x``.
    n_params : int
        Dimension ``p`` of the parameter vector ``θ``.
    lambda_x : float
        State forgetting factor ``λ_x ∈ (0, 1]``.  Values close to 1 give
        long memory; values closer to 0 discount older data faster.
    lambda_theta : float
        Parameter forgetting factor ``λ_θ ∈ (0, 1]``.
    P_x0 : NDArray[np.float64]
        Initial state error covariance ``P_x(0|-1)``, shape ``(n, n)``.
        Typically a scaled identity: ``α · I`` with ``α ≫ 1``.
    P_theta0 : NDArray[np.float64]
        Initial parameter error covariance ``P_θ(0|-1)``, shape ``(p, p)``.
    R_x : NDArray[np.float64]
        State measurement noise covariance, shape ``(n, n)``.  Must be
        positive-definite.
    R_theta : NDArray[np.float64]
        Parameter pseudo-noise covariance, shape ``(n, n)``.  Added directly
        to ``Γ P_θ Γᵀ`` (which is also ``(n×n)``) to form ``Ω``; keeps ``Ω``
        positive-definite.  Must match the state dimension, not the parameter
        dimension.
    x0_hat : NDArray[np.float64]
        Initial state estimate ``x̄(0|-1)``, shape ``(n,)``.
    theta0_hat : NDArray[np.float64]
        Initial parameter estimate ``θ̄(0|-1)``, shape ``(p,)``.

    Raises
    ------
    ValueError
        If ``lambda_x`` or ``lambda_theta`` are outside ``(0, 1]``.
    ValueError
        If matrix dimension mismatches are detected during construction.

    Examples
    --------
    >>> import numpy as np
    >>> from pywynda.core import WyNDAObserver
    >>> n, p = 2, 3
    >>> obs = WyNDAObserver(
    ...     n_states=n, n_params=p,
    ...     lambda_x=0.98, lambda_theta=0.99,
    ...     P_x0=10.0 * np.eye(n), P_theta0=10.0 * np.eye(p),
    ...     R_x=0.01 * np.eye(n), R_theta=1e-4 * np.eye(p),
    ...     x0_hat=np.zeros(n), theta0_hat=np.zeros(p),
    ... )
    >>> Psi = np.zeros((n, p))   # regressor at step k=0
    >>> y = np.array([0.5, 0.0])
    >>> state = obs.step(y=y, Psi=Psi)
    """

    def __init__(
        self,
        n_states: int,
        n_params: int,
        lambda_x: float,
        lambda_theta: float,
        P_x0: NDArray[np.float64],
        P_theta0: NDArray[np.float64],
        R_x: NDArray[np.float64],
        R_theta: NDArray[np.float64],
        x0_hat: NDArray[np.float64],
        theta0_hat: NDArray[np.float64],
    ) -> None:
        # ---- validation ---------------------------------------------------
        if not (0.0 < lambda_x <= 1.0):
            raise ValueError(
                f"lambda_x must be in (0, 1], got {lambda_x}"
            )
        if not (0.0 < lambda_theta <= 1.0):
            raise ValueError(
                f"lambda_theta must be in (0, 1], got {lambda_theta}"
            )

        n, p = n_states, n_params

        for name, arr, expected in [
            ("P_x0", P_x0, (n, n)),
            ("P_theta0", P_theta0, (p, p)),
            ("R_x", R_x, (n, n)),
            ("R_theta", R_theta, (n, n)),   # Omega = Gamma P_theta Gamma^T + R_theta => (n,n)
            ("x0_hat", x0_hat, (n,)),
            ("theta0_hat", theta0_hat, (p,)),
        ]:
            arr = np.asarray(arr, dtype=np.float64)
            if arr.shape != expected:
                raise ValueError(
                    f"'{name}' must have shape {expected}, got {arr.shape}"
                )

        # ---- dimensions ---------------------------------------------------
        self.n: int = n
        self.p: int = p

        # ---- forgetting factors -------------------------------------------
        self.lambda_x: float = float(lambda_x)
        self.lambda_theta: float = float(lambda_theta)

        # ---- noise covariances (fixed per run) ----------------------------
        self.R_x: NDArray[np.float64] = np.asarray(R_x, dtype=np.float64)
        self.R_theta: NDArray[np.float64] = np.asarray(R_theta, dtype=np.float64)

        # ---- observer state (mutated in-place each step) ------------------
        # A-priori estimates (k|k-1) — these are "prior" at the start of each step
        self._x_prior: NDArray[np.float64] = np.asarray(x0_hat, dtype=np.float64).copy()
        self._theta_prior: NDArray[np.float64] = np.asarray(theta0_hat, dtype=np.float64).copy()
        self._P_x: NDArray[np.float64] = np.asarray(P_x0, dtype=np.float64).copy()
        self._P_theta: NDArray[np.float64] = np.asarray(P_theta0, dtype=np.float64).copy()

        # Γ(0|-1) = 0  (no prior regressor accumulation)
        self._Gamma: NDArray[np.float64] = np.zeros((n, p), dtype=np.float64)

        # Identity cached for efficiency
        self._I_n: NDArray[np.float64] = np.eye(n, dtype=np.float64)
        self._I_p: NDArray[np.float64] = np.eye(p, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def step(
        self,
        y: NDArray[np.float64],
        Psi: NDArray[np.float64],
    ) -> ObserverState:
        """Execute one full measurement-update + prediction cycle.

        This method implements Eqs. 9–19 of Hasan (2024) for a single
        discrete time step k.  Internal state is mutated so that the next
        call to ``step`` automatically begins from the correct prior.

        Parameters
        ----------
        y : NDArray[np.float64]
            Noisy measurement vector ``y(k) = x(k) + v(k)``, shape ``(n,)``.
        Psi : NDArray[np.float64]
            Regressor matrix ``Ψ(y(k), u(k))``, shape ``(n, p)``.

        Returns
        -------
        ObserverState
            Post-update and post-prediction observer quantities for step k.

        Notes
        -----
        All matrix solves use ``numpy.linalg.solve`` for numerical stability.
        No explicit matrix inversion (``.inv``) is called.
        """
        y = np.asarray(y, dtype=np.float64)
        Psi = np.asarray(Psi, dtype=np.float64)

        n, p = self.n, self.p
        I_n = self._I_n

        # Aliases for prior quantities (k|k-1)
        x_prior = self._x_prior       # x̄(k|k-1)
        theta_prior = self._theta_prior  # θ̄(k|k-1)
        P_x = self._P_x               # P_x(k|k-1)
        P_theta = self._P_theta        # P_θ(k|k-1)
        Gamma = self._Gamma            # Γ(k|k-1)

        # ==================================================================
        # MEASUREMENT UPDATE  (Eqs. 9–14)
        # ==================================================================

        # --- Eq. 9: State observer gain ------------------------------------
        # K_x = P_x · (P_x + R_x)⁻¹
        # Rewrite:  (P_x + R_x) · K_xᵀ = P_xᵀ  →  solve for K_xᵀ
        S_x = P_x + self.R_x                     # (n, n)  innovation covariance
        K_x: NDArray[np.float64] = np.linalg.solve(S_x.T, P_x.T).T  # (n, n)

        # --- Eq. 10: Parameter innovation covariance -----------------------
        # Ω = Γ · P_θ · Γᵀ + R_θ
        Omega: NDArray[np.float64] = Gamma @ P_theta @ Gamma.T + self.R_theta  # (n, n)

        # --- Eq. 11: Parameter observer gain --------------------------------
        # K_θ = P_θ · Γᵀ · Ω⁻¹
        # Rearrange:  Ω · K_θᵀ = (P_θ · Γᵀ)ᵀ = Γ · P_θ
        # Ω is (n,n), Γ·P_θ is (n,p)  ⟹  solve gives (n,p), K_θ = result.T → (p,n)
        K_theta: NDArray[np.float64] = np.linalg.solve(
            Omega, Gamma @ P_theta
        ).T  # (p, n)

        # --- Eq. 12: Intermediate (post-update) coupling matrix ------------
        # Γ(k|k) = (I − K_x) · Γ(k|k-1)
        I_minus_Kx = I_n - K_x                   # (n, n)
        Gamma_kk: NDArray[np.float64] = I_minus_Kx @ Gamma  # (n, p)

        # --- Innovation (measurement residual) ----------------------------
        innovation: NDArray[np.float64] = y - x_prior  # (n,)

        # --- Eq. 13: State estimate update ---------------------------------
        # x̄(k|k) = x̄(k|k-1) + [K_x + Γ(k|k)·K_θ] · (y − x̄(k|k-1))
        combined_gain = K_x + Gamma_kk @ K_theta   # (n, n)  +  (n,p)@(p,n)
        x_post: NDArray[np.float64] = x_prior + combined_gain @ innovation  # (n,)

        # --- Eq. 14: Parameter estimate update -----------------------------
        # θ̄(k|k) = θ̄(k|k-1) − K_θ · (y − x̄(k|k-1))
        theta_post: NDArray[np.float64] = theta_prior - K_theta @ innovation  # (p,)

        # ==================================================================
        # PREDICTION PHASE  (Eqs. 15–19)
        # ==================================================================

        # --- Eq. 15: One-step-ahead state prediction ----------------------
        # x̄(k+1|k) = x̄(k|k) + Ψ · θ̄(k|k)
        x_pred: NDArray[np.float64] = x_post + Psi @ theta_post  # (n,)

        # --- Eq. 16: Parameter prediction (persistence) -------------------
        # θ̄(k+1|k) = θ̄(k|k)
        theta_pred: NDArray[np.float64] = theta_post.copy()

        # --- Eq. 17: State covariance prediction --------------------------
        # P_x(k+1|k) = λ_x⁻¹ · (I − K_x) · P_x(k|k-1)
        P_x_pred: NDArray[np.float64] = (1.0 / self.lambda_x) * (I_minus_Kx @ P_x)

        # --- Eq. 18: Parameter covariance prediction ----------------------
        # P_θ(k+1|k) = λ_θ⁻¹ · (I − K_θ·Γ(k|k-1)) · P_θ(k|k-1)
        I_minus_KthGamma = self._I_p - K_theta @ Gamma  # (p, p)
        P_theta_pred: NDArray[np.float64] = (
            (1.0 / self.lambda_theta) * (I_minus_KthGamma @ P_theta)
        )

        # --- Eq. 19: Coupling matrix prediction ---------------------------
        # Γ(k+1|k) = Γ(k|k) − Ψ
        Gamma_pred: NDArray[np.float64] = Gamma_kk - Psi  # (n, p)

        # ==================================================================
        # COMMIT: advance internal state to (k+1|k) priors
        # ==================================================================
        self._x_prior = x_pred
        self._theta_prior = theta_pred
        self._P_x = P_x_pred
        self._P_theta = P_theta_pred
        self._Gamma = Gamma_pred

        return ObserverState(
            x_hat=x_post,
            theta_hat=theta_post,
            x_pred=x_pred,
            theta_pred=theta_pred,
            P_x=P_x_pred,
            P_theta=P_theta_pred,
            Gamma=Gamma_pred,
            K_x=K_x,
            K_theta=K_theta,
            innovation=innovation,
        )

    def inject_feedforward(self, delta_x: "NDArray[np.float64]") -> None:
        """Add a known dynamics correction to the one-step-ahead state prior.

        Use this method **immediately after** :meth:`step` to inject any
        analytically-known (non-parametric) contribution to the next predicted
        state that is **not** captured by the regressor library ``Ψ·θ``.  A
        typical use case is a Maglev or robotics system where gravity, kinematic
        coupling (``x̄₁ += dt·x₂``), or other known physics must be applied as
        a feed-forward term without polluting the parametric subspace.

        The correction is additive:

        .. code-block:: text

            x̄(k+1|k)  ←  x̄(k+1|k)  +  delta_x

        Parameters
        ----------
        delta_x : NDArray[np.float64]
            Correction vector to add to the internal one-step-ahead state prior,
            shape ``(n,)``.  Each element corresponds to the known increment for
            the respective state component over one time step.

        Notes
        -----
        This method modifies ``self._x_prior`` in-place.  It does **not** affect
        the parameter estimate ``theta_hat``, the covariance matrices, or the
        coupling matrix ``Gamma``.  It is safe to call once per time step.

        Example
        -------
        >>> # Maglev: x1 += dt*v,  x2 += dt*g  (gravity + kinematic coupling)
        >>> obs.inject_feedforward(np.array([DT * y[1], DT * G, 0.0]))
        """
        delta_x = np.asarray(delta_x, dtype=np.float64)
        if delta_x.shape != (self.n,):
            raise ValueError(
                f"inject_feedforward: delta_x must have shape ({self.n},), "
                f"got {delta_x.shape}"
            )
        self._x_prior = self._x_prior + delta_x


    def run(
        self,
        Y: NDArray[np.float64],
        Psi_seq: NDArray[np.float64],
    ) -> ObserverHistory:
        """Run the observer over a complete measurement sequence.

        Calls :meth:`step` iteratively from k=0 to k=N-1 and stacks all
        outputs into a single :class:`ObserverHistory`.

        Parameters
        ----------
        Y : NDArray[np.float64]
            Noisy measurement sequence, shape ``(n_steps, n)``.
        Psi_seq : NDArray[np.float64]
            Regressor sequence, shape ``(n_steps, n, p)``.

        Returns
        -------
        ObserverHistory
            Stacked observer outputs for all time steps.

        Raises
        ------
        ValueError
            If ``Y`` and ``Psi_seq`` have different leading dimensions.
        """
        Y = np.asarray(Y, dtype=np.float64)
        Psi_seq = np.asarray(Psi_seq, dtype=np.float64)

        n_steps = Y.shape[0]
        if Psi_seq.shape[0] != n_steps:
            raise ValueError(
                f"Y has {n_steps} steps but Psi_seq has {Psi_seq.shape[0]}."
            )

        # Pre-allocate output arrays
        x_hat_all = np.empty((n_steps, self.n), dtype=np.float64)
        theta_hat_all = np.empty((n_steps, self.p), dtype=np.float64)
        x_pred_all = np.empty((n_steps, self.n), dtype=np.float64)
        theta_pred_all = np.empty((n_steps, self.p), dtype=np.float64)
        K_x_all = np.empty((n_steps, self.n, self.n), dtype=np.float64)
        K_theta_all = np.empty((n_steps, self.p, self.n), dtype=np.float64)
        innovations_all = np.empty((n_steps, self.n), dtype=np.float64)

        for k in range(n_steps):
            state = self.step(y=Y[k], Psi=Psi_seq[k])
            x_hat_all[k] = state.x_hat
            theta_hat_all[k] = state.theta_hat
            x_pred_all[k] = state.x_pred
            theta_pred_all[k] = state.theta_pred
            K_x_all[k] = state.K_x
            K_theta_all[k] = state.K_theta
            innovations_all[k] = state.innovation

        return ObserverHistory(
            x_hat=x_hat_all,
            theta_hat=theta_hat_all,
            x_pred=x_pred_all,
            theta_pred=theta_pred_all,
            K_x=K_x_all,
            K_theta=K_theta_all,
            innovations=innovations_all,
        )
