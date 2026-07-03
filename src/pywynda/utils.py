"""
pywynda.utils
=============

Utility functions for the WyNDA framework.

Responsibilities
----------------
* Discrete-time formatting helpers (Euler integration).
* Synthetic data generation for verification scenarios (mass-spring-damper).
* Ψ(y, u) regressor matrix construction.
* Persistence-of-excitation (PE) condition verification.
* Estimation-error computation.

Notes
-----
All functions are pure: they receive arrays and return new arrays.
No plotting, no file I/O, and no dependency on the observer core.

References
----------
Hasan, A. (2024). WyNDA: A Method to Discover Mathematical Models of
    Nonlinear Dynamical Systems. *MethodsX*, 12, 102625.
    https://doi.org/10.1016/j.mex.2024.102625
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Discrete-time integration helpers
# ---------------------------------------------------------------------------


def euler_discretize(
    f_continuous: NDArray[np.float64],
    x: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Advance a state vector by one forward-Euler step.

    Parameters
    ----------
    f_continuous:
        The evaluated continuous-time derivative ``ẋ = f(x, u)`` at the
        current state, shape ``(n,)``.
    x:
        Current state vector, shape ``(n,)``.
    dt:
        Sampling interval in seconds.

    Returns
    -------
    NDArray[np.float64]
        Next state ``x(k+1) = x(k) + dt * f(x(k), u(k))``, shape ``(n,)``.
    """
    return x + dt * f_continuous


# ---------------------------------------------------------------------------
# Mass-spring-damper (MSD) system
# ---------------------------------------------------------------------------


def msd_continuous_derivative(
    x: NDArray[np.float64],
    u: float,
    k_over_m: float,
    c_over_m: float,
    inv_m: float,
) -> NDArray[np.float64]:
    """Compute the continuous-time derivative of a mass-spring-damper system.

    The MSD equations of motion are::

        ẋ₁ =  x₂
        ẋ₂ = -(k/m)·x₁  -  (c/m)·x₂  +  (1/m)·u

    so the true parameter vector is ``θ = [k/m, c/m, 1/m]ᵀ``.

    Parameters
    ----------
    x:
        State vector ``[position, velocity]``, shape ``(2,)``.
    u:
        Scalar control input (force in Newtons).
    k_over_m:
        Spring constant divided by mass (rad²/s²).
    c_over_m:
        Damping coefficient divided by mass (1/s).
    inv_m:
        Inverse mass (1/kg).

    Returns
    -------
    NDArray[np.float64]
        Derivative ``ẋ``, shape ``(2,)``.
    """
    x1, x2 = x[0], x[1]
    dx1 = x2
    dx2 = -k_over_m * x1 - c_over_m * x2 + inv_m * u
    return np.array([dx1, dx2], dtype=np.float64)


def generate_msd_trajectory(
    k_over_m: float = 4.0,
    c_over_m: float = 0.5,
    inv_m: float = 1.0,
    x0: NDArray[np.float64] | None = None,
    dt: float = 0.01,
    n_steps: int = 1000,
    noise_std_x: float = 0.01,
    input_type: str = "chirp",
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Simulate a noisy mass-spring-damper (MSD) system trajectory.

    The MSD system is linear-in-parameters::

        x(k+1) = x(k) + Ψ(y(k), u(k)) · θ

    where ``θ = [k/m, c/m, 1/m]ᵀ`` are the true parameters.

    Parameters
    ----------
    k_over_m:
        True spring-over-mass ratio (default: 4.0 rad²/s²).
    c_over_m:
        True damping-over-mass ratio (default: 0.5 1/s).
    inv_m:
        True inverse mass (default: 1.0 1/kg).
    x0:
        Initial state ``[x₁(0), x₂(0)]``. Defaults to ``[0.5, 0.0]``.
    dt:
        Sampling interval (seconds). Default: 0.01.
    n_steps:
        Number of discrete time steps to simulate. Default: 1000.
    noise_std_x:
        Standard deviation of additive Gaussian measurement noise on each
        state component. Default: 0.01.
    input_type:
        Excitation signal shape. One of ``"chirp"``, ``"sine"``,
        ``"step"``, or ``"white"``. Default: ``"chirp"``.

        * ``"chirp"``  — linearly-swept frequency (best PE coverage).
        * ``"sine"``   — single-frequency sinusoid.
        * ``"step"``   — unit step.
        * ``"white"``  — band-limited white noise.
    seed:
        Random seed for reproducibility. Default: 42.

    Returns
    -------
    t : NDArray[np.float64]
        Time vector, shape ``(n_steps,)``.
    X : NDArray[np.float64]
        True (noise-free) state trajectory, shape ``(n_steps, 2)``.
    U : NDArray[np.float64]
        Input (force) vector, shape ``(n_steps,)``.

    Notes
    -----
    Measurement noise is applied **externally** after this function returns —
    callers add ``v(k) ~ N(0, noise_std_x² I)`` to ``X`` to obtain ``Y``.
    This keeps the true trajectory clean for error evaluation.
    """
    rng = np.random.default_rng(seed)

    if x0 is None:
        x0 = np.array([0.5, 0.0], dtype=np.float64)
    else:
        x0 = np.asarray(x0, dtype=np.float64)

    t = np.arange(n_steps, dtype=np.float64) * dt

    # Build excitation signal
    if input_type == "chirp":
        f0, f1 = 0.1, 5.0  # Hz sweep
        U = np.sin(2.0 * np.pi * (f0 + (f1 - f0) / (2.0 * t[-1]) * t) * t)
    elif input_type == "sine":
        U = np.sin(2.0 * np.pi * 1.0 * t)
    elif input_type == "step":
        U = np.ones(n_steps, dtype=np.float64)
    elif input_type == "white":
        U = rng.standard_normal(n_steps)
    else:
        raise ValueError(
            f"Unknown input_type '{input_type}'. "
            "Choose from 'chirp', 'sine', 'step', 'white'."
        )

    # Forward Euler integration of the true system
    X = np.empty((n_steps, 2), dtype=np.float64)
    x = x0.copy()
    for k in range(n_steps):
        X[k] = x
        f = msd_continuous_derivative(x, U[k], k_over_m, c_over_m, inv_m)
        x = euler_discretize(f, x, dt)

    return t, X, U


# ---------------------------------------------------------------------------
# Regressor matrix Ψ(y, u)
# ---------------------------------------------------------------------------


def build_psi_msd(
    y: NDArray[np.float64],
    u: float,
    dt: float = 0.01,
) -> NDArray[np.float64]:
    """Build the 2×3 regressor matrix Ψ(y, u) for the MSD system.

    For the discrete-time MSD model::

        x(k+1) = x(k) + Ψ(y(k), u(k)) · θ

    the regressor takes the form::

        Ψ = dt · [[ 0,    0,    0 ],
                  [-y₁,  -y₂,   u ]]

    This encodes the contribution of each parameter to each state component:

    * Column 0  →  ``k/m``  (spring term, acts on velocity equation)
    * Column 1  →  ``c/m``  (damping term, acts on velocity equation)
    * Column 2  →  ``1/m``  (input gain, acts on velocity equation)

    Parameters
    ----------
    y:
        Measured (noisy) state vector ``[y₁, y₂]`` at current step,
        shape ``(2,)``.
    u:
        Scalar control input at current step.
    dt:
        Sampling interval (seconds). Default: 0.01.

    Returns
    -------
    NDArray[np.float64]
        Regressor matrix Ψ, shape ``(2, 3)``.
    """
    y1, y2 = float(y[0]), float(y[1])
    Psi = dt * np.array(
        [[0.0, 0.0, 0.0],
         [-y1, -y2, u]],
        dtype=np.float64,
    )
    return Psi


def build_psi_sequence(
    Y: NDArray[np.float64],
    U: NDArray[np.float64],
    dt: float = 0.01,
) -> NDArray[np.float64]:
    """Build the full sequence of regressor matrices for a trajectory.

    Parameters
    ----------
    Y:
        Measured state trajectory, shape ``(n_steps, n_states)``.
    U:
        Input trajectory, shape ``(n_steps,)``.
    dt:
        Sampling interval. Default: 0.01.

    Returns
    -------
    NDArray[np.float64]
        Stacked regressor sequence, shape ``(n_steps, n_states, n_params)``.
        ``Psi_seq[k]`` is ``Ψ(y(k), u(k))``.
    """
    n_steps = Y.shape[0]
    n_states = Y.shape[1]
    # Determine n_params from a single call
    Psi_0 = build_psi_msd(Y[0], float(U[0]), dt=dt)
    n_params = Psi_0.shape[1]

    Psi_seq = np.empty((n_steps, n_states, n_params), dtype=np.float64)
    for k in range(n_steps):
        Psi_seq[k] = build_psi_msd(Y[k], float(U[k]), dt=dt)
    return Psi_seq


# ---------------------------------------------------------------------------
# Persistence of Excitation (PE) condition
# ---------------------------------------------------------------------------


def check_persistence_of_excitation(
    Psi_seq: NDArray[np.float64],
    kappa: float = 1e-4,
    window: int | None = None,
) -> tuple[bool, float]:
    """Verify the persistence-of-excitation (PE) condition.

    The PE condition requires that over a sliding window of length ``ξ̄``::

        Σ_{l=k-ξ̄}^{k} Ψ(l)ᵀ Ψ(l) ≥ κ I

    i.e., the smallest eigenvalue of the accumulated Gram matrix exceeds
    ``κ > 0``.

    Parameters
    ----------
    Psi_seq:
        Regressor sequence, shape ``(n_steps, n_states, n_params)``.
    kappa:
        Required lower bound on the minimum eigenvalue. Default: 1e-4.
    window:
        Window length ``ξ̄``. Defaults to the full sequence length.

    Returns
    -------
    is_pe : bool
        ``True`` if the PE condition is satisfied.
    lambda_min : float
        Minimum eigenvalue of the accumulated Gram matrix ``Σ ΨᵀΨ``.
    """
    n_steps, n_states, n_params = Psi_seq.shape
    win = window if window is not None else n_steps

    # Gram matrix sum over the window (last `win` steps)
    Psi_window = Psi_seq[-win:]  # shape (win, n_states, n_params)
    # Σ ΨᵀΨ  via batched einsum: (n_params, n_states) @ (n_states, n_params)
    Gram = np.einsum("kij,kil->jl", Psi_window, Psi_window)  # (p, p)

    lambda_min = float(np.linalg.eigvalsh(Gram).min())
    is_pe = lambda_min >= kappa
    return is_pe, lambda_min


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------


def compute_errors(
    x_true: NDArray[np.float64],
    x_hat: NDArray[np.float64],
    theta_true: NDArray[np.float64],
    theta_hat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute pointwise estimation errors over a trajectory.

    Parameters
    ----------
    x_true:
        True state trajectory, shape ``(n_steps, n_states)``.
    x_hat:
        Estimated state trajectory, shape ``(n_steps, n_states)``.
    theta_true:
        True parameter vector, shape ``(n_params,)``.
    theta_hat:
        Estimated parameter trajectory, shape ``(n_steps, n_params)``.

    Returns
    -------
    eps_x : NDArray[np.float64]
        State estimation error norms ``‖x(k) − x̂(k)‖₂``, shape ``(n_steps,)``.
    eps_theta : NDArray[np.float64]
        Parameter estimation error norms ``‖θ − θ̂(k)‖₂``, shape ``(n_steps,)``.
    """
    eps_x = np.linalg.norm(x_true - x_hat, axis=1)
    eps_theta = np.linalg.norm(theta_true[np.newaxis, :] - theta_hat, axis=1)
    return eps_x, eps_theta


def add_measurement_noise(
    X: NDArray[np.float64],
    noise_std: float = 0.01,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Corrupt a clean state trajectory with additive Gaussian noise.

    Parameters
    ----------
    X:
        Clean state trajectory, shape ``(n_steps, n_states)``.
    noise_std:
        Standard deviation of the Gaussian noise (same for all channels).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    NDArray[np.float64]
        Noisy measurement matrix ``Y = X + V``, shape ``(n_steps, n_states)``.
    """
    rng = np.random.default_rng(seed)
    V = rng.standard_normal(X.shape) * noise_std
    return X + V
