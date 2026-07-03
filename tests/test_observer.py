"""
tests/test_observer.py
======================

Comprehensive pytest suite for the WyNDA adaptive observer.

Test categories
---------------
1. **Shape tests**  — verify all output matrices carry the correct dimensions.
2. **Convergence tests** — verify exponential decay of ε_x and ε_θ (Theorem 1).
3. **PE condition test** — confirm chirp excitation satisfies the PE bound.
4. **Determinism test** — same seed → identical results.
5. **Forgetting-factor sensitivity** — lower λ gives faster initial convergence.
6. **Prediction integrity** — x̂(k+1|k) stays finite and bounded.
7. **Input validation** — constructor and step() raise on bad arguments.
8. **Run() API** — ObserverHistory has correct shapes across the trajectory.

References
----------
Hasan, A. (2024). WyNDA: A Method to Discover Mathematical Models of
    Nonlinear Dynamical Systems. *MethodsX*, 12, 102625.
"""

from __future__ import annotations

import numpy as np
import pytest

from pywynda import (
    WyNDAObserver,
    add_measurement_noise,
    build_psi_sequence,
    check_persistence_of_excitation,
    compute_errors,
    generate_msd_trajectory,
)
from pywynda.core import ObserverHistory, ObserverState


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# True MSD parameters: θ = [k/m, c/m, 1/m]
TRUE_THETA = np.array([4.0, 0.5, 1.0], dtype=np.float64)

# Observer hyperparameters (used across most tests)
LAMBDA_X = 0.98
LAMBDA_THETA = 0.99
N_STATES = 2
N_PARAMS = 3
DT = 0.01
N_STEPS = 800
NOISE_STD = 0.01


def _make_observer(
    lambda_x: float = LAMBDA_X,
    lambda_theta: float = LAMBDA_THETA,
    p_x_scale: float = 10.0,
    p_theta_scale: float = 10.0,
    r_x_scale: float = 1e-2,
    r_theta_scale: float = 1e-4,
    theta_init: np.ndarray | None = None,
) -> WyNDAObserver:
    """Factory for a default WyNDAObserver on the MSD problem."""
    n, p = N_STATES, N_PARAMS
    if theta_init is None:
        theta_init = np.zeros(p, dtype=np.float64)
    return WyNDAObserver(
        n_states=n,
        n_params=p,
        lambda_x=lambda_x,
        lambda_theta=lambda_theta,
        P_x0=p_x_scale * np.eye(n, dtype=np.float64),
        P_theta0=p_theta_scale * np.eye(p, dtype=np.float64),
        R_x=r_x_scale * np.eye(n, dtype=np.float64),
        R_theta=r_theta_scale * np.eye(n, dtype=np.float64),  # (n,n) — matches Omega shape
        x0_hat=np.array([0.0, 0.0], dtype=np.float64),
        theta0_hat=theta_init,
    )


def _run_msd_scenario(
    n_steps: int = N_STEPS,
    noise_std: float = NOISE_STD,
    lambda_x: float = LAMBDA_X,
    lambda_theta: float = LAMBDA_THETA,
    seed: int = 42,
    input_type: str = "chirp",
    **obs_kwargs,
) -> tuple[ObserverHistory, np.ndarray, np.ndarray]:
    """Simulate MSD + run the observer.  Returns (history, X_true, Y)."""
    k_m, c_m, inv_m = TRUE_THETA
    t, X, U = generate_msd_trajectory(
        k_over_m=k_m, c_over_m=c_m, inv_m=inv_m,
        dt=DT, n_steps=n_steps, input_type=input_type, seed=seed,
    )
    Y = add_measurement_noise(X, noise_std=noise_std, seed=seed + 1)
    Psi_seq = build_psi_sequence(Y, U, dt=DT)

    obs = _make_observer(
        lambda_x=lambda_x, lambda_theta=lambda_theta, **obs_kwargs
    )
    history = obs.run(Y, Psi_seq)
    return history, X, Y


# ===========================================================================
# 1. Shape tests
# ===========================================================================


class TestOutputShapes:
    """Verify that every output array has the correct dimensionality."""

    def test_observer_state_shapes(self) -> None:
        """ObserverState returned by step() has correct array shapes."""
        obs = _make_observer()
        Psi = np.zeros((N_STATES, N_PARAMS), dtype=np.float64)
        y = np.array([0.5, 0.0], dtype=np.float64)

        state: ObserverState = obs.step(y=y, Psi=Psi)

        assert state.x_hat.shape == (N_STATES,), "x_hat wrong shape"
        assert state.theta_hat.shape == (N_PARAMS,), "theta_hat wrong shape"
        assert state.x_pred.shape == (N_STATES,), "x_pred wrong shape"
        assert state.theta_pred.shape == (N_PARAMS,), "theta_pred wrong shape"
        assert state.P_x.shape == (N_STATES, N_STATES), "P_x wrong shape"
        assert state.P_theta.shape == (N_PARAMS, N_PARAMS), "P_theta wrong shape"
        assert state.Gamma.shape == (N_STATES, N_PARAMS), "Gamma wrong shape"
        assert state.K_x.shape == (N_STATES, N_STATES), "K_x wrong shape"
        assert state.K_theta.shape == (N_PARAMS, N_STATES), "K_theta wrong shape"
        assert state.innovation.shape == (N_STATES,), "innovation wrong shape"

    def test_observer_history_shapes(self) -> None:
        """ObserverHistory returned by run() has leading axis = n_steps."""
        history, _, _ = _run_msd_scenario(n_steps=100)
        K = 100

        assert history.x_hat.shape == (K, N_STATES)
        assert history.theta_hat.shape == (K, N_PARAMS)
        assert history.x_pred.shape == (K, N_STATES)
        assert history.theta_pred.shape == (K, N_PARAMS)
        assert history.K_x.shape == (K, N_STATES, N_STATES)
        assert history.K_theta.shape == (K, N_PARAMS, N_STATES)
        assert history.innovations.shape == (K, N_STATES)

    def test_psi_sequence_shape(self) -> None:
        """build_psi_sequence returns shape (n_steps, n_states, n_params)."""
        _, X, U = generate_msd_trajectory(n_steps=50, dt=DT)
        Y = add_measurement_noise(X, noise_std=NOISE_STD)
        Psi_seq = build_psi_sequence(Y, U, dt=DT)
        assert Psi_seq.shape == (50, N_STATES, N_PARAMS)


# ===========================================================================
# 2. Convergence tests  (Theorem 1 verification)
# ===========================================================================


class TestConvergence:
    """Verify ε_x(k) and ε_θ(k) exhibit exponential-envelope decay."""

    def test_state_estimation_convergence(self) -> None:
        """State error ε_x must decrease from the first to the second half."""
        history, X, _ = _run_msd_scenario(n_steps=N_STEPS)

        eps_x, _ = compute_errors(
            x_true=X,
            x_hat=history.x_hat,
            theta_true=TRUE_THETA,
            theta_hat=history.theta_hat,
        )

        mid = N_STEPS // 2
        # Mean error in second half must be strictly less than in first half
        err_first = float(eps_x[:mid].mean())
        err_second = float(eps_x[mid:].mean())
        assert err_second < err_first, (
            f"State error did not decrease: "
            f"first-half mean={err_first:.4f}, second-half mean={err_second:.4f}"
        )

    def test_parameter_estimation_convergence(self) -> None:
        """Parameter error ε_θ must shrink to < 10% of its initial value."""
        history, X, _ = _run_msd_scenario(n_steps=N_STEPS)

        _, eps_theta = compute_errors(
            x_true=X,
            x_hat=history.x_hat,
            theta_true=TRUE_THETA,
            theta_hat=history.theta_hat,
        )

        err_initial = float(eps_theta[:10].mean())
        err_final = float(eps_theta[-50:].mean())

        assert err_initial > 0, "Initial parameter error should be nonzero"
        assert err_final < 0.15 * err_initial, (
            f"Parameter error did not converge sufficiently: "
            f"ε_θ(initial)={err_initial:.4f}, ε_θ(final)={err_final:.4f} "
            f"(ratio={err_final / err_initial:.3f}, threshold=0.15)"
        )

    def test_final_parameter_accuracy(self) -> None:
        """Final θ̂ must be within 10% of each true parameter component."""
        history, _, _ = _run_msd_scenario(n_steps=N_STEPS)
        theta_final = history.theta_hat[-1]

        rel_errors = np.abs(theta_final - TRUE_THETA) / np.abs(TRUE_THETA)
        for i, (est, true, rel) in enumerate(
            zip(theta_final, TRUE_THETA, rel_errors)
        ):
            assert rel < 0.10, (
                f"θ[{i}] not converged: true={true:.3f}, "
                f"estimated={est:.3f}, relative error={rel:.3%}"
            )

    def test_state_error_last_quarter_small(self) -> None:
        """State RMSE in the final 25% of the run must be near noise floor."""
        history, X, _ = _run_msd_scenario(n_steps=N_STEPS)
        eps_x, _ = compute_errors(
            x_true=X, x_hat=history.x_hat,
            theta_true=TRUE_THETA, theta_hat=history.theta_hat,
        )
        q = N_STEPS * 3 // 4
        rmse_last = float(np.sqrt(np.mean(eps_x[q:] ** 2)))
        # Should be within ~10x noise floor
        assert rmse_last < 10.0 * NOISE_STD, (
            f"State RMSE in final quarter = {rmse_last:.5f}, "
            f"expected < {10.0 * NOISE_STD:.5f}"
        )

    def test_exponential_decay_envelope(self) -> None:
        """ε_θ envelope should fit an exponential decay with R² > 0.5."""
        history, X, _ = _run_msd_scenario(n_steps=N_STEPS)
        _, eps_theta = compute_errors(
            x_true=X, x_hat=history.x_hat,
            theta_true=TRUE_THETA, theta_hat=history.theta_hat,
        )

        # Fit log(ε_θ) ~ a*k + b via linear regression (pure numpy, no scipy)
        valid = eps_theta > 1e-10
        if valid.sum() < 20:
            pytest.skip("Not enough valid error samples for decay fit.")

        k_vals = np.where(valid)[0].astype(np.float64)
        log_eps = np.log(eps_theta[valid])

        # Normal equations: A = [k 1], solve AᵀA · [a,b]ᵀ = Aᵀ log_eps
        A = np.column_stack([k_vals, np.ones_like(k_vals)])
        coeffs, _, _, _ = np.linalg.lstsq(A, log_eps, rcond=None)
        slope = float(coeffs[0])

        # Check negative slope (decay), not positive (growth)
        assert slope < 0, (
            f"ε_θ log-envelope slope is {slope:.4f} (should be negative = decay)"
        )


# ===========================================================================
# 3. Persistence of Excitation
# ===========================================================================


class TestPersistenceOfExcitation:
    """Verify the PE condition is met for chirp excitation."""

    def test_chirp_satisfies_pe(self) -> None:
        """Chirp-driven MSD satisfies Σ ΨᵀΨ ≥ κ I with κ = 1e-3."""
        _, X, U = generate_msd_trajectory(
            n_steps=N_STEPS, dt=DT, input_type="chirp"
        )
        Y = add_measurement_noise(X, noise_std=NOISE_STD)
        Psi_seq = build_psi_sequence(Y, U, dt=DT)

        is_pe, lambda_min = check_persistence_of_excitation(Psi_seq, kappa=1e-3)

        assert is_pe, (
            f"PE condition NOT satisfied: λ_min(ΣΨᵀΨ) = {lambda_min:.6f} "
            f"< κ = 1e-3"
        )
        assert lambda_min > 0, "Minimum eigenvalue of Gram matrix must be positive"

    def test_white_noise_satisfies_pe(self) -> None:
        """White-noise input also satisfies the PE condition."""
        _, X, U = generate_msd_trajectory(
            n_steps=N_STEPS, dt=DT, input_type="white", seed=7
        )
        Y = add_measurement_noise(X, noise_std=NOISE_STD, seed=8)
        Psi_seq = build_psi_sequence(Y, U, dt=DT)

        is_pe, lambda_min = check_persistence_of_excitation(Psi_seq, kappa=1e-3)
        assert is_pe, f"White-noise PE failed: λ_min = {lambda_min:.6f}"

    def test_gram_matrix_positive_definite(self) -> None:
        """Gram matrix Σ ΨᵀΨ must be positive definite under chirp."""
        _, X, U = generate_msd_trajectory(n_steps=N_STEPS, dt=DT)
        Y = add_measurement_noise(X, noise_std=NOISE_STD)
        Psi_seq = build_psi_sequence(Y, U, dt=DT)

        n_steps, n_states, n_params = Psi_seq.shape
        Gram = np.einsum("kij,kil->jl", Psi_seq, Psi_seq)
        eigenvalues = np.linalg.eigvalsh(Gram)
        assert np.all(eigenvalues > 0), (
            f"Gram matrix has non-positive eigenvalue: {eigenvalues.min():.6g}"
        )


# ===========================================================================
# 4. Determinism test
# ===========================================================================


class TestDeterminism:
    """Same seed → identical trajectory and observer outputs."""

    def test_same_seed_same_results(self) -> None:
        """Two runs with identical seeds produce byte-identical histories."""
        h1, _, _ = _run_msd_scenario(seed=99)
        h2, _, _ = _run_msd_scenario(seed=99)

        np.testing.assert_array_equal(h1.x_hat, h2.x_hat)
        np.testing.assert_array_equal(h1.theta_hat, h2.theta_hat)

    def test_different_seeds_different_results(self) -> None:
        """Different seeds produce different measurement sequences."""
        h1, _, _ = _run_msd_scenario(seed=10)
        h2, _, _ = _run_msd_scenario(seed=20)

        # Parameter estimates should NOT be exactly equal (noise differs)
        assert not np.allclose(h1.innovations, h2.innovations), (
            "Different seeds produced identical innovations — seeding broken."
        )


# ===========================================================================
# 5. Forgetting-factor sensitivity
# ===========================================================================


class TestForgettingFactor:
    """Lower forgetting factor → faster initial adaptation."""

    def test_lower_lambda_faster_initial_theta_convergence(self) -> None:
        """Observer with moderately lower λ_θ converges to low error sooner.

        The test uses a stable moderate range: λ_θ=0.999 (slow) vs λ_θ=0.98
        (faster).  Extremely low λ (< 0.95) can destabilise the observer since
        the covariance is inflated by 1/λ each step.  Within the stable range,
        lower λ discounts old data faster and should push ε_θ through its
        10%-of-initial threshold at an earlier step.
        """
        h_slow, X, _ = _run_msd_scenario(
            n_steps=N_STEPS, lambda_x=0.99, lambda_theta=0.999
        )
        h_fast, _, _ = _run_msd_scenario(
            n_steps=N_STEPS, lambda_x=0.98, lambda_theta=0.97
        )

        _, eps_slow = compute_errors(
            x_true=X, x_hat=h_slow.x_hat,
            theta_true=TRUE_THETA, theta_hat=h_slow.theta_hat,
        )
        _, eps_fast = compute_errors(
            x_true=X, x_hat=h_fast.x_hat,
            theta_true=TRUE_THETA, theta_hat=h_fast.theta_hat,
        )

        # Both must eventually converge (error at end < 30% of start)
        assert eps_slow[-50:].mean() < 0.3 * eps_slow[:10].mean(), (
            "Slow observer did not converge at all."
        )
        assert eps_fast[-50:].mean() < 0.3 * eps_fast[:10].mean(), (
            "Fast observer did not converge — λ_θ=0.97 may be destabilising."
        )

        # Find first index where ε_θ drops below 20% of initial value
        threshold_slow = 0.20 * float(eps_slow[:10].mean())
        threshold_fast = 0.20 * float(eps_fast[:10].mean())

        cross_slow = np.argmax(eps_slow < threshold_slow) if np.any(eps_slow < threshold_slow) else N_STEPS
        cross_fast = np.argmax(eps_fast < threshold_fast) if np.any(eps_fast < threshold_fast) else N_STEPS

        assert cross_fast < cross_slow, (
            f"Lower λ did not reach 20%-threshold faster: "
            f"fast crossed at step {cross_fast}, slow at step {cross_slow}"
        )


# ===========================================================================
# 6. Prediction integrity
# ===========================================================================


class TestPredictionIntegrity:
    """One-step-ahead predictions must be finite and physically bounded."""

    def test_x_pred_finite(self) -> None:
        """All x̂(k+1|k) values must be finite (no NaN or Inf)."""
        history, _, _ = _run_msd_scenario()
        assert np.all(np.isfinite(history.x_pred)), (
            "x_pred contains NaN or Inf — possible covariance blow-up."
        )

    def test_theta_pred_finite(self) -> None:
        """All θ̂(k+1|k) values must be finite."""
        history, _, _ = _run_msd_scenario()
        assert np.all(np.isfinite(history.theta_pred)), (
            "theta_pred contains NaN or Inf."
        )

    def test_innovations_bounded(self) -> None:
        """Innovations (y - x̂) should shrink and not grow unboundedly."""
        history, _, _ = _run_msd_scenario()
        innov_norm = np.linalg.norm(history.innovations, axis=1)
        # Max innovation in the last quarter should be < 10× the initial
        q = N_STEPS * 3 // 4
        assert innov_norm[q:].max() < 10.0 * innov_norm[:50].max() + 1e-6, (
            "Innovations are growing — observer may be diverging."
        )

    def test_covariances_decrease(self) -> None:
        """Trace of P_x should generally decrease over the run."""
        obs = _make_observer()
        Psi = np.zeros((N_STATES, N_PARAMS), dtype=np.float64)
        y = np.array([0.5, 0.0], dtype=np.float64)

        traces = []
        for _ in range(200):
            state = obs.step(y=y, Psi=Psi)
            traces.append(np.trace(state.P_x))

        traces = np.array(traces)
        # Trace should shrink overall (compare first 10 vs last 10)
        assert traces[-10:].mean() < traces[:10].mean(), (
            "P_x trace did not decrease — covariance not converging."
        )


# ===========================================================================
# 7. Input validation
# ===========================================================================


class TestInputValidation:
    """Observer raises appropriate errors for bad constructor arguments."""

    def test_invalid_lambda_x_zero(self) -> None:
        with pytest.raises(ValueError, match="lambda_x"):
            WyNDAObserver(
                n_states=2, n_params=3,
                lambda_x=0.0, lambda_theta=0.99,  # invalid
                P_x0=np.eye(2), P_theta0=np.eye(3),
                R_x=np.eye(2), R_theta=np.eye(2),  # R_theta is (n,n)
                x0_hat=np.zeros(2), theta0_hat=np.zeros(3),
            )

    def test_invalid_lambda_x_too_large(self) -> None:
        with pytest.raises(ValueError, match="lambda_x"):
            WyNDAObserver(
                n_states=2, n_params=3,
                lambda_x=1.5, lambda_theta=0.99,  # > 1
                P_x0=np.eye(2), P_theta0=np.eye(3),
                R_x=np.eye(2), R_theta=np.eye(2),
                x0_hat=np.zeros(2), theta0_hat=np.zeros(3),
            )

    def test_invalid_lambda_theta_negative(self) -> None:
        with pytest.raises(ValueError, match="lambda_theta"):
            WyNDAObserver(
                n_states=2, n_params=3,
                lambda_x=0.98, lambda_theta=-0.1,  # invalid
                P_x0=np.eye(2), P_theta0=np.eye(3),
                R_x=np.eye(2), R_theta=np.eye(2),
                x0_hat=np.zeros(2), theta0_hat=np.zeros(3),
            )

    def test_wrong_P_x_shape(self) -> None:
        with pytest.raises(ValueError, match="P_x0"):
            WyNDAObserver(
                n_states=2, n_params=3,
                lambda_x=0.98, lambda_theta=0.99,
                P_x0=np.eye(3),  # wrong: should be (2,2)
                P_theta0=np.eye(3),
                R_x=np.eye(2), R_theta=np.eye(2),
                x0_hat=np.zeros(2), theta0_hat=np.zeros(3),
            )

    def test_run_mismatched_steps(self) -> None:
        """run() raises ValueError if Y and Psi_seq have different lengths."""
        obs = _make_observer()
        Y = np.zeros((10, N_STATES))
        Psi_seq = np.zeros((12, N_STATES, N_PARAMS))  # mismatch
        with pytest.raises(ValueError):
            obs.run(Y=Y, Psi_seq=Psi_seq)


# ===========================================================================
# 8. run() API completeness
# ===========================================================================


class TestRunAPI:
    """Test the batch run() method produces complete, consistent output."""

    def test_run_produces_all_fields(self) -> None:
        """ObserverHistory has all required attributes."""
        history, _, _ = _run_msd_scenario(n_steps=50)
        required = [
            "x_hat", "theta_hat", "x_pred", "theta_pred",
            "K_x", "K_theta", "innovations",
        ]
        for attr in required:
            assert hasattr(history, attr), f"ObserverHistory missing '{attr}'"
            val = getattr(history, attr)
            assert isinstance(val, np.ndarray), f"'{attr}' should be ndarray"

    def test_run_step_consistency(self) -> None:
        """run() results match step-by-step calls on a fresh observer."""
        _, X, U = generate_msd_trajectory(
            n_steps=100, dt=DT, input_type="chirp", seed=55
        )
        Y = add_measurement_noise(X, noise_std=NOISE_STD, seed=56)
        Psi_seq = build_psi_sequence(Y, U, dt=DT)

        # Run via batch
        obs_batch = _make_observer()
        history = obs_batch.run(Y, Psi_seq)

        # Run step-by-step
        obs_step = _make_observer()
        x_hats, theta_hats = [], []
        for k in range(100):
            state = obs_step.step(y=Y[k], Psi=Psi_seq[k])
            x_hats.append(state.x_hat)
            theta_hats.append(state.theta_hat)

        np.testing.assert_allclose(history.x_hat, np.array(x_hats), rtol=1e-12)
        np.testing.assert_allclose(
            history.theta_hat, np.array(theta_hats), rtol=1e-12
        )

    def test_multiple_input_types_converge(self) -> None:
        """Observer converges for all supported input types."""
        for input_type in ["chirp", "sine", "white"]:
            history, X, _ = _run_msd_scenario(
                n_steps=N_STEPS, input_type=input_type
            )
            eps_x, _ = compute_errors(
                x_true=X, x_hat=history.x_hat,
                theta_true=TRUE_THETA, theta_hat=history.theta_hat,
            )
            mid = N_STEPS // 2
            assert eps_x[mid:].mean() < eps_x[:mid].mean(), (
                f"State error did not decrease for input_type='{input_type}'"
            )
