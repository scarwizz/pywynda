"""
pywynda — Wide-Array of Nonlinear Dynamics Approximation
=========================================================

Public API surface for the pywynda package.

Typical usage::

    from pywynda import WyNDAObserver
    from pywynda import (
        generate_msd_trajectory,
        build_psi_msd,
        build_psi_sequence,
        add_measurement_noise,
        check_persistence_of_excitation,
        compute_errors,
    )

References
----------
Hasan, A. (2024). WyNDA: A Method to Discover Mathematical Models of
    Nonlinear Dynamical Systems. *MethodsX*, 12, 102625.
    https://doi.org/10.1016/j.mex.2024.102625
"""

from pywynda.core import ObserverHistory, ObserverState, WyNDAObserver
from pywynda.utils import (
    add_measurement_noise,
    build_psi_msd,
    build_psi_sequence,
    check_persistence_of_excitation,
    compute_errors,
    euler_discretize,
    generate_msd_trajectory,
)

__all__ = [
    # Core observer
    "WyNDAObserver",
    "ObserverState",
    "ObserverHistory",
    # Utilities
    "generate_msd_trajectory",
    "build_psi_msd",
    "build_psi_sequence",
    "add_measurement_noise",
    "check_persistence_of_excitation",
    "compute_errors",
    "euler_discretize",
]
