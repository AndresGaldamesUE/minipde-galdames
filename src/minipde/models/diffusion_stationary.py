"""Stationary 1D diffusion with Dirichlet and Robin boundary conditions."""

import numpy as np
from scipy.integrate import simpson


def assemble_diffusion_1d(x, conductivity, source, left, h_c, ambient):
    """Assemble A and b on a uniform grid using conservative fluxes."""

    # 1. Validate the mesh.
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite 1D grid with at least three nodes")

    steps = np.diff(x)
    dx = steps[0]

    if np.any(steps <= 0) or not np.allclose(steps, dx, rtol=1e-12, atol=0.0):
        raise ValueError("x must be strictly increasing and uniform")

    # 2. Evaluate and validate the physical parameters.
    k = np.asarray(conductivity(x), dtype=float)
    q = np.asarray(source(x), dtype=float)

    if k.shape != x.shape or q.shape != x.shape:
        raise ValueError("conductivity(x) and source(x) must match x")

    if not np.all(np.isfinite(k)) or np.any(k <= 0):
        raise ValueError("conductivity must be finite and positive")

    if not np.all(np.isfinite(q)):
        raise ValueError("source must be finite")

    if not np.all(np.isfinite([left, h_c, ambient])) or h_c < 0:
        raise ValueError("boundary data must be finite and h_c nonnegative")

    # 3. Initialize the matrix and source vector.
    n = x.size
    k_face = (k[:-1] + k[1:]) / 2.0

    A = np.zeros((n, n), dtype=float)
    b = q * dx**2

    # 4. Left boundary: Dirichlet.
    A[0, 0] = 1.0
    b[0] = left

    # 5. Interior nodes: conservative flux balance.
    for i in range(1, n - 1):
        A[i, i - 1] = -k_face[i - 1]
        A[i, i] = k_face[i - 1] + k_face[i]
        A[i, i + 1] = -k_face[i]

    # 6. Right boundary: Robin half-cell balance.
    A[-1, -2] = -k_face[-1]
    A[-1, -1] = k_face[-1] + h_c * dx
    b[-1] = h_c * dx * ambient + q[-1] * dx**2 / 2.0

    # 7. Return the assembled linear system.
    return A, b
def energy_balance(x, u, conductivity, source, h_c, ambient):
    """Evaluate independent physical and discrete energy conservation.

    Assumes a valid uniform grid and compatible temperature solution.
    All fluxes and integrated sources are per unit cross-sectional area.
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)

    dx = x[1] - x[0]
    k = np.asarray(conductivity(x), dtype=float)
    q = np.asarray(source(x), dtype=float)

    # 1. Independent reconstruction of left boundary flux.
    derivative_left = (
        4.0 * (u[1] - u[0]) - (u[2] - u[0])
    ) / (2.0 * dx)

    flux_left = -k[0] * derivative_left

    # 2. Right boundary flux from the Robin condition.
    flux_right = h_c * (u[-1] - ambient)

    # 3. Independent source integration using Simpson's rule.
    source_simpson = simpson(q, x=x)

    # 4. Source integration consistent with discrete assembly.
    source_trapezoidal = dx * (
        0.5 * q[0] + np.sum(q[1:-1]) + 0.5 * q[-1]
    )

    # 5. Recover conservative discrete left boundary flux.
    k_face_left = 0.5 * (k[0] + k[1])

    flux_first_face = (
        -k_face_left * (u[1] - u[0]) / dx
    )

    flux_left_discrete = (
        flux_first_face - 0.5 * q[0] * dx
    )

    # 6. Independent physical balance.
    balance = flux_right - flux_left - source_simpson

    # 7. Discrete conservation balance.
    balance_discrete = (
        flux_right - flux_left_discrete - source_trapezoidal
    )

    # 8. Relative physical balance defect.
    scale = max(
        abs(flux_left) + abs(source_simpson),
        abs(flux_right),
    )

    relative_balance = abs(balance) / scale if scale > 0 else 0.0

    return {
        "flux_left": flux_left,
        "flux_right": flux_right,
        "source_simpson": source_simpson,
        "source_trapezoidal": source_trapezoidal,
        "flux_left_discrete": flux_left_discrete,
        "balance": balance,
        "balance_discrete": balance_discrete,
        "relative_balance": relative_balance,
    }
