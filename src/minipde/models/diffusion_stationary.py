"""Stationary 1D diffusion with Dirichlet and Robin boundary conditions."""

import numpy as np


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
