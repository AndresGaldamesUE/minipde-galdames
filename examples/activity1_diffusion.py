"""Activity 1: manufactured stationary diffusion problem."""

import numpy as np

from minipde import uniform_grid
from minipde.models.diffusion_stationary import assemble_diffusion_1d


def conductivity(x):
    return 10.0 + 10.0 * x


def source(x):
    return 100.0 + 600.0 * x + 900.0 * x**2


def exact_solution(x):
    return 350.0 - 10.0 * x - 10.0 * x**3


def main():
    # Physical parameters.
    length = 1.0
    left = 350.0
    h_c = 40.0
    ambient = 310.0

    # Generate a five-node mesh.
    x = uniform_grid(0.0, length, 5)

    # Assemble the numerical system.
    A, b = assemble_diffusion_1d(
        x, conductivity, source, left, h_c, ambient
    )

    # Solve using the NumPy reference solver.
    u = np.linalg.solve(A, b)

    # Compare against the manufactured solution.
    u_exact = exact_solution(x)
    error = u - u_exact

    print("Matrix A:")
    print(A)

    print("\nVector b:")
    print(b)

    print("\nPosition | Numerical | Exact | Error")
    for i in range(x.size):
        print(
            f"{x[i]:.2f} | {u[i]:.6f} | "
            f"{u_exact[i]:.6f} | {error[i]:.6f}"
        )

    print(f"\nMaximum absolute error: {np.max(np.abs(error)):.6f} K")


if __name__ == "__main__":
    main()
