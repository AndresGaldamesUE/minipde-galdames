"""Tests for conservative stationary diffusion."""

import numpy as np
import pytest

from minipde import solve_linear_system, uniform_grid
from minipde.models.diffusion_stationary import (
    assemble_diffusion_1d,
    energy_balance,
)


def test_assembly():
    x = uniform_grid(0.0, 1.0, 3)
    A, b = assemble_diffusion_1d(
        x, lambda x: 2.0 + 2.0 * x, lambda x: np.full_like(x, 4.0),
        10.0, 3.0, 6.0,
    )
    expected_A = np.array([
        [1.0, 0.0, 0.0],
        [-2.5, 6.0, -3.5],
        [0.0, -3.5, 5.0],
    ])
    expected_b = np.array([10.0, 1.0, 9.5])
    np.testing.assert_allclose(A, expected_A, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b, expected_b, rtol=0, atol=1e-12)


def test_boundary_conditions():
    x = uniform_grid(0.0, 1.0, 5)
    A, b = assemble_diffusion_1d(
        x, lambda x: np.full_like(x, 2.0), lambda x: np.full_like(x, 4.0),
        10.0, 3.0, 6.0,
    )
    u = np.linalg.solve(A, b)
    assert u[0] == pytest.approx(10.0, abs=1e-12, rel=0)
    assert u[-1] == pytest.approx(8.0, abs=1e-12, rel=0)
    np.testing.assert_allclose(u, 10.0 - x - x**2, rtol=0, atol=1e-12)


def test_manufactured_convergence():
    errors = []
    for n in (21, 41, 81, 161):
        x = uniform_grid(0.0, 1.0, n)
        A, b = assemble_diffusion_1d(
            x, lambda x: 10.0 + 10.0 * x,
            lambda x: 100.0 + 600.0 * x + 900.0 * x**2,
            350.0, 40.0, 310.0,
        )
        u = np.linalg.solve(A, b)
        u_exact = 350.0 - 10.0 * x - 10.0 * x**3
        errors.append(np.max(np.abs(u - u_exact)))

    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all((orders > 1.9) & (orders < 2.1))
    assert errors[-1] < 3e-4


def test_invalid_grid():
    x = np.array([0.0, 0.3, 1.0])
    with pytest.raises(ValueError, match="uniform"):
        assemble_diffusion_1d(x, lambda x: 1 + x, lambda x: x, 10.0, 3.0, 6.0)


def test_invalid_conductivity():
    x = uniform_grid(0.0, 1.0, 3)
    with pytest.raises(ValueError, match="positive"):
        assemble_diffusion_1d(x, lambda x: -np.ones_like(x), lambda x: x, 10.0, 3.0, 6.0)


def test_invalid_convection():
    x = uniform_grid(0.0, 1.0, 3)
    with pytest.raises(ValueError, match="nonnegative"):
        assemble_diffusion_1d(x, lambda x: 1 + x, lambda x: x, 10.0, -3.0, 6.0)


def test_pure_conduction_nonunit_length():
    """A zero-source problem on a 2 m domain has a linear solution."""
    x = uniform_grid(0.0, 2.0, 9)
    A, b = assemble_diffusion_1d(
        x, lambda x: np.full_like(x, 2.0), np.zeros_like,
        10.0, 3.0, 6.0,
    )
    u = np.linalg.solve(A, b)
    np.testing.assert_allclose(u, 10.0 - 1.5 * x, rtol=0, atol=1e-10)


def test_adiabatic_boundary():
    """Zero convection means zero outward flux at the right boundary."""
    x = uniform_grid(0.0, 1.0, 9)
    A, b = assemble_diffusion_1d(
        x, lambda x: np.full_like(x, 2.0), lambda x: np.full_like(x, 4.0),
        10.0, 0.0, 6.0,
    )
    u = np.linalg.solve(A, b)
    np.testing.assert_allclose(u, 10.0 + 2.0 * x - x**2, rtol=0, atol=1e-10)


def test_temperature_reference_invariance():
    """Shifting both boundary temperatures shifts the entire solution equally."""
    x = uniform_grid(0.0, 1.0, 21)
    offset = 273.15

    def conductivity(x):
        return 10.0 + 10.0 * x

    def source(x):
        return 100.0 + 600.0 * x + 900.0 * x**2

    A_k, b_k = assemble_diffusion_1d(x, conductivity, source, 350.0, 40.0, 310.0)
    A_c, b_c = assemble_diffusion_1d(
        x, conductivity, source, 350.0 - offset, 40.0, 310.0 - offset,
    )
    u_k = np.linalg.solve(A_k, b_k)
    u_c = np.linalg.solve(A_c, b_c)

    np.testing.assert_allclose(u_k - u_c, offset, rtol=0, atol=1e-9)
def test_thomas_numpy_equivalence():
    """Both direct solvers must solve the same conservative system."""
    for n in (5, 21, 161):
        x = uniform_grid(0.0, 1.0, n)

        for h_c in (0.0, 40.0):
            A, b = assemble_diffusion_1d(
                x,
                lambda x: 10.0 + 10.0 * x,
                lambda x: 100.0 + 600.0 * x + 900.0 * x**2,
                350.0, h_c, 310.0,
            )

            u_numpy = np.linalg.solve(A, b)
            result = solve_linear_system(A, b, method="thomas")

            assert result.converged

            np.testing.assert_allclose(
                result.x, u_numpy, rtol=0, atol=1e-8
            )

            assert np.linalg.norm(
                b - A @ result.x
            ) / np.linalg.norm(b) < 1e-10

            assert np.linalg.norm(
                b - A @ u_numpy
            ) / np.linalg.norm(b) < 1e-10
def test_global_energy_balance():
    """Verify physical balance convergence and discrete conservation."""
    def conductivity(x):
        return 10.0 + 10.0 * x

    def source(x):
        return 100.0 + 600.0 * x + 900.0 * x**2

    defects = []

    for n in (21, 41, 81, 161):
        x = uniform_grid(0.0, 1.0, n)
        dx = x[1] - x[0]

        A, b = assemble_diffusion_1d(
            x, conductivity, source,
            350.0, 40.0, 310.0,
        )

        u = solve_linear_system(A, b, method="thomas").x

        result = energy_balance(
            x, u, conductivity, source, 40.0, 310.0
        )

        # Simpson must integrate our quadratic source exactly.
        assert result["source_simpson"] == pytest.approx(
            700.0, abs=1e-10, rel=0
        )

        # Verify the independently derived trapezoidal integral.
        expected_trapezoidal = 700.0 + 150.0 * dx**2

        assert result["source_trapezoidal"] == pytest.approx(
            expected_trapezoidal, abs=1e-10, rel=0
        )

        # Verify conservation of the discrete equations.
        assert abs(result["balance_discrete"]) < 1e-7

        defects.append(abs(result["balance"]))

    defects = np.asarray(defects)
    orders = np.log2(defects[:-1] / defects[1:])

    # Physical energy balance must converge at second order.
    assert np.all((orders > 1.9) & (orders < 2.1))

    # Independent physical accuracy on the finest mesh.
    assert defects[-1] < 0.02
    assert abs(result["flux_left"] - 100.0) < 0.02
    assert abs(result["flux_left_discrete"] - 100.0) < 0.02
    assert abs(result["flux_right"] - 800.0) < 0.02
def test_bidirectional_heat_evacuation():
    """Both end interfaces remove heat in the graded physical cases."""
    x = uniform_grid(0.0, 0.2, 161)
    dx = x[1] - x[0]

    def source(x):
        return np.full_like(x, 100_000.0)

    references = (
        (20.0, 40.0, -10525.015243096, 63.813960552),
        (40.0, 20.0, -12072.858394614, 60.391832077),
    )

    for k0, k1, j0, peak_c in references:
        def conductivity(x, k0=k0, k1=k1):
            return k0 + (k1 - k0) * x / 0.2

        A, b = assemble_diffusion_1d(
            x, conductivity, source, 313.15, 300.0, 293.15
        )

        u = solve_linear_system(A, b, method="thomas").x

        result = energy_balance(
            x, u, conductivity, source, 300.0, 293.15
        )

        assert result["flux_left"] < 0 < result["flux_right"]

        assert abs(result["flux_left"] - j0) < 1.0
        assert abs(result["flux_right"] - (j0 + 20_000.0)) < 1.0

        assert result["source_simpson"] == pytest.approx(
            20_000.0, abs=1e-8, rel=0
        )

        assert abs(result["balance_discrete"]) < 1e-6
        assert abs(result["balance"]) < 1.0

        assert abs(np.max(u) - 273.15 - peak_c) < 1e-3

        assert abs(x[np.argmax(u)] + j0 / 100_000.0) <= dx
