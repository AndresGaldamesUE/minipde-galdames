"""Reproducible manufactured-solution study for Activity 1."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from minipde import solve_linear_system, uniform_grid
from minipde.models.diffusion_stationary import (
    assemble_diffusion_1d,
    energy_balance,
)

MESHES = (21, 41, 81, 161)
LENGTH = 1.0
LEFT = 350.0
H_C = 40.0
AMBIENT = 310.0
REPEATS = 7


def conductivity(x):
    return 10.0 + 10.0 * x


def source(x):
    return 100.0 + 600.0 * x + 900.0 * x**2


def exact_solution(x):
    return 350.0 - 10.0 * x - 10.0 * x**3


def residual_metrics(A, b, u):
    absolute = float(np.linalg.norm(b - A @ u))
    scale = float(np.linalg.norm(b))
    return absolute, absolute / scale if scale else float('nan')


def solve_and_time(A, b, method):
    """Median elapsed time reported by the MiniPDE solver interface."""
    # Warm up once, then repeat to reduce timing noise.
    solve_linear_system(A, b, method=method)
    times = []
    for _ in range(REPEATS):
        result = solve_linear_system(A, b, method=method)
        times.append(result.elapsed)
    if not result.converged or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Invalid solution from {method}")
    return result.x, float(np.median(times))


def observed_order(previous_error, error, previous_dx, dx):
    if previous_error <= 0 or error <= 0:
        return float('nan')
    return np.log(previous_error / error) / np.log(previous_dx / dx)


def run_study():
    rows = []
    profiles = []
    for n in MESHES:
        x = uniform_grid(0.0, LENGTH, n)
        dx = x[1] - x[0]
        A, b = assemble_diffusion_1d(x, conductivity, source, LEFT, H_C, AMBIENT)

        u_numpy, time_numpy = solve_and_time(A, b, 'dense_direct')
        u, time_thomas = solve_and_time(A, b, 'thomas')
        error = u - exact_solution(x)
        abs_res, rel_res = residual_metrics(A, b, u)
        abs_res_numpy, rel_res_numpy = residual_metrics(A, b, u_numpy)
        balance = energy_balance(x, u, conductivity, source, H_C, AMBIENT)

        row = {
            'N': n,
            'dx_m': dx,
            'error_inf_K': np.max(np.abs(error)),
            'error_l2_K_sqrt_m': np.sqrt(dx * np.sum(error**2)),
            'mean_error_K': np.mean(error),
            'std_error_K': np.std(error),
            'order_inf': float('nan'),
            'order_l2': float('nan'),
            'residual_abs_thomas': abs_res,
            'residual_rel_thomas': rel_res,
            'residual_abs_numpy': abs_res_numpy,
            'residual_rel_numpy': rel_res_numpy,
            'solver_difference_K': np.max(np.abs(u - u_numpy)),
            'time_numpy_s': time_numpy,
            'time_thomas_s': time_thomas,
            'flux_left_W_m2': balance['flux_left'],
            'flux_left_discrete_W_m2': balance['flux_left_discrete'],
            'flux_right_W_m2': balance['flux_right'],
            'source_simpson_W_m2': balance['source_simpson'],
            'source_trapezoidal_W_m2': balance['source_trapezoidal'],
            'balance_physical_W_m2': balance['balance'],
            'balance_discrete_W_m2': balance['balance_discrete'],
            'balance_relative': balance['relative_balance'],
        }
        if rows:
            previous = rows[-1]
            for error_key, order_key in (
                ('error_inf_K', 'order_inf'),
                ('error_l2_K_sqrt_m', 'order_l2'),
            ):
                row[order_key] = observed_order(
                    previous[error_key], row[error_key], previous['dx_m'], dx
                )
        rows.append(row)
        profiles.append((x, u, error))
    return rows, profiles


def save_csv(rows, path):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figures(rows, profiles, folder):
    """Save figures with labelled axes and units; no interactive steps."""
    x_exact = np.linspace(0.0, LENGTH, 501)
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    ax.plot(x_exact, exact_solution(x_exact), label='Solución exacta')
    x, u, _ = profiles[0]
    ax.plot(x, u, 'o', markersize=3, fillstyle='none', label=f'Thomas, N={x.size}')
    ax.set(xlabel='Posición x (m)', ylabel='Temperatura (K)')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(folder / 'mms_temperature.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    for x, _, error in profiles:
        ax.plot(x, error, label=f'N={x.size}')
    ax.axhline(0, linewidth=0.8, linestyle=':')
    ax.set(xlabel='Posición x (m)', ylabel='Error con signo (K)')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(folder / 'mms_signed_error.png', dpi=300)
    plt.close(fig)

    h = np.array([row['dx_m'] for row in rows])
    e_inf = np.array([row['error_inf_K'] for row in rows])
    e_l2 = np.array([row['error_l2_K_sqrt_m'] for row in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    ax.loglog(h, e_inf, 'o-', label=r'$L_\infty$ (K)')
    ax.loglog(h, e_l2, 's-', label=r'$L_{2,h}$ (K $\sqrt{\mathrm{m}}$)')
    ax.loglog(h, e_inf[0] * (h / h[0])**2, '--', label=r'Referencia $O(h^2)$')
    ax.set(xlabel='Paso de malla h (m)', ylabel='Magnitud de la norma de error')
    ax.grid(which='both', alpha=0.25)
    ax.legend()
    fig.savefig(folder / 'mms_convergence.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    defect = np.abs([row['balance_physical_W_m2'] for row in rows])
    ax.loglog(h, defect, 'o-', label='Defecto físico (Simpson)')
    ax.loglog(h, defect[0] * (h / h[0])**2, '--', label=r'Referencia $O(h^2)$')
    ax.set(xlabel='Paso de malla h (m)', ylabel='Defecto absoluto (W/m²)')
    ax.grid(which='both', alpha=0.25)
    ax.legend()
    fig.savefig(folder / 'mms_energy_balance.png', dpi=300)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / 'reports'
    figures = reports / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    rows, profiles = run_study()
    save_csv(rows, reports / 'activity1_convergence.csv')
    save_figures(rows, profiles, figures)

    print('N     dx         L_inf        L2           p_inf   p_L2    B_phys')
    for row in rows:
        print(
            f"{row['N']:3d}  {row['dx_m']:.6f}  "
            f"{row['error_inf_K']:.6e}  {row['error_l2_K_sqrt_m']:.6e}  "
            f"{row['order_inf']:.4f}  {row['order_l2']:.4f}  "
            f"{row['balance_physical_W_m2']:.6e}"
        )
    print('\nResults saved in reports/activity1_convergence.csv and reports/figures/')


if __name__ == '__main__':
    main()
