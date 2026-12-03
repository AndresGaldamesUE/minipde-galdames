"""Reproducible manufactured and physical studies for Activity 1."""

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

# Physical case: all temperatures in kelvin and fluxes per unit area.
PHYS_LENGTH = 0.2
PHYS_AREA = 1e-4
PHYS_LEFT = 313.15
PHYS_AMBIENT = 293.15
PHYS_H_C = 300.0
PHYS_Q = 100_000.0
CONFIGURATIONS = (
    ('A', 'Homogénea', 30.0, 30.0),
    ('B', 'Creciente', 20.0, 40.0),
    ('C', 'Decreciente', 40.0, 20.0),
)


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


def physical_source(x):
    return np.full_like(x, PHYS_Q, dtype=float)


def physical_integrals(x, k0, k1):
    """Analytical integrals of 1/k(x) and x/k(x)."""
    g = (k1 - k0) / PHYS_LENGTH
    if g == 0.0:
        return x / k0, x**2 / (2.0 * k0)
    i0 = np.log1p(g * x / k0) / g
    i1 = x / g - k0 * i0 / g
    return i0, i1


def physical_exact(x, k0, k1):
    """Independent continuous solution and signed left flux."""
    i0_l, i1_l = physical_integrals(PHYS_LENGTH, k0, k1)
    j0 = (
        PHYS_LEFT - PHYS_AMBIENT - PHYS_Q * i1_l
        - PHYS_Q * PHYS_LENGTH / PHYS_H_C
    ) / (i0_l + 1.0 / PHYS_H_C)
    i0, i1 = physical_integrals(x, k0, k1)
    return PHYS_LEFT - j0 * i0 - PHYS_Q * i1, j0


def physical_conductivity(x, k0, k1):
    return k0 + (k1 - k0) * x / PHYS_LENGTH


def run_physical_study():
    """Repeat verification on four meshes for each material profile."""
    rows = []
    profiles = []
    for case, label, k0, k1 in CONFIGURATIONS:
        def k(x, k0=k0, k1=k1):
            return physical_conductivity(x, k0, k1)

        previous = None
        for n in MESHES:
            x = uniform_grid(0.0, PHYS_LENGTH, n)
            dx = x[1] - x[0]
            A, b = assemble_diffusion_1d(
                x, k, physical_source, PHYS_LEFT, PHYS_H_C, PHYS_AMBIENT
            )
            u_numpy, time_numpy = solve_and_time(A, b, 'dense_direct')
            u, time_thomas = solve_and_time(A, b, 'thomas')
            u_exact, j0 = physical_exact(x, k0, k1)
            error = u - u_exact
            abs_res, rel_res = residual_metrics(A, b, u)
            abs_res_numpy, rel_res_numpy = residual_metrics(A, b, u_numpy)
            balance = energy_balance(
                x, u, k, physical_source, PHYS_H_C, PHYS_AMBIENT
            )
            peak = int(np.argmax(u))
            x_peak_exact = float(np.clip(-j0 / PHYS_Q, 0.0, PHYS_LENGTH))
            t_peak_exact, _ = physical_exact(x_peak_exact, k0, k1)
            # Positive power means heat removed from the component.
            power_left = -balance['flux_left'] * PHYS_AREA
            power_right = balance['flux_right'] * PHYS_AREA
            power_generated = balance['source_simpson'] * PHYS_AREA
            row = {
                'case': case,
                'k_left_W_mK': k0,
                'k_right_W_mK': k1,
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
                'balance_over_generated_power': (
                    abs(balance['balance']) * PHYS_AREA / power_generated
                ),
                'peak_node_x_mm': x[peak] * 1000.0,
                'peak_node_temperature_C': u[peak] - 273.15,
                'peak_exact_x_mm': x_peak_exact * 1000.0,
                'peak_exact_temperature_C': t_peak_exact - 273.15,
                'right_temperature_C': u[-1] - 273.15,
                'right_exact_temperature_C': (
                    PHYS_AMBIENT + (j0 + PHYS_Q * PHYS_LENGTH) / PHYS_H_C
                    - 273.15
                ),
                'power_left_W': power_left,
                'power_right_W': power_right,
                'power_generated_W': power_generated,
                'power_left_exact_W': -j0 * PHYS_AREA,
                'power_right_exact_W': (j0 + PHYS_Q * PHYS_LENGTH) * PHYS_AREA,
            }
            if previous is not None:
                for error_key, order_key in (
                    ('error_inf_K', 'order_inf'),
                    ('error_l2_K_sqrt_m', 'order_l2'),
                ):
                    # The homogeneous quadratic solution is reproduced to
                    # roundoff; a convergence slope is not meaningful there.
                    if case != 'A':
                        row[order_key] = observed_order(
                            previous[error_key], row[error_key],
                            previous['dx_m'], dx,
                        )
            rows.append(row)
            previous = row
            if n == MESHES[-1]:
                profiles.append((case, label, k0, k1, x, u, row))
    return rows, profiles


def save_physical_figures(rows, profiles, folder):
    x_exact = np.linspace(0.0, PHYS_LENGTH, 501)
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    for case, label, k0, k1, x, u, _ in profiles:
        exact, _ = physical_exact(x_exact, k0, k1)
        line, = ax.plot(x_exact * 1000, exact - 273.15, label=f'{case}: {label} (exacta)')
        ax.plot(x[::8] * 1000, u[::8] - 273.15, 'o', fillstyle='none',
                markersize=3, color=line.get_color(), label=f'{case}: Thomas, N={x.size}')
    ax.set(xlabel='Posición x (mm)', ylabel='Temperatura (°C)')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(folder / 'physical_temperature.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    for case, label, k0, k1, x, u, _ in profiles:
        exact, _ = physical_exact(x, k0, k1)
        ax.plot(x * 1000, (u - exact) * 1000, label=f'{case}: {label}')
    ax.axhline(0, linewidth=0.8, linestyle=':')
    ax.set(xlabel='Posición x (mm)', ylabel='Error con signo (mK)')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(folder / 'physical_signed_error.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    for case in ('B', 'C'):
        selected = [row for row in rows if row['case'] == case]
        h = np.array([row['dx_m'] for row in selected])
        e = np.array([row['error_inf_K'] for row in selected])
        ax.loglog(h, e, 'o-', label=f'{case}: error máximo')
        if case == 'B':
            ax.loglog(h, 1.5 * e[0] * (h / h[0])**2, '--',
                      label=r'Referencia $O(h^2)$')
    ax.set(xlabel='Paso de malla h (m)', ylabel=r'Error $L_\infty$ (K)')
    ax.grid(which='both', alpha=0.25)
    ax.legend()
    fig.savefig(folder / 'physical_convergence.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout='constrained')
    cases = [p[0] for p in profiles]
    left = np.array([p[-1]['power_left_W'] for p in profiles])
    right = np.array([p[-1]['power_right_W'] for p in profiles])
    ax.bar(cases, left, label='Interfaz izquierda')
    ax.bar(cases, right, bottom=left, label='Interfaz derecha')
    ax.axhline(PHYS_Q * PHYS_LENGTH * PHYS_AREA, linestyle='--',
               linewidth=1, label='Potencia generada (2 W)')
    ax.set(xlabel='Configuración', ylabel='Potencia evacuada (W)')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.savefig(folder / 'physical_power.png', dpi=300)
    plt.close(fig)


def run_physical_outputs(reports, figures):
    rows, profiles = run_physical_study()
    save_csv(rows, reports / 'activity1_physical.csv')
    save_figures_rows = [p[-1] for p in profiles]
    save_csv(save_figures_rows, reports / 'activity1_physical_summary.csv')
    save_physical_figures(rows, profiles, figures)
    print('\nPhysical case (finest mesh):')
    print('Case N   Tmax(C)  x_peak(mm)  P_left(W)  P_right(W)  L_inf(K)')
    for row in save_figures_rows:
        print(
            f"{row['case']:4} {row['N']:3d}  {row['peak_node_temperature_C']:.5f}  "
            f"{row['peak_node_x_mm']:10.3f}  {row['power_left_W']:.6f}  "
            f"{row['power_right_W']:.6f}  {row['error_inf_K']:.3e}"
        )
    print('Physical results saved in reports/ and reports/figures/')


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
    run_physical_outputs(reports, figures)


if __name__ == '__main__':
    main()
