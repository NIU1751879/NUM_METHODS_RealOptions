import matplotlib.pyplot as plt
import numpy as np

from methods.euler import euler, euler_mejorado
from methods.rungekutta import runge_kutta_2, runge_kutta_4
from utils.errors import absolute_error

SIGMA = 0.2
R = 0.05
Q = 0.02


def f_black_scholes_system(S, U):
    V = U[0]
    W = U[1]

    if S == 0:
        dW_dS = 0.0
    else:
        dW_dS = (R * V - (R - Q) * S * W) / (0.5 * (SIGMA**2) * (S**2))

    return np.array([W, dW_dS])


def _calculate_m1():
    A = 0.5 * (SIGMA**2)
    B = (R - Q) - 0.5 * (SIGMA**2)
    C = -R
    discriminant = B**2 - 4 * A * C
    return (-B + np.sqrt(discriminant)) / (2 * A)


def calculate_exact_solution_bs(S, X):
    m1 = _calculate_m1()
    S_optimal = X * (m1 / (m1 - 1))
    C1 = (S_optimal - X) / (S_optimal**m1)

    S = np.asarray(S)
    result = C1 * S**m1
    return result if result.ndim > 0 else result.item()


def _calculate_constants(X):
    m1 = _calculate_m1()
    S_optimal = X * (m1 / (m1 - 1))
    C1 = (S_optimal - X) / (S_optimal**m1)
    return m1, S_optimal, C1


def print_general_table(x_vals, y_euler, y_heun, y_rk2, y_rk4):
    width = 21
    width_iter = 5

    print("\n" + "=" * 80)
    print("  VECTOR RESOLUTION: STEADY STATE OF BLACK-SCHOLES-MERTON")
    print("=" * 80)
    print(f"| {'n':^{width_iter}} | {'S (Price)':^10} | {'Euler (V)':^{width}} | {'Improved Euler (V)':^{width}} | {'RK2 (V)':^{width}} | {'RK4 (V)':^{width}} |")
    print("-" * (width_iter + 14 + 3 * width))

    for idx in range(len(x_vals)):
        v_eu = y_euler[idx][0]
        v_he = y_heun[idx][0]
        v_rk2 = y_rk2[idx][0]
        v_rk = y_rk4[idx][0]

        print(f"| {idx:^{width_iter}} | {x_vals[idx]:^10.2f} | {v_eu:^{width}.8f} | {v_he:^{width}.8f} | {v_rk2:^{width}.8f} | {v_rk:^{width}.8f} |")
    print("=" * 80)


def print_error_table(x_vals, y_euler, y_heun, y_rk2, y_rk4, X):
    width = 21
    width_iter = 5

    print("\n" + "=" * 80)
    print("  ABSOLUTE ERROR AS A FUNCTION OF ITERATION")
    print("=" * 80)
    print(f"| {'n':^{width_iter}} | {'S (Price)':^10} | {'Euler (V)':^{width}} | {'Improved Euler (V)':^{width}} | {'RK2 (V)':^{width}} | {'RK4 (V)':^{width}} |")
    print("-" * (width_iter + 8 + 5 * width))

    n = [10, 25, 50, 75, 100]
    for idx in n:
        v_exact = calculate_exact_solution_bs(x_vals[idx], X)
        v_eu = absolute_error(y_euler[idx][0], v_exact)
        v_he = absolute_error(y_heun[idx][0], v_exact)
        v_rk2 = absolute_error(y_rk2[idx][0], v_exact)
        v_rk = absolute_error(y_rk4[idx][0], v_exact)

        print(f"| {idx:^{width_iter}} | {x_vals[idx]:^10.2f} | {v_eu:^{width}.8f} | {v_he:^{width}.8f} | {v_rk2:^{width}.8f} | {v_rk:^{width}.8f} |")
    print("=" * 80)


def _find_numeric_optimum(x_vals, y_method, X):
    x_arr = np.array(x_vals)
    mask = x_arr > X
    if not np.any(mask):
        return 0
    indices = np.where(mask)[0]
    V_num = np.array([y_method[i][0] for i in indices])
    W_num = np.array([y_method[i][1] for i in indices])
    S_num = x_arr[indices]
    deviation = np.abs(V_num - (S_num - X)) + np.abs(W_num - 1.0)
    return indices[np.argmin(deviation)]


def plot_bs_results(x_vals, y_euler, y_heun, y_rk2, y_rk4, X):
    _, S_optimal, _ = _calculate_constants(X)
    x_arr = np.array(x_vals)

    v_vals_exact  = np.array([calculate_exact_solution_bs(S, X) for S in x_vals])
    v_vals_euler  = np.array([y[0] for y in y_euler])
    v_vals_heun   = np.array([y[0] for y in y_heun])
    v_vals_rk2    = np.array([y[0] for y in y_rk2])
    v_vals_rk4    = np.array([y[0] for y in y_rk4])
    v_npv         = np.maximum(x_arr - X, 0.0)

    v_max_plot = max(v_vals_exact.max(), v_vals_euler.max(),
                      v_vals_heun.max(), v_vals_rk2.max(), v_vals_rk4.max()) * 1.05

    methods = [
        (v_vals_euler, y_euler, 'Euler',                 'red',    '--'),
        (v_vals_heun,  y_heun,  'Improved Euler (Heun)',  'orange', '-.'),
        (v_vals_rk2,   y_rk2,   'RK2 (Midpoint)',         'blue',   ':' ),
        (v_vals_rk4,   y_rk4,   'RK4',                    'green',  '-' ),
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    # --- Background economic zones ---
    # Red zone: below the NPV (premature / imprudent exercise)
    ax.axhspan(0, float(v_npv[v_npv > 0].min()) if v_npv.max() > 0 else 1,
               color='red', alpha=0.0)                              # invisible anchor
    ax.fill_between(x_arr, 0, v_npv, color='red', alpha=0.08, zorder=1)
    ax.text(
        X * 0.55, v_max_plot * 0.06,
        "Premature / Imprudent Exercise Zone (Underestimation of the value of waiting)",
        ha='center', va='bottom', fontsize=7.5, color='#cc0000',
        fontstyle='italic', alpha=0.85, zorder=2,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#cc0000', alpha=0.4, linewidth=0.7)
    )

    # Blue zone: above S_optimal (late exercise / opportunity cost)
    ax.axvspan(S_optimal, x_arr[-1], color='steelblue', alpha=0.06, zorder=1)
    ax.text(
        S_optimal + (x_arr[-1] - S_optimal) * 0.45, v_max_plot * 0.88,
        "Delayed Exercise Zone (Analysis Paralysis / Opportunity Cost)",
        ha='center', va='top', fontsize=7.5, color='#003f7f',
        fontstyle='italic', alpha=0.85, zorder=2,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#003f7f', alpha=0.4, linewidth=0.7)
    )

    # --- "Premium wait zone" ---
    zone_mask = (x_arr >= X) & (x_arr <= S_optimal)
    ax.fill_between(x_arr, v_npv, v_vals_exact, where=zone_mask,
                     color='gold', alpha=0.25, zorder=2)
    x_text = X + (S_optimal - X) / 2
    y_text = (np.interp(x_text, x_arr, v_npv) + np.interp(x_text, x_arr, v_vals_exact)) / 2
    ax.text(x_text, y_text, "Premium Wait Zone: Option vs NPV", ha='center', va='center',
            fontsize=9, color='goldenrod', fontstyle='italic', fontweight='bold', zorder=7)

    # --- Main curves ---
    ax.plot(x_arr, v_vals_exact, label="Exact Solution (Analytical)",
            color='black', linewidth=3, zorder=5)
    ax.plot(x_arr, v_npv, label="NPV: max(S - X, 0)",
            color='gray', linestyle='--', linewidth=1.5)

    # --- Vertical lines ---
    ax.axvline(x=X, color='gray', linestyle='--', linewidth=1.2,
               label=f"S = X (Strike price = {X:.0f})", zorder=3)
    ax.axvline(x=S_optimal, color='purple', linestyle='--', linewidth=1.5,
               label=f"Analytical optimal S* = {S_optimal:.2f}", zorder=3)

    # --- Numerical methods with marker and their own S* label ---
    y_offsets = [0.04, -0.07, 0.04, -0.07]   # vertical alternation to avoid overlap
    for (v_vals, y_method, label, color, ls), off_y in zip(methods, y_offsets):
        idx_num = _find_numeric_optimum(x_vals, y_method, X)
        s_optimal_num = x_arr[idx_num]
        v_optimal_num = v_vals[idx_num]

        ax.plot(x_arr, v_vals, label=label, color=color, linestyle=ls, linewidth=1.5, zorder=4)
        ax.plot(s_optimal_num, v_optimal_num, 'o', color=color, markersize=7, zorder=6)
        ax.text(
            s_optimal_num + (x_arr[-1] - x_arr[0]) * 0.01,
            v_optimal_num + v_max_plot * off_y,
            f"S* {label.split()[0]} = {s_optimal_num:.1f}",
            fontsize=7.5, color=color, fontweight='bold', zorder=8,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=color, alpha=0.6, linewidth=0.6)
        )

    ax.set_xlim(x_arr[0], x_arr[-1])
    ax.set_ylim(0, v_max_plot)
    ax.set_title("Effectiveness of Numerical Methods for the Black-Scholes Equation (Perpetual Real Option)",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("Underlying Asset Price (S)", fontsize=10)
    ax.set_ylabel("Option Value (V)", fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig("project_outputs/methods_chart.png", dpi=300)
    plt.close()


def plot_absolute_error(x_vals, y_euler, y_heun, y_rk2, y_rk4, X):
    v_vals_exact = [calculate_exact_solution_bs(S, X) for S in x_vals]
    v_vals_euler = [y[0] for y in y_euler]
    v_vals_heun = [y[0] for y in y_heun]
    v_vals_rk2 = [y[0] for y in y_rk2]
    v_vals_rk4 = [y[0] for y in y_rk4]

    error_euler = [abs(a - b) for a, b in zip(v_vals_exact, v_vals_euler)]
    error_improved_euler = [abs(a - b) for a, b in zip(v_vals_exact, v_vals_heun)]
    error_rk2 = [abs(a - b) for a, b in zip(v_vals_exact, v_vals_rk2)]
    error_rk4 = [abs(a - b) for a, b in zip(v_vals_exact, v_vals_rk4)]

    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, error_euler, label='Euler', color='red', linestyle='--', linewidth=1.5)
    plt.plot(x_vals, error_improved_euler, label='Improved Euler (Heun)', color='orange', linestyle='-.', linewidth=1.5)
    plt.plot(x_vals, error_rk2, label='RK2 (Midpoint)', color='blue', linestyle=':', linewidth=1.5)
    plt.plot(x_vals, error_rk4, label='RK4', color='green', linestyle='-', linewidth=2)

    plt.title("Absolute Error for the Different Methods as a Function of Price (S)", fontsize=12, fontweight='bold')
    plt.xlabel("Underlying Asset Price (S)", fontsize=10)
    plt.ylabel("Absolute Error", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig("project_outputs/error_chart.png", dpi=300)
    plt.close()


def plot_optimal_point_error(x_vals, y_euler, y_heun, y_rk2, y_rk4, X):
    _, S_optimal, _ = _calculate_constants(X)
    x_arr = np.array(x_vals)

    methods = [
        (y_euler, 'Euler',                'red'   ),
        (y_heun,  'Improved Euler (Heun)', 'orange'),
        (y_rk2,   'RK2 (Midpoint)',        'blue'  ),
        (y_rk4,   'RK4',                   'green' ),
    ]

    names  = [m[1] for m in methods]
    colors = [m[2] for m in methods]
    S_nums = [x_arr[_find_numeric_optimum(x_vals, m[0], X)] for m in methods]
    errors = [abs(S_optimal - s) for s in S_nums]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(names, errors, color=colors, width=0.5, edgecolor='white', linewidth=0.8, zorder=3)

    for bar, err, s_num in zip(bars, errors, S_nums):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(errors) * 0.02,
            f"Error: {err:.2f}\nS* = {s_num:.2f}",
            ha='center', va='bottom', fontsize=9, fontweight='bold',
            color='#333333'
        )

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1.2,
               label="Error = 0 (Exact analytical solution)", zorder=4)

    ax.set_title("Absolute Error in Locating the Optimal Exercise Point (S*)",
                  fontsize=12, fontweight='bold')
    ax.set_xlabel("Numerical Method", fontsize=10)
    ax.set_ylabel("Absolute Error in Price S*", fontsize=10)
    ax.set_ylim(0, max(errors) * 1.35)
    ax.grid(True, axis='y', linestyle=':', alpha=0.6, zorder=0)
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    plt.savefig("project_outputs/optimal_error_chart.png", dpi=300)
    plt.close()


def run_bs_verification():
    print("--- Effectiveness Check: Perpetual Real Call Option ---")

    X = 150.0
    S0 = 10.0
    Sf = 1000.0
    n = 100

    m1, S_optimal, C1 = _calculate_constants(X)
    V0 = C1 * (S0**m1)
    dVdS0 = m1 * C1 * (S0**(m1 - 1))
    U0 = [V0, dVdS0]

    print(f"  m1 = {m1:.6f} | Optimal S* = {S_optimal:.4f} | C1 = {C1:.6e}")
    print(f"  V0 = {V0:.8f} | dV/dS|_S0 = {dVdS0:.8f}")

    x_val, y_eu = euler(f_black_scholes_system, S0, U0, Sf, n)
    _, y_he = euler_mejorado(f_black_scholes_system, S0, U0, Sf, n)
    _, y_rk2 = runge_kutta_2(f_black_scholes_system, S0, U0, Sf, n)
    _, y_rk = runge_kutta_4(f_black_scholes_system, S0, U0, Sf, n)

    print_error_table(x_val, y_eu, y_he, y_rk2, y_rk, X)
    plot_bs_results(x_val, y_eu, y_he, y_rk2, y_rk, X)
    plot_absolute_error(x_val, y_eu, y_he, y_rk2, y_rk, X)
    plot_optimal_point_error(x_val, y_eu, y_he, y_rk2, y_rk, X)


if __name__ == "__main__":
    run_bs_verification()