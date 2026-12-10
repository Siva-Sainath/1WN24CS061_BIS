"""Program 2: Particle Swarm Optimization for Chip Manufacturing Parameters."""

import random
import matplotlib.pyplot as plt


def defect_objective(params):
    """Evaluate wafer defect density (defects/cm^2) from process parameters."""
    temp, pressure, flow = params
    return (
        5.0142
        + 0.015 * (temp - 402.5) ** 2
        + 0.06 * (pressure - 28.0) ** 2
        + 0.002 * (flow - 210.0) ** 2
    )


def yield_objective(params):
    """Evaluate wafer yield percentage (%) from process parameters."""
    temp, pressure, flow = params
    loss = (
        0.002 * (temp - 405.0) ** 2
        + 0.01 * (pressure - 30.0) ** 2
        + 0.0004 * (flow - 215.0) ** 2
    )
    return max(0.0, 99.9997 - loss)


def run_pso(
    objective_fn,
    bounds,
    num_particles=8,
    max_iter=15,
    w=0.65,
    c1=1.5,
    c2=1.5,
    minimize=True,
):
    """Run PSO over continuous fabrication bounds and return best value and history."""
    dim = len(bounds)
    positions = [
        [random.uniform(b[0], b[1]) for b in bounds]
        for _ in range(num_particles)
    ]
    velocities = [
        [random.uniform(-4.0, 4.0) for _ in range(dim)]
        for _ in range(num_particles)
    ]

    p_best_pos = [p[:] for p in positions]
    p_best_val = [objective_fn(p) for p in positions]

    best_idx = (
        min(range(num_particles), key=lambda i: p_best_val[i])
        if minimize
        else max(range(num_particles), key=lambda i: p_best_val[i])
    )
    g_best_pos = p_best_pos[best_idx][:]
    g_best_val = p_best_val[best_idx]

    history = []
    for _ in range(max_iter):
        for i in range(num_particles):
            for d in range(dim):
                r1 = random.random()
                r2 = random.random()
                velocities[i][d] = (
                    w * velocities[i][d]
                    + c1 * r1 * (p_best_pos[i][d] - positions[i][d])
                    + c2 * r2 * (g_best_pos[d] - positions[i][d])
                )
                positions[i][d] = max(
                    bounds[d][0],
                    min(bounds[d][1], positions[i][d] + velocities[i][d]),
                )

            score = objective_fn(positions[i])
            better_p = score < p_best_val[i] if minimize else score > p_best_val[i]
            if better_p:
                p_best_val[i] = score
                p_best_pos[i] = positions[i][:]
                better_g = score < g_best_val if minimize else score > g_best_val
                if better_g:
                    g_best_val = score
                    g_best_pos = positions[i][:]

        history.append(g_best_val)

    return g_best_pos, g_best_val, history


def plot_chip_convergence(defect_hist, yield_hist, save_path=None):
    """Plot defect minimization and yield maximization convergence over iterations."""
    iters = list(range(1, len(defect_hist) + 1))
    fig, ax1 = plt.subplots(figsize=(9, 4.8))

    c_def = "#c53030"
    ax1.set_xlabel("Iteration", fontweight="bold")
    ax1.set_ylabel("Defect Score (defects/cm^2)", color=c_def, fontweight="bold")
    l1 = ax1.plot(
        iters, defect_hist, color=c_def, marker="o", linewidth=2.2, label="Defect Score"
    )
    ax1.tick_params(axis="y", labelcolor=c_def)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    c_yld = "#2f855a"
    ax2.set_ylabel("Wafer Yield (%)", color=c_yld, fontweight="bold")
    l2 = ax2.plot(
        iters, yield_hist, color=c_yld, marker="s", linestyle="--", linewidth=2.2, label="Yield (%)"
    )
    ax2.tick_params(axis="y", labelcolor=c_yld)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True, shadow=True)
    plt.title(
        "PSO Chip Manufacturing Optimization: Defect Minimization vs. Yield Maximization",
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    random.seed(99)
    process_bounds = [(300.0, 500.0), (5.0, 60.0), (50.0, 350.0)]

    print("=== Chip Manufacturing Parameter Optimization (PSO) ===")
    _, best_defect, defect_history = run_pso(
        defect_objective, process_bounds, num_particles=8, max_iter=15, minimize=True
    )
    _, best_yield, yield_history = run_pso(
        yield_objective, process_bounds, num_particles=8, max_iter=15, minimize=False
    )

    print("\nMinimizing Defects Process:")
    for idx, val in enumerate(defect_history, 1):
        print(f"Iteration {idx:02d} : Score = {val:.4f}")

    print("\nMaximizing Yield Process:")
    for idx, val in enumerate(yield_history, 1):
        print(f"Iteration {idx:02d} : Score = {val:.4f}")

    print("\nFinal Report:")
    print(f"Maximum Defect Efficiency : {best_defect:.4f}")
    print(f"Maximum Yield Efficiency  : {best_yield:.4f}%")

    plot_chip_convergence(defect_history, yield_history)
