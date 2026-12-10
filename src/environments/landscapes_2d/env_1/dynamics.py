import numpy as np
import matplotlib.pyplot as plt
# Support package imports and running this file directly.
if __package__:
    from .landscapes import double_well_gradient, double_well_energy
else:
    from landscapes import double_well_gradient, double_well_energy # type: ignore

LOWER_BOUND = -2.0
UPPER_BOUND = 2.0
GRID_SIZE = 8

def position_to_cell(position):
    position = np.asarray(position, dtype=float)
    if (position.shape != (2,)
            or not np.isfinite(position).all()
            or np.any(position < LOWER_BOUND)
            or np.any(position > UPPER_BOUND)):
        raise ValueError("Position must contain two finite coordinates inside [-2, 2]")

    cell_width = (UPPER_BOUND - LOWER_BOUND) / GRID_SIZE
    indices = np.floor((position - LOWER_BOUND) / cell_width).astype(int)

    # The upper boundary belongs to the last cell.
    column, row = np.minimum(indices, GRID_SIZE - 1)
    return (row, column)

def count_visits(trajectory):
    visit_counts = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    visit_pos = np.zeros((GRID_SIZE, GRID_SIZE, 2), dtype=float)
    for position in trajectory:
        row, column = position_to_cell(position)
        if visit_counts[row, column] == 0:
            visit_pos[row, column] = position
        visit_counts[row, column] += 1
    return visit_counts, visit_pos

def reflect_position(position):
    position = np.asarray(position, dtype=float)
    if not np.isfinite(position).all():
        raise FloatingPointError("Cannot reflect a nonfinite position")
    width = UPPER_BOUND - LOWER_BOUND
    # Folding a two-width period handles overshoots across multiple walls.
    offset = (position - LOWER_BOUND) % (2 * width)
    folded = np.where(offset <= width, offset, 2 * width - offset)
    reflected_pos = LOWER_BOUND + folded

    return reflected_pos

def gen_traj(pos_1, pos_2, mobility, dt, temperature, n_steps, seed, *, gradient_fn=None):
    if (not np.isfinite([mobility, dt, temperature]).all()
            or mobility < 0 or dt <= 0 or temperature < 0):
        raise ValueError("Require finite mobility >= 0, dt > 0 and temperature >= 0")
    if not isinstance(n_steps, (int, np.integer)) or isinstance(n_steps, bool) or n_steps < 0:
        raise ValueError("n_steps must be a nonnegative integer")
    gradient_fn = double_well_gradient if gradient_fn is None else gradient_fn
    rng = np.random.default_rng(seed)
    position  = np.array([pos_1, pos_2], dtype=float)
    if (not np.isfinite(position).all()
            or np.any(position < LOWER_BOUND)
            or np.any(position > UPPER_BOUND)):
        raise ValueError("Initial position must be finite and inside [-2, 2] on each axis")
    trajectory = np.zeros((n_steps + 1, 2))
    trajectory[0] = position
    for step in range(n_steps):
        gradient = gradient_fn(position)
        drift = -mobility * gradient * dt

        xi = rng.standard_normal(size=position.shape)
        noise = np.sqrt(2 * mobility * temperature * dt) * xi
        position = reflect_position(position + drift + noise)

        trajectory[step+1] = position
    return trajectory

def plot_trajectory(trajectory, filename="langevin_trajectory_orig.png", *,
                    energy_fn=None, title="Langevin trajectory on the double-well landscape"):
    x = np.linspace(LOWER_BOUND, UPPER_BOUND, 100)
    y = np.linspace(LOWER_BOUND, UPPER_BOUND, 100)
    X, Y = np.meshgrid(x, y)
    energy_fn = double_well_energy if energy_fn is None else energy_fn
    Z = energy_fn((X, Y))

    fig, ax = plt.subplots(figsize=(8, 6))
    surface = ax.contourf(X, Y, Z, levels=50, cmap="viridis")
    fig.colorbar(surface, ax=ax, label="Energy U (dimensionless)")

    grid_edges = np.linspace(LOWER_BOUND, UPPER_BOUND, GRID_SIZE + 1)
    ax.set_xticks(grid_edges)
    ax.set_yticks(grid_edges)
    ax.set_axisbelow('line')
    ax.grid(True, color='white', linestyle='--', linewidth=0.7, alpha=0.5)

    ax.plot(trajectory[:, 0], trajectory[:, 1],
        color="white", linewidth=0.6, alpha=0.7)
    ax.scatter(*trajectory[0], color="lime", label="Start", zorder=3)
    ax.scatter(*trajectory[-1], color="red", label="End", zorder=3)

    ax.set(
    xlabel="x (dimensionless)",
    ylabel="y (dimensionless)",
    title=title,
    aspect="equal",
    )
    ax.legend()
    fig.savefig(filename, dpi=300)
    plt.show()
    plt.close(fig)

def plot_visit_heatmap(visit_counts, ax, title, vmax=None):
    visit_counts = np.asarray(visit_counts)
    if (visit_counts.shape != (GRID_SIZE, GRID_SIZE)
            or not np.isfinite(visit_counts).all()
            or np.any(visit_counts < 0)):
        raise ValueError("Visit counts must be a finite, nonnegative grid")
    heatmap = ax.imshow(
        visit_counts, origin="lower",
        extent=[LOWER_BOUND, UPPER_BOUND, LOWER_BOUND, UPPER_BOUND],
        cmap="coolwarm", vmin=0, vmax=vmax, interpolation="nearest",
    )
    ax.set(xlabel="x (dimensionless)", ylabel="y (dimensionless)", title=title)
    grid_edges = np.linspace(LOWER_BOUND, UPPER_BOUND, GRID_SIZE + 1)
    ax.set_xticks(grid_edges)
    ax.set_yticks(grid_edges)
    ax.grid(color="black", linewidth=0.3, alpha=0.3)
    return heatmap


def sanity_check(trajectory):
    if not np.all((trajectory >= LOWER_BOUND) & (trajectory <= UPPER_BOUND)):
        raise ValueError("Trajectory contains positions outside the bounds [-2, 2]")
    if trajectory.shape[0] < 2:
        raise ValueError("Trajectory must contain at least two positions")
    print("Sanity check passed: All positions are within the bounds [-2, 2] and trajectory has sufficient length.")


if __name__ == "__main__":
    trajectory = gen_traj(0.0, 0.0, mobility=1.0, dt=0.0005, temperature=0.2, n_steps=10000, seed=42)
    sanity_check(trajectory)

    visit_counts, visit_pos = count_visits(trajectory)
    visited_cells = np.count_nonzero(visit_counts)
   
    print(visit_counts)

    print(visit_pos)


    plot_trajectory(trajectory)
