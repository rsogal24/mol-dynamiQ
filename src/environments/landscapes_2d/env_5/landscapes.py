import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def unequal_barrier_four_well(position, c=0.3):
    x, y = position
    return (1 + c * y) * (x**2 - 1)**2 + (y**2 - 1)**2


def unequal_barrier_four_well_gradient(position, c=0.3):
    x, y = position
    du_dx = 4 * x * (1 + c * y) * (x**2 - 1)
    du_dy = c * (x**2 - 1)**2 + 4 * y * (y**2 - 1)
    return np.array([du_dx, du_dy])

def plot_quadruple_well():
    c = 0.3
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    Z = unequal_barrier_four_well((X, Y), c)
    # On x=0, stationary points solve 4*y**3 - 4*y + c = 0.
    critical_y = np.sort(np.roots([4, 0, -4, c]).real)
    saddle_points = np.array([[-1, 0], [1, 0], [0, critical_y[0]], [0, critical_y[2]]])
    maximum = (0, critical_y[1])

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    surface = ax.contourf(X, Y, Z, levels=50, cmap='viridis')
    contours = ax.contour(
        X, Y, Z, levels=[0.5, 1, 2, 4, 8], colors='white',
        linewidths=0.7, alpha=0.7,
    )
    ax.clabel(contours, inline=True, fontsize=8, fmt='%g')
    ax.scatter(
        [-1, -1, 1, 1], [-1, 1, -1, 1], color='white', edgecolors='black',
        s=70, zorder=3, label='Minima: U = 0',
    )
    ax.scatter(
        saddle_points[:, 0], saddle_points[:, 1], color='orangered', marker='X', edgecolors='black',
        s=90, zorder=3, label='Saddles',
    )
    ax.scatter(
        [maximum[0]], [maximum[1]], color='gold', marker='D', edgecolors='black',
        s=70, zorder=3, label='Local maximum',
    )
    for point in [*saddle_points, maximum]:
        energy = unequal_barrier_four_well(point, c)
        ax.annotate(f'U = {energy:.3f}', point, xytext=(0, 12),
                    textcoords='offset points', ha='center', color='white')
    fig.colorbar(surface, ax=ax, label='Energy U (dimensionless)')
    ax.set(
        title=f'Four wells with unequal barriers (c={c:g})',
        xlabel='x (dimensionless)', ylabel='y (dimensionless)',
        aspect='equal',
    )
    ax.legend(loc='upper right')
    fig_dir = Path(__file__).resolve().parent / 'figs'
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / 'unequal_barrier_four_well_energy_landscape.png', dpi=300)
    plt.show()
    plt.close(fig)



if __name__ == '__main__':
    plot_quadruple_well()
