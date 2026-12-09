import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def asymmetric_double_well(position, a, b):
    (x, y) = position
    u = a*(x**2 - 1)**2 + (y**2) +b*x
    return u

def assymetric_double_well_gradient(position, a, b):
    (x, y) = position
    
    du_dx = 4 * a * x * (x**2 - 1) + b
    du_dy = 2 * y
    return np.array([du_dx, du_dy])


def plot_double_well():
    a, b = 1.0, 0.3
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    Z = asymmetric_double_well((X, Y), a, b)
    # At y=0, stationary points solve 4*a*x**3 - 4*a*x + b = 0.
    critical_x = np.sort(np.roots([4 * a, 0, -4 * a, b]).real)
    minima_x = critical_x[[0, 2]]
    saddle_x = critical_x[1]

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    surface = ax.contourf(X, Y, Z, levels=50, cmap='viridis')
    contours = ax.contour(
        X, Y, Z, levels=[-0.2, 0, 0.5, 1, 2, 4, 8], colors='white',
        linewidths=0.7, alpha=0.7,
    )
    ax.clabel(contours, inline=True, fontsize=8, fmt='%g')
    ax.scatter(
        minima_x, [0, 0], color='white', edgecolors='black',
        s=70, zorder=3, label='Minima',
    )
    ax.scatter(
        [saddle_x], [0], color='orangered', marker='X', edgecolors='black',
        s=90, zorder=3, label='Saddle',
    )
    for point_x in critical_x:
        energy = asymmetric_double_well((point_x, 0), a, b)
        ax.annotate(f'U = {energy:.3f}', (point_x, 0), xytext=(0, 12),
                    textcoords='offset points', ha='center', color='white')
    fig.colorbar(surface, ax=ax, label='Energy U (dimensionless)')
    ax.set(
        title=f'Asymmetric double well (a={a:g}, b={b:g})',
        xlabel='x (dimensionless)', ylabel='y (dimensionless)',
        aspect='equal',
    )
    ax.legend(loc='upper right')
    fig_dir = Path(__file__).resolve().parent / 'figs'
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / 'asymmetric_double_well_energy_landscape.png', dpi=300)
    plt.show()
    plt.close(fig)



if __name__ == '__main__':
    plot_double_well()
