import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
def quadruple_well(position):
    (x, y) = position
    u = (x**2 - 1)**2 + (y**2-1)**2
    return u

def quadruple_well_gradient(position):
    (x, y) = position
    du_dx = 4 * x * (x**2 - 1)
    du_dy = 4 * y * (y**2 - 1)
    return np.array([du_dx, du_dy])

def plot_quadruple_well():
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    Z = quadruple_well((X, Y))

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
        [-1, 1, 0, 0], [0, 0, -1, 1], color='orangered', marker='X', edgecolors='black',
        s=90, zorder=3, label='Saddles: U = 1',
    )
    ax.scatter(
        [0], [0], color='gold', marker='D', edgecolors='black',
        s=70, zorder=3, label='Local maximum: U = 2',
    )
    fig.colorbar(surface, ax=ax, label='Energy U (dimensionless)')
    ax.set(
        title='Symmetric four-well energy landscape',
        xlabel='x (dimensionless)', ylabel='y (dimensionless)',
        aspect='equal',
    )
    ax.legend(loc='upper right')
    fig_dir = Path(__file__).resolve().parent / 'figs'
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / 'quadruple_well_energy_landscape.png', dpi=300)
    plt.show()
    plt.close(fig)



if __name__ == '__main__':
    plot_quadruple_well()
