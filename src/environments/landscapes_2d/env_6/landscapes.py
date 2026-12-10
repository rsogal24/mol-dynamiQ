"""Held-out curved channels: U=a(u²-s²)²+k[v-curvature*(u²-s²)]².

(u,v) are rotated, translated coordinates. The valley bends between two wells;
training families use straight transverse confinement or quartic four-well forms.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from environments.landscapes_2d.samples import Landscape, load_holdout

DEFAULT = Landscape(load_holdout()[0])


def curved_channel_energy(position):
    return DEFAULT.energy(position)


def curved_channel_gradient(position):
    return DEFAULT.gradient(position)


def plot_curved_channel(record=None, filename=None):
    landscape = DEFAULT if record is None else Landscape(record)
    grid = np.linspace(-2,2,150)
    x,y = np.meshgrid(grid,grid)
    fig,ax = plt.subplots(figsize=(8,6), layout='constrained')
    energy = landscape.energy((x,y))
    surface = ax.contourf(x,y,energy,levels=50,cmap='viridis')
    contours = ax.contour(x,y,energy,levels=[0.2,0.5,1.0,2.0],colors='white',linewidths=0.7)
    ax.clabel(contours,fontsize=7,fmt='%g')
    fig.colorbar(surface,ax=ax,label='Energy U (dimensionless)')
    ax.set(xlabel='x (dimensionless)',ylabel='y (dimensionless)',aspect='equal',
           title=f'Curved-channel family holdout: {landscape.id}')
    filename = Path(filename) if filename is not None else Path(__file__).resolve().parent/'figs/curved_channel_landscape.png'
    filename.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(filename,dpi=200)
    plt.show()
    plt.close(fig)


if __name__ == '__main__':
    plot_curved_channel()
