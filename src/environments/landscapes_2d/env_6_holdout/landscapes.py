"""Held-out curved channels: U=a(u²-s²)²+k[v-curvature*(u²-s²)]².

(u,v) are rotated, translated coordinates. The valley bends between two wells;
training families use straight transverse confinement or quartic four-well forms.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
# Original curved_channel_000 reference parameters, retained from the removed dataset.
PARAMETERS = {'barrier': 0.7673958540958602, 'stiffness': 0.7244436632935028, 'spacing': 1.0767454289633167, 'angle': 0.7481950397763626, 'center_x': -0.09155594235818039, 'center_y': -0.1218753386843538, 'tilt': 0.0, 'coupling': 0.0, 'curvature': 0.466765531141323}


def coordinates(position):
    p = PARAMETERS
    x, y = position[0] - p['center_x'], position[1] - p['center_y']
    c, s = np.cos(p['angle']), np.sin(p['angle'])
    return c*x + s*y, -s*x + c*y


def curved_channel_energy(position):
    u, v = coordinates(position)
    p = PARAMETERS
    q = u*u - p['spacing']**2
    return p['barrier']*q*q + p['stiffness']*(v-p['curvature']*q)**2


def curved_channel_gradient(position):
    u, v = coordinates(position)
    p = PARAMETERS
    q = u*u - p['spacing']**2
    residual = v - p['curvature']*q
    du = 4*p['barrier']*u*q - 4*p['stiffness']*p['curvature']*u*residual
    dv = 2*p['stiffness']*residual
    c, s = np.cos(p['angle']), np.sin(p['angle'])
    return np.array([c*du-s*dv, s*du+c*dv])


def plot_curved_channel(filename=None):
    grid = np.linspace(-2,2,150)
    x,y = np.meshgrid(grid,grid)
    fig,ax = plt.subplots(figsize=(8,6), layout='constrained')
    energy = curved_channel_energy((x,y))
    surface = ax.contourf(x,y,energy,levels=50,cmap='viridis')
    contours = ax.contour(x,y,energy,levels=[0.2,0.5,1.0,2.0],colors='white',linewidths=0.7)
    ax.clabel(contours,fontsize=7,fmt='%g')
    fig.colorbar(surface,ax=ax,label='Energy U (dimensionless)')
    ax.set(xlabel='x (dimensionless)',ylabel='y (dimensionless)',aspect='equal',
           title='Curved-channel reference landscape')
    filename = Path(filename) if filename is not None else Path(__file__).resolve().parent/'figs/curved_channel_landscape.png'
    filename.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(filename,dpi=200)
    plt.show()
    plt.close(fig)


if __name__ == '__main__':
    plot_curved_channel()
