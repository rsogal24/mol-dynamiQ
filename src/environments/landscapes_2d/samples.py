"""Frozen landscape instances; the policy receives archives, never these parameters."""
import json
from pathlib import Path
import numpy as np
from .env_1 import dynamics as base

ROOT = Path(__file__).resolve().parent
FAMILIES = ('double_well', 'asymmetric_double_well', 'four_well', 'unequal_barrier_four_well')
PARAMETER_RANGES = dict(barrier=(0.75, 1.75), stiffness=(0.6, 1.4), spacing=(0.85, 1.1),
                        angle=(-np.pi/2, np.pi/2), center_x=(-0.15, 0.15), center_y=(-0.15, 0.15))
SIMULATION = dict(total_budget=100000, segment_steps=10000, mobility=1.0, dt=0.0005,
                  temperature=0.2, grid_size=8, bounds=[-2.0, 2.0], initial_position=[0.0, 0.0])


def load_split(split):
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Choose train, validation or test; the family holdout is loaded separately')
    return json.loads((ROOT/'datasets/splits_v1.json').read_text())[split]


def load_holdout():
    return json.loads((ROOT/'env_6_holdout/instances.json').read_text())['instances']


class Landscape:
    GRID_SIZE = base.GRID_SIZE
    LOWER_BOUND = base.LOWER_BOUND
    UPPER_BOUND = base.UPPER_BOUND
    count_visits = staticmethod(base.count_visits)
    position_to_cell = staticmethod(base.position_to_cell)
    plot_visit_heatmap = staticmethod(base.plot_visit_heatmap)

    def __init__(self, record):
        self.id = record['id']
        self.family = record['family']
        self.parameters = dict(record['parameters'])
        if self.family not in (*FAMILIES, 'curved_channel'):
            raise ValueError(f'Unknown family: {self.family}')
        p = self.parameters
        expected = {*PARAMETER_RANGES, 'tilt', 'coupling', 'curvature'}
        if set(p) != expected or not np.isfinite(list(p.values())).all():
            raise ValueError('Parameters must have the documented keys and finite values')
        if min(p['barrier'], p['stiffness'], p['spacing']) <= 0:
            raise ValueError('Barrier, stiffness and spacing must be positive')
        if self.family == 'asymmetric_double_well' and abs(p['tilt']) >= 8*p['barrier']*p['spacing']**3/(3*np.sqrt(3)):
            raise ValueError('Tilt eliminates the double-well structure')
        if self.family == 'unequal_barrier_four_well' and abs(p['coupling'])*np.hypot(2+abs(p['center_x']), 2+abs(p['center_y'])) >= 1:
            raise ValueError('Coupling must leave a positive quartic coefficient throughout the domain')
        self.cosine, self.sine = np.cos(p['angle']), np.sin(p['angle'])

    def coordinates(self, position):
        x, y = position
        x, y = x-self.parameters['center_x'], y-self.parameters['center_y']
        return self.cosine*x+self.sine*y, -self.sine*x+self.cosine*y

    def energy(self, position):
        u, v = self.coordinates(position)
        p = self.parameters
        a, k, s = p['barrier'], p['stiffness'], p['spacing']
        q = u*u-s*s
        if self.family == 'curved_channel':
            return a*q*q + k*(v-p['curvature']*q)**2
        if self.family == 'unequal_barrier_four_well':
            return a*(1+p['coupling']*v)*q*q + k*(v*v-s*s)**2
        if self.family == 'four_well':
            return a*q*q + k*(v*v-s*s)**2
        return a*q*q + k*v*v + (p['tilt']*u if self.family == 'asymmetric_double_well' else 0)

    def gradient(self, position):
        u, v = self.coordinates(position)
        p = self.parameters
        a, k, s = p['barrier'], p['stiffness'], p['spacing']
        q = u*u-s*s
        if self.family == 'curved_channel':
            residual = v-p['curvature']*q
            du = 4*a*u*q - 4*k*p['curvature']*u*residual
            dv = 2*k*residual
        elif self.family == 'unequal_barrier_four_well':
            du = 4*a*u*(1+p['coupling']*v)*q
            dv = a*p['coupling']*q*q + 4*k*v*(v*v-s*s)
        elif self.family == 'four_well':
            du, dv = 4*a*u*q, 4*k*v*(v*v-s*s)
        else:
            du, dv = 4*a*u*q, 2*k*v
            if self.family == 'asymmetric_double_well':
                du += p['tilt']
        return np.array([self.cosine*du-self.sine*dv, self.sine*du+self.cosine*dv])

    def gen_traj(self, pos_1, pos_2, mobility, dt, temperature, n_steps, seed):
        return base.gen_traj(pos_1, pos_2, mobility, dt, temperature, n_steps, seed,
                             gradient_fn=self.gradient)

    def plot_trajectory(self, trajectory, filename):
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        base.plot_trajectory(trajectory, filename, energy_fn=self.energy,
                             title=f'Langevin trajectory: {self.id}')
