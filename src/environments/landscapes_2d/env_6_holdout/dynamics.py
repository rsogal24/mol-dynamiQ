"""Dynamics for the single retained curved-channel reference landscape."""
from pathlib import Path
from environments.landscapes_2d.env_1.dynamics import (
    GRID_SIZE, LOWER_BOUND, UPPER_BOUND, position_to_cell, count_visits,
    reflect_position, plot_visit_heatmap, sanity_check,
)
from environments.landscapes_2d.env_1 import dynamics as base
from environments.landscapes_2d.env_6_holdout.landscapes import curved_channel_energy, curved_channel_gradient


def gen_traj(pos_1, pos_2, mobility, dt, temperature, n_steps, seed):
    return base.gen_traj(pos_1, pos_2, mobility, dt, temperature, n_steps, seed,
                         gradient_fn=curved_channel_gradient)


def plot_trajectory(trajectory, filename=None):
    if filename is None:
        filename = Path(__file__).resolve().parent/'figs/langevin_trajectory_orig.png'
    base.plot_trajectory(trajectory, filename, energy_fn=curved_channel_energy,
                         title='Langevin trajectory: curved channel')


if __name__ == '__main__':
    trajectory = gen_traj(0,0,mobility=1,dt=0.0005,temperature=0.2,n_steps=10000,seed=40000000)
    sanity_check(trajectory)
    plot_trajectory(trajectory)
