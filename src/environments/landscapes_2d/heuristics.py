"""Archive-only baseline policies with the existing 100,000-step campaign budget."""
import random
from time import perf_counter
import numpy as np

METHODS = ('continuous', 'random_restart', 'least_visited', 'inverse_count', 'frontier')


def select_position(counts, positions, method, rng):
    occupied = np.argwhere(counts > 0)
    if not len(occupied):
        raise ValueError('Cannot restart from an empty archive')
    values = counts[occupied[:,0], occupied[:,1]]
    if method == 'random_restart':
        row, col = occupied[rng.randint(0, len(occupied)-1)]
    elif method == 'least_visited':
        row, col = rng.choice(occupied[values == values.min()])
    elif method == 'inverse_count':
        weights = 1/values
        weights /= weights.sum()
        row, col = occupied[rng.choices(range(len(occupied)), weights=weights, k=1)[0]]
    elif method == 'frontier':
        # Only in-domain cardinal neighbors count; out-of-domain space is not unexplored territory.
        frontier = np.zeros(len(occupied), dtype=int)
        for i,(r,c) in enumerate(occupied):
            frontier[i] = sum(0 <= r+dr < counts.shape[0] and 0 <= c+dc < counts.shape[1]
                              and counts[r+dr,c+dc] == 0 for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)))
        row, col = rng.choice(occupied[frontier == frontier.max()])
    else:
        raise ValueError(f'Unknown restart policy: {method}')
    return positions[row,col].copy()


def run_campaign(dynamics, method, seed, selection_seed=None, timings=None):
    if method not in METHODS:
        raise ValueError(f'Unknown baseline: {method}')
    rng = random.Random(seed+81 if selection_seed is None else selection_seed)
    settings = dict(mobility=1.0, dt=0.0005, temperature=0.2)
    started = perf_counter()
    trajectory = dynamics.gen_traj(0.0, 0.0, **settings,
                                  n_steps=100000 if method == 'continuous' else 10000, seed=seed)
    if timings is not None:
        timings['simulation_seconds'] += perf_counter()-started
    segments = [trajectory]
    if method == 'continuous':
        counts, positions = dynamics.count_visits(trajectory[:1])
        coverage = []
        for end in range(10000,100001,10000):
            additions, representatives = dynamics.count_visits(trajectory[end-9999:end+1])
            new = (counts == 0) & (additions > 0)
            positions[new] = representatives[new]
            counts += additions
            coverage.append(int(np.count_nonzero(counts)))
    else:
        counts, positions = dynamics.count_visits(trajectory)
        coverage = [int(np.count_nonzero(counts))]
        for i in range(9):
            started = perf_counter()
            position = select_position(counts, positions, method, rng)
            if timings is not None:
                timings['selection_seconds'] += perf_counter()-started
            started = perf_counter()
            segment = dynamics.gen_traj(*position, **settings, n_steps=10000, seed=seed+i+1)
            if timings is not None:
                timings['simulation_seconds'] += perf_counter()-started
            segments.append(segment)
            additions, representatives = dynamics.count_visits(segment[1:])
            new = (counts == 0) & (additions > 0)
            positions[new] = representatives[new]
            counts += additions
            coverage.append(int(np.count_nonzero(counts)))
    assert counts.sum() == 100001
    assert sum(len(segment)-1 for segment in segments) == 100000
    assert len(coverage) == 10 and np.all(np.diff(coverage) >= 0)
    return counts, positions, segments, coverage
