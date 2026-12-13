"""Compare the five heuristic baselines on one retained toy environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np

from environments.landscapes_2d.heuristics import METHODS, run_campaign
from model.training import ENVIRONMENTS, load_environment

COVERAGE = [f'cells_at_{step}' for step in range(10000, 100001, 10000)]


def read_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def campaign(task):
    environment, method, seed = task
    _, _, _, coverage = run_campaign(load_environment(environment), method, seed)
    return dict(method=method, seed=seed, final_cells=coverage[-1], simulation_steps=100000,
                **dict(zip(COVERAGE, coverage)))


def plot_comparison(rows, directory):
    groups = [{int(r['seed']): int(r['final_cells']) for r in rows if r['method'] == method}
              for method in METHODS]
    seeds = sorted(groups[0])
    if not seeds or any(sorted(group) != seeds for group in groups):
        raise ValueError('Require matching nonempty campaign seeds for every baseline')
    if len(rows) != len(METHODS)*len(seeds):
        raise ValueError('Duplicate campaign rows')
    values = [np.array([group[s] for s in seeds]) for group in groups]
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    ax.boxplot(values, showfliers=False)
    rng = np.random.default_rng(0)
    for i, data in enumerate(values, 1):
        ax.scatter(i+rng.uniform(-.15, .15, len(data)), data, s=18, alpha=.5)
        ax.scatter(i, data.mean(), color='black', marker='D')
    ax.set(xticks=range(1, 6), xticklabels=METHODS, ylabel='Unique cells (out of 64)',
           title=f'Heuristic coverage: {len(seeds)} matched campaigns; 100,000 steps each')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory/'coverage_boxplot.png', dpi=200)
    write_rows(directory/'summary.csv', [dict(method=m, n=len(v), mean_final_cells=float(v.mean()),
        sd_final_cells=float(v.std(ddof=1)) if len(v)>1 else 0.) for m,v in zip(METHODS,values)])
    return fig


def main(workers=4, num_runs=100, base_seed=1000000, environment='env_1'):
    if workers < 1 or num_runs < 1:
        raise ValueError('workers and num_runs must be positive')
    dynamics = load_environment(environment)
    root = Path(dynamics.__file__).parent/'figs'
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='baseline_comparison_', dir=root))
    seeds = [base_seed+10*i for i in range(num_runs)]
    (directory/'plan.json').write_text(json.dumps(dict(environment=environment,
        seeds=seeds, methods=METHODS, simulation_steps_per_campaign=100000), indent=2)+'\n')
    tasks = [(environment, method, seed) for seed in seeds for method in METHODS]
    print(f'Outputs: {directory}', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(campaign, tasks))
    write_rows(directory/'scores.csv', rows)
    plt.close(plot_comparison(rows, directory))
    (directory/'COMPLETE').write_text('All heuristic campaigns completed.\n')
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--num-runs', type=int, default=100)
    parser.add_argument('--base-seed', type=int, default=1000000)
    parser.add_argument('--environment', choices=ENVIRONMENTS, default='env_1')
    main(**vars(parser.parse_args()))
