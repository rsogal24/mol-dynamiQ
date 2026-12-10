"""Rerun env_1 baselines on the saved pretrained DQN evaluation seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from environments.landscapes_2d.env_1 import dynamics
from environments.landscapes_2d.heuristics import METHODS, run_campaign

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[3]
DQN_RUNS = [PROJECT/'runs/mps_long_training'/name for name in (
    'dqn_seed42_2rruonxi', 'dqn_seed20042_x1om0h30', 'dqn_seed40042_krby1kp3')]
COVERAGE = [f'cells_at_{step}' for step in range(10000, 100001, 10000)]


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def saved_dqns():
    from model.old_artifacts.evaluate_landscapes import load_model
    rows, sources = [], []
    seeds = list(range(1000000, 1001000, 10))
    for directory in DQN_RUNS:
        _, checkpoint = load_model(directory/'checkpoint.pt')
        config = json.loads((directory/'config.json').read_text())
        assert checkpoint['episode'] == 1016 and checkpoint['seed'] == config['seed']
        assert config['validation_seed'] == seeds[0] and config['validation_runs'] == len(seeds)
        energy_hash = hashlib.sha256((ROOT/'landscapes.py').read_bytes()).hexdigest()
        assert config['source_sha256']['environments/landscapes_2d/env_1/landscapes.py'] == energy_hash
        values = read_rows(directory/'validation_after.csv')
        assert [int(r['seed']) for r in values] == seeds
        for value in values:
            coverage = [int(value[key]) for key in COVERAGE]
            assert len(coverage) == 10 and np.all(np.diff(coverage) >= 0)
            assert 0 < coverage[-1] <= 64 and coverage[-1] == int(value['final_cells'])
            rows.append(dict(method=f'DQN_{config["seed"]}', seed=int(value['seed']),
                final_cells=coverage[-1], simulation_steps=100000,
                **dict(zip(COVERAGE, coverage))))
        sources.append(dict(training_seed=config['seed'], checkpoint_episode=1016,
            run=str(directory.relative_to(PROJECT)),
            sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                    for name in ('checkpoint.pt','config.json','validation_after.csv')}))
    return rows, sources, seeds


def campaign(task):
    method, seed = task
    timings = dict(simulation_seconds=0.0, selection_seconds=0.0)
    started = perf_counter()
    counts, _, _, coverage = run_campaign(dynamics, method, seed, timings=timings)
    row = dict(method=method, seed=seed, final_cells=coverage[-1], simulation_steps=100000,
               **dict(zip(COVERAGE, coverage)))
    return row, counts, dict(method=method, seed=seed, **timings, wall_seconds=perf_counter()-started)


def plot_comparison(rows, directory):
    """Keep training replicates separate; each dot is one simulation campaign."""
    directory = Path(directory)
    methods = list(METHODS) + ['DQN_42', 'DQN_20042', 'DQN_40042']
    labels = ['Continuous', 'Random\nrestart', 'Least\nvisited', 'Inverse\ncount', 'Spatial\nfrontier',
              'DQN\nseed 42', 'DQN\nseed 20042', 'DQN\nseed 40042']
    by_method = [{int(r['seed']):int(r['final_cells']) for r in rows if r['method']==m} for m in methods]
    seeds = sorted(by_method[0])
    assert len(rows) == len(methods)*len(seeds) and len(seeds) == 100
    assert all(sorted(group)==seeds for group in by_method)
    values = [np.array([group[s] for s in seeds]) for group in by_method]
    fig, ax = plt.subplots(figsize=(14,6), layout='constrained')
    boxes = ax.boxplot(values, patch_artist=True, showfliers=False)
    colors = ['tab:blue','tab:red','tab:green','tab:purple','tab:orange'] + ['#135f70']*3
    rng = np.random.default_rng(0)
    for i,(v,color) in enumerate(zip(values,colors),1):
        boxes['boxes'][i-1].set(facecolor=color,alpha=.25)
        ax.scatter(i+rng.uniform(-.16,.16,len(v)),v,color=color,s=20,alpha=.55,edgecolors='white',linewidths=.3)
        ax.scatter(i,v.mean(),marker='D',color='black',s=35,zorder=4)
        ax.text(i,46,f'{v.mean():.2f}',ha='center',fontsize=10)
    ax.axvline(5.5,color='gray',linestyle=':',alpha=.6)
    ax.set(xticks=range(1,9),xticklabels=labels,ylim=(0,64),ylabel='Final unique cells (out of 64)',
        title='env_1: five baselines and three pretrained DQNs\n100 matched campaigns per method; 100,000 simulation steps each')
    ax.text(.01,.97,'Dots: campaigns | black diamonds / numbers: means',transform=ax.transAxes,va='top',fontsize=9)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(directory/'coverage_boxplot_with_dqns.png',dpi=200)
    write_rows(directory/'summary.csv',[dict(method=m,n=len(v),mean_final_cells=float(v.mean()),
        sd_final_cells=float(v.std(ddof=1))) for m,v in zip(methods,values)])
    return fig


def main(workers=4):
    dqn_rows, sources, seeds = saved_dqns()
    root = ROOT/'figs'; root.mkdir(parents=True,exist_ok=True)
    directory = Path(mkdtemp(prefix='matched_dqn_comparison_',dir=root))
    plan = dict(dqn_sources=sources,seeds=seeds,methods=list(METHODS),workers=workers,
        simulation_steps_per_campaign=100000,selection_seed_rule='campaign seed + 81',
        dqn_data='Saved greedy env_1 evaluations after 1000 learning episodes; reused, not retrained or rerun',
        interpretation='Exploratory env_1 development comparison; not the mixed-landscape held-out experiment',
        source_sha256={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),ROOT/'dynamics.py',ROOT/'landscapes.py',ROOT.parent/'heuristics.py')})
    (directory/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    write_rows(directory/'dqn_scores.csv',dqn_rows)
    print(f'Outputs: {directory}',flush=True)
    rows, grids, timings = [], [], []
    started = perf_counter()
    tasks = [(method,seed) for seed in seeds for method in METHODS]
    with (directory/'baseline_scores.csv').open('w',newline='') as handle, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(handle,fieldnames=list(dqn_rows[0]));writer.writeheader()
        for i,(row,grid,timing) in enumerate(pool.map(campaign,tasks),1):
            writer.writerow(row);handle.flush()
            rows.append(row);grids.append(grid);timings.append(timing)
            if i%25==0:print(f'Completed {i}/{len(tasks)} baseline campaigns',flush=True)
    np.savez_compressed(directory/'visit_counts.npz',counts=np.array(grids),
        methods=np.array([r['method'] for r in rows]),seeds=np.array([r['seed'] for r in rows]))
    write_rows(directory/'baseline_timing.csv',timings)
    write_rows(directory/'scores.csv',rows+dqn_rows)
    plt.close(plot_comparison(rows+dqn_rows,directory))
    (directory/'timing.json').write_text(json.dumps(dict(baseline_wall_seconds=perf_counter()-started,
        campaigns=500,simulation_steps=50000000,workers=workers),indent=2)+'\n')
    (directory/'COMPLETE').write_text('500 fresh baseline campaigns; 300 matched saved DQN evaluations.\n')
    print(f'Completed: {directory}',flush=True)
    return directory


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.workers<1:parser.error('workers must be positive')
    main(args.workers)
