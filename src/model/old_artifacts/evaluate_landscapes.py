"""Evaluate a frozen checkpoint with one subprocess per landscape."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from model.old_artifacts.model import DQN
from model.old_artifacts.training import evaluate_policy

LANDSCAPES = ('env_2', 'env_3', 'env_4', 'env_5')
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def latest_checkpoint(root):
    # Only original training runs: copied evaluations and milestone snapshots are excluded.
    candidates = list(Path(root).glob('dqn_seed*/checkpoint.pt'))
    if not candidates:
        raise FileNotFoundError(f'No trained checkpoints under {root}; pass --checkpoint PATH')
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, str(path))).resolve()


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('model_type') == 'candidate_dqn_v1':
        raise ValueError('Use candidate training/evaluation for candidate DQN checkpoints')
    model = DQN(**checkpoint['model_kwargs'])
    if checkpoint['model_kwargs']['n_observations'] != 257 or checkpoint['model_kwargs']['n_actions'] != 64:
        raise ValueError('These landscapes require the 257-input, 64-action checkpoint')
    config = checkpoint['training_config']
    expected = dict(total_budget=100000, segment_steps=10000, grid_size=8,
                    bounds=[-2.0, 2.0], dt=0.0005, temperature=0.2, mobility=1.0)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Checkpoint {key}={config.get(key)!r}; evaluation requires {value!r}')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    if not all(torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise ValueError('Checkpoint contains nonfinite weights')
    model.eval()
    model.requires_grad_(False)
    return model, checkpoint


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def evaluate_landscape(landscape, checkpoint_path, output_dir, base_seed, num_runs):
    started = perf_counter()
    torch.set_num_threads(1)
    dynamics = importlib.import_module(f'environments.landscapes_2d.{landscape}.dynamics')
    if (dynamics.GRID_SIZE, dynamics.LOWER_BOUND, dynamics.UPPER_BOUND) != (8, -2.0, 2.0):
        raise ValueError('Landscape grid/bounds do not match the trained observation representation')
    model, checkpoint = load_model(checkpoint_path)
    output_dir = Path(output_dir)
    timings = dict(simulation_seconds=0.0, policy_selection_seconds=0.0)
    print(f'{landscape}: PID={os.getpid()}, training seed={checkpoint["seed"]}, '
          f'checkpoint episode={checkpoint["episode"]}', flush=True)
    results = evaluate_policy(
        model, torch.device('cpu'), base_seed, num_runs, dynamics=dynamics, timings=timings,
        gamma=checkpoint['training_config']['gamma'],
        output_path=output_dir / 'coverage.csv', q_path=output_dir / 'q_diagnostics.csv',
    )
    cells = np.array([row['final_cells'] for row in results])
    summary = dict(landscape=landscape, worker_pid=os.getpid(), num_runs=num_runs,
                   training_seed=checkpoint['seed'], checkpoint_episode=checkpoint['episode'],
                   mean_final_cells=float(cells.mean()),
                   sd_final_cells=float(cells.std(ddof=1)) if num_runs > 1 else None,
                   mean_coverage_fraction=float(cells.mean() / 64),
                   simulation_steps_per_campaign=100000, training_performed=False)
    timings.update(worker_wall_seconds=perf_counter()-started,
                   simulation_steps=num_runs * 100000, restart_decisions=num_runs * 9,
                   device='cpu', torch_threads=1)
    write_json(output_dir / 'summary.json', summary)
    write_json(output_dir / 'timing.json', timings)
    print(f'{landscape}: mean final cells={cells.mean():.2f}', flush=True)
    return summary


def run_evaluation(checkpoint_path=None, *, checkpoint_root=None, output_root=None,
                   landscapes=LANDSCAPES, workers=4, base_seed=42, num_runs=100):
    if workers < 1 or num_runs < 1 or base_seed < 0:
        raise ValueError('workers and num_runs must be positive; base_seed must be nonnegative')
    if not landscapes or len(set(landscapes)) != len(landscapes) or not set(landscapes) <= set(LANDSCAPES):
        raise ValueError(f'Choose distinct landscapes from {LANDSCAPES}')
    checkpoint_path = (Path(checkpoint_path).resolve() if checkpoint_path else
                       latest_checkpoint(checkpoint_root or PROJECT_ROOT / 'runs/mps_long_training'))
    _, checkpoint = load_model(checkpoint_path)
    output_root = Path(output_root or PROJECT_ROOT / 'runs')
    output_root.mkdir(parents=True, exist_ok=True)
    suite = Path(mkdtemp(prefix='landscape_evaluation_', dir=output_root)).resolve()
    frozen_checkpoint = suite / 'checkpoint.pt'
    shutil.copyfile(checkpoint_path, frozen_checkpoint)
    digest = hashlib.sha256(frozen_checkpoint.read_bytes()).hexdigest()
    source_root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), source_root/'model/old_artifacts/training.py', source_root/'model/old_artifacts/model.py',
               source_root/'model/old_artifacts/data_prep.py']
    for name in landscapes:
        sources += list((source_root/'environments/landscapes_2d'/name).glob('*.py'))
    manifest = dict(
        checkpoint=str(checkpoint_path), checkpoint_sha256=digest,
        training_seed=checkpoint['seed'], checkpoint_episode=checkpoint['episode'],
        training_config=checkpoint['training_config'], landscapes=list(landscapes),
        seeds=[base_seed + 10*i for i in range(num_runs)], epsilon=0.0,
        workers=min(workers, len(landscapes)), device='cpu', simulation_steps_per_campaign=100000,
        segment_steps=10000, dt=0.0005, temperature=0.2, mobility=1.0,
        grid_size=8, bounds=[-2.0, 2.0], initial_position=[0.0, 0.0],
        archive='first observed position per cell; restart points not counted again',
        failed_campaigns='No replacement or exclusion; worker failure marks the suite incomplete',
        timing_note='Policy selection includes observation construction, forward pass and masking; '
                    'worker wall time also includes archives, Q diagnostics, loading and output I/O. '
                    'Concurrent worker times must not be added to estimate suite wall time.',
        source_sha256={str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sources},
    )
    write_json(suite / 'manifest.json', manifest)
    print(f'Checkpoint: {checkpoint_path}\nOutputs: {suite}', flush=True)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MPLBACKEND='Agg', MPLCONFIGDIR=str(suite / '.matplotlib'))
    started = perf_counter()

    def run_one(landscape):
        directory = suite / landscape
        directory.mkdir()
        command = [sys.executable, '-u', '-m', 'model.old_artifacts.evaluate_landscapes',
                   '--worker-landscape', landscape, '--worker-dir', str(directory),
                   '--checkpoint', str(frozen_checkpoint), '--base-seed', str(base_seed),
                   '--num-runs', str(num_runs)]
        print(f'Starting {landscape}; log: {directory / "console.log"}', flush=True)
        with (directory / 'console.log').open('w') as handle:
            result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                    env=environment, check=False)
        return landscape, result.returncode

    outcomes = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(landscapes))) as executor:
        jobs = {executor.submit(run_one, name): name for name in landscapes}
        for future in as_completed(jobs):
            name = jobs[future]
            try:
                _, code = future.result()
                outcomes[name] = dict(returncode=code)
            except Exception as error:
                outcomes[name] = dict(returncode=-1, error=str(error))
            write_json(suite / 'execution_status.json', outcomes)
            print(f'{name}: {"completed" if outcomes[name]["returncode"] == 0 else "FAILED"}', flush=True)
    complete = all(item['returncode'] == 0 for item in outcomes.values())
    write_json(suite / 'timing.json', dict(suite_wall_seconds=perf_counter()-started, complete=complete))
    if not complete:
        raise RuntimeError(f'Evaluation incomplete; inspect {suite}/env_*/console.log')
    summaries = [json.loads((suite/name/'summary.json').read_text()) for name in landscapes]
    with (suite / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f'Completed: {suite / "summary.csv"}', flush=True)
    return suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Default: latest original MPS training checkpoint')
    parser.add_argument('--checkpoint-root', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--landscapes', nargs='+', choices=LANDSCAPES, default=list(LANDSCAPES))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--base-seed', type=int, default=42)
    parser.add_argument('--num-runs', type=int, default=100)
    parser.add_argument('--worker-landscape', choices=LANDSCAPES, help=argparse.SUPPRESS)
    parser.add_argument('--worker-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_landscape:
        evaluate_landscape(args.worker_landscape, args.checkpoint, args.worker_dir,
                           args.base_seed, args.num_runs)
    else:
        run_evaluation(args.checkpoint, checkpoint_root=args.checkpoint_root,
                       output_root=args.output_root, landscapes=args.landscapes,
                       workers=args.workers, base_seed=args.base_seed, num_runs=args.num_runs)
