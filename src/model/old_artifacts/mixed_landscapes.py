"""Continue pretrained weights on the frozen training split; select on validation, then test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from environments.landscapes_2d.samples import ROOT, load_split
from model.old_artifacts.evaluate_landscapes import load_model, write_json
from model.old_artifacts.training import train, evaluate_policy

PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = PROJECT / 'runs/mps_long_training/dqn_seed40042_krby1kp3/checkpoint.pt'


def load_dataset():
    path = ROOT / 'datasets/splits_v1.json'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = json.loads((ROOT / 'datasets/checksums_v1.json').read_text())['datasets/splits_v1.json']
    if digest != expected:
        raise ValueError('Frozen dataset checksum changed; do not silently change the experiment')
    splits = {name: load_split(name) for name in ('train', 'validation', 'test')}
    records = sum(splits.values(), [])
    if ([len(splits[s]) for s in splits] != [60, 20, 20]
            or len({r['id'] for r in records}) != 100
            or any(r['family'] == 'curved_channel' for r in records)):
        raise ValueError('Expected disjoint 60/20/20 familiar-family splits')
    starts = sorted(r['campaign_seed_base'] for r in records)
    if any(b-a < 10000 for a,b in zip(starts, starts[1:])):
        raise ValueError('Dataset dynamics seed blocks overlap')
    return splits, digest


def instance_summary(results):
    rows = []
    for name in sorted({r['landscape'] for r in results}):
        group = [r for r in results if r['landscape'] == name]
        values = np.array([float(r['final_cells']) for r in group])
        rows.append(dict(landscape=name, family=group[0]['family'], num_runs=len(values),
                         mean_final_cells=float(values.mean()),
                         sd_final_cells=float(values.std(ddof=1)) if len(values)>1 else None))
    return rows


def select_checkpoint(run_dir, milestones):
    candidates = [(0, run_dir/'initial_checkpoint.pt', run_dir/'validation_before.csv')]
    candidates += [(n, run_dir/f'episode_{n}/checkpoint.pt', run_dir/f'episode_{n}/validation.csv')
                   for n in milestones]
    config = json.loads((run_dir/'config.json').read_text())
    candidates.append((config['num_episodes'], run_dir/'checkpoint.pt', run_dir/'validation_after.csv'))
    scores = []
    for episode, checkpoint, coverage in candidates:
        with coverage.open() as handle:
            rows = instance_summary(list(csv.DictReader(handle)))
        scores.append(dict(episode=episode, checkpoint=str(checkpoint),
                           validation_mean_cells=float(np.mean([r['mean_final_cells'] for r in rows]))))
    # Keep the earliest checkpoint on ties, including the starting weights if training does not help.
    return max(scores, key=lambda r:r['validation_mean_cells']), scores


def evaluate_test(checkpoint, records, directory, device, num_runs=20):
    model, saved = load_model(checkpoint)
    model.to(device)
    timings = dict(simulation_seconds=0.0, policy_selection_seconds=0.0)
    started = perf_counter()
    results = evaluate_policy(model, device, num_runs=num_runs, landscapes=records,
        gamma=saved['training_config']['gamma'], timings=timings,
        output_path=directory/'test.csv', q_path=directory/'test_q.csv')
    rows = instance_summary(results)
    with (directory/'test_instances.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    means = np.array([r['mean_final_cells'] for r in rows])
    summary = dict(num_landscapes=len(rows), runs_per_landscape=num_runs,
        mean_final_cells=float(means.mean()), sd_across_landscape_means=float(means.std(ddof=1)),
        simulation_steps_per_campaign=100000, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    timings.update(wall_seconds=perf_counter()-started, device=str(device),
                   simulation_steps=len(results)*100000)
    write_json(directory/'test_summary.json', summary)
    write_json(directory/'test_timing.json', timings)
    return summary


def main(checkpoint=DEFAULT_CHECKPOINT, seed=40042):
    if not torch.backends.mps.is_available():
        raise SystemExit('MPS is unavailable here. Run this command in Terminal on your Mac; no CPU training started.')
    torch.set_num_threads(1)
    probe = torch.ones(2, device='mps', requires_grad=True)
    probe.square().sum().backward()
    torch.mps.synchronize()
    assert probe.grad.cpu().tolist() == [2.0, 2.0]
    checkpoint = Path(checkpoint).resolve()
    _, parent = load_model(checkpoint)
    splits, digest = load_dataset()
    warmup, learning = 60, 1200
    milestones = (360, 660, 960)
    output = PROJECT / 'runs/mixed_landscapes'
    output.mkdir(parents=True, exist_ok=True)
    suite = Path(mkdtemp(prefix=f'seed{seed}_', dir=output))
    plan = dict(dataset_sha256=digest, initial_checkpoint=str(checkpoint),
        initial_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        parent_seed=parent['seed'], parent_episode=parent['episode'], seed=seed,
        warmup_episodes=warmup, learning_episodes=learning, validation_episodes=list(milestones),
        validation_runs_per_landscape=5, test_runs_per_landscape=20,
        selection='Highest mean validation coverage across landscapes; earliest checkpoint on ties',
        test_rule='Evaluate selected frozen checkpoint once, after selection; no test-based tuning',
        family_holdout_evaluated=False, failed_campaigns='Stop and retain partial outputs; never replace seeds',
        splits=splits)
    write_json(suite/'plan.json', plan)
    print(f'Mixed-landscape outputs: {suite}', flush=True)
    run_dir = train(num_episodes=warmup+learning, warmup_episodes=warmup,
        initial_checkpoint=checkpoint, training_landscapes=splits['train'],
        validation_landscapes=splits['validation'], validation_runs=5,
        validation_episodes=milestones, seed=seed, device='mps',
        output_root=suite, run_name='training', hidden_size=parent['model_kwargs']['hidden_size'],
        balanced_replay=True, learning_rate=3e-4, decay_episodes=600,
        updates_per_episode=4, target_update_interval=50, gamma=1.0)
    if load_dataset()[1] != digest:
        raise ValueError('Dataset changed during training')
    selected, scores = select_checkpoint(run_dir, milestones)
    frozen = suite/'selected_checkpoint.pt'
    shutil.copyfile(selected['checkpoint'], frozen)
    write_json(suite/'selection.json', dict(selected=selected, candidates=scores,
        selected_checkpoint_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest()))
    print(f'Selected episode {selected["episode"]} using validation only. Starting test.', flush=True)
    summary = evaluate_test(frozen, splits['test'], suite, torch.device('mps'))
    (suite/'COMPLETE').write_text('Training, validation selection and frozen test completed. env_6 excluded.\n')
    print(f'Test: {summary["mean_final_cells"]:.2f} mean cells across 20 landscapes. Outputs: {suite}', flush=True)
    return suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--seed', type=int, default=40042)
    args = parser.parse_args()
    main(args.checkpoint, args.seed)
