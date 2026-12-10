"""Repeat the frozen mixed-landscape protocol on MPS using the two earlier training seeds."""
import hashlib
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import torch
import numpy as np

from model.old_artifacts.evaluate_landscapes import load_model, write_json
from model.old_artifacts.mixed_landscapes import PROJECT, load_dataset, main as train_mixed
from model.old_artifacts.evaluate_holdout import main as evaluate_holdout

REFERENCE = PROJECT/'runs/mixed_landscapes/seed40042_cyyxqyf_'
REFERENCE_HOLDOUT = PROJECT/'runs/env_6_holdout/mps_tgz4o3te'
PARENTS = {
    42: PROJECT/'runs/mps_long_training/dqn_seed42_2rruonxi/checkpoint.pt',
    20042: PROJECT/'runs/mps_long_training/dqn_seed20042_x1om0h30/checkpoint.pt',
}


def check_protocol():
    config = json.loads((REFERENCE/'training/config.json').read_text())
    if not (REFERENCE/'COMPLETE').exists() or load_dataset()[1] != json.loads((REFERENCE/'plan.json').read_text())['dataset_sha256']:
        raise ValueError('Reference run or frozen dataset is incomplete or changed')
    sources = ['model/training.py', 'model/model.py', 'model/data_prep.py',
               'model/mixed_landscapes.py', 'environments/landscapes_2d/samples.py',
               'environments/landscapes_2d/env_1/dynamics.py',
               'environments/landscapes_2d/env_1/landscapes.py']
    archive = Path(__file__).parent
    migration = json.loads((archive/'migration.json').read_text())['files']
    for name in sources:
        if name.startswith('model/'):
            entry = migration[name]
            if hashlib.sha256((archive/Path(name).name).read_bytes()).hexdigest() != entry['archived_sha256']:
                raise ValueError(f'Archived {name} changed since migration')
            digest = entry['original_sha256']
        else:
            digest = hashlib.sha256((PROJECT/'src'/name).read_bytes()).hexdigest()
        if digest != config['source_sha256'][name]:
            raise ValueError(f'{name} changed since seed 40042; restore the frozen protocol before replication')
    for seed,path in PARENTS.items():
        _, saved = load_model(path)
        if saved['seed'] != seed or saved['episode'] != 1016 or saved['model_kwargs'] != config['model_kwargs']:
            raise ValueError(f'Unexpected starting checkpoint for seed {seed}')
    if (not (REFERENCE_HOLDOUT/'COMPLETE').exists()
            or hashlib.sha256((REFERENCE/'selected_checkpoint.pt').read_bytes()).hexdigest()
            != json.loads((REFERENCE_HOLDOUT/'plan.json').read_text())['checkpoint_sha256']):
        raise ValueError('Reference holdout does not match the selected reference checkpoint')
    return config


def summarize(results, directory):
    rows = [dict(seed=int(seed), test_mean_cells=r['test']['mean_final_cells'],
                 holdout_mean_cells=r['holdout']['mean_final_cells']) for seed,r in results.items()]
    with (directory/'summary.csv').open('w', newline='') as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(directory/'aggregate.json', {split:dict(
        mean_across_models=float(np.mean([r[f'{split}_mean_cells'] for r in rows])),
        sd_across_models=float(np.std([r[f'{split}_mean_cells'] for r in rows], ddof=1)),
        n_models=len(rows)) for split in ('test','holdout')})


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit('MPS is unavailable. Run in Terminal on your Mac; no CPU training started.')
    config = check_protocol()
    root = PROJECT/'runs/mixed_replication'
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='seeds42_20042_', dir=root))
    write_json(directory/'plan.json', dict(reference_run=str(REFERENCE),
        seeds=list(PARENTS), reference_training_config=config,
        parent_checkpoints={str(s):dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for s,p in PARENTS.items()},
        rule='Reuse the frozen training and validation-selection protocol; report every replicate, not only the best',
        inference_note='Shared landscapes and evaluation seeds across models; do not treat them as independent extra landscapes'))
    results = {'40042':dict(training_run=str(REFERENCE),holdout_run=str(REFERENCE_HOLDOUT),
        test=json.loads((REFERENCE/'test_summary.json').read_text()),
        holdout=json.loads((REFERENCE_HOLDOUT/'test_summary.json').read_text()))}
    print(f'Replication outputs: {directory}', flush=True)
    for seed,checkpoint in PARENTS.items():
        print(f'Starting training replicate {seed}', flush=True)
        trained = train_mixed(checkpoint=checkpoint, seed=seed)
        results[str(seed)] = dict(training_run=str(trained))
        write_json(directory/'runs.json', results)
        held = evaluate_holdout(checkpoint=trained/'selected_checkpoint.pt')
        results[str(seed)].update(holdout_run=str(held),
            test=json.loads((trained/'test_summary.json').read_text()),
            holdout=json.loads((held/'test_summary.json').read_text()))
        write_json(directory/'runs.json', results)
    summarize(results, directory)
    (directory/'COMPLETE').write_text('Both training replicates, selected-model tests and holdout evaluations completed.\n')
    print(f'Completed both replicates: {directory}', flush=True)
    return directory


if __name__ == '__main__':
    main()
