"""Evaluate a frozen checkpoint on env_6 using MPS; no training or checkpoint selection."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp

import torch

from environments.landscapes_2d.samples import ROOT, SIMULATION, load_holdout
from model.old_artifacts.evaluate_landscapes import load_model, write_json
from model.old_artifacts.mixed_landscapes import PROJECT, evaluate_test


def latest_selected_checkpoint(root):
    candidates = [p for p in Path(root).glob('seed*/selected_checkpoint.pt')
                  if (p.parent/'COMPLETE').exists()]
    if not candidates:
        raise FileNotFoundError('No completed mixed-landscape run found; finish training or pass --checkpoint PATH')
    path = max(candidates, key=lambda p:p.stat().st_mtime_ns)
    selection = json.loads((path.parent/'selection.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection['selected_checkpoint_sha256']:
        raise ValueError('Selected checkpoint differs from the recorded validation selection')
    return path


def main(checkpoint=None):
    if not torch.backends.mps.is_available():
        raise SystemExit('MPS is unavailable. Run from Terminal on your Mac; no CPU evaluation started.')
    torch.set_num_threads(1)
    checkpoint = (Path(checkpoint) if checkpoint else
                  latest_selected_checkpoint(PROJECT/'runs/mixed_landscapes')).resolve()
    _, saved = load_model(checkpoint)
    holdout_path = ROOT/'env_6_holdout/instances.json'
    digest = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    expected = json.loads((ROOT/'datasets/checksums_v1.json').read_text())['env_6/instances.json']
    if digest != expected:
        raise ValueError('Frozen env_6 manifest changed')
    records = load_holdout()
    runs = json.loads(holdout_path.read_text())['evaluation_runs_per_instance']
    output = PROJECT/'runs/env_6_holdout'
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='mps_', dir=output))
    frozen = directory/'checkpoint.pt'
    shutil.copyfile(checkpoint, frozen)
    write_json(directory/'plan.json', dict(checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
        checkpoint_episode=saved['episode'], training_seed=saved['seed'],
        holdout_sha256=digest, instances=records, runs_per_instance=runs,
        simulation=SIMULATION, epsilon=0.0, device='mps', training_performed=False,
        seed_rule='campaign_seed_base + 10*run; segment offsets 0 through 9; selection seed +81',
        failed_campaigns='Stop and retain partial files; no replacement or omitted seeds'))
    print(f'Frozen checkpoint: {checkpoint}\nHoldout outputs: {directory}', flush=True)
    summary = evaluate_test(frozen, records, directory, torch.device('mps'), num_runs=runs)
    (directory/'COMPLETE').write_text('Frozen env_6 evaluation completed; no weight updates.\n')
    print(f'env_6: {summary["mean_final_cells"]:.2f} mean cells across {len(records)} landscapes.', flush=True)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Default: validation-selected checkpoint from latest completed mixed run')
    main(parser.parse_args().checkpoint)
