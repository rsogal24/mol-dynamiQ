"""Frozen-family heuristic benchmark. Does not load or evaluate a learned policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
import traceback
import numpy as np
from environments.landscapes_2d.samples import ROOT as ENV_ROOT, Landscape, load_holdout, load_split, SIMULATION
from environments.landscapes_2d.heuristics import METHODS, run_campaign

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with Path(path).open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_instance(record, runs, directory):
    directory = Path(directory)/record['id']
    directory.mkdir()
    environment = Landscape(record)
    all_counts = []
    summaries = []
    columns = ['instance','family','method','seed','selection_seed','simulation_steps','final_cells',
               'campaign_wall_seconds','simulation_seconds','selection_seconds'] + [f'cells_at_{i}' for i in range(10000,100001,10000)]
    with (directory/'scores.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        for method in METHODS:
            scores,method_counts = [],[]
            for run in range(runs):
                seed = record['campaign_seed_base']+10*run
                timing = dict(simulation_seconds=0.0,selection_seconds=0.0)
                started = perf_counter()
                counts,_,_,coverage = run_campaign(environment,method,seed,timings=timing)
                writer.writerow(dict(instance=record['id'],family=record['family'],method=method,
                    seed=seed,selection_seed=seed+81 if method!='continuous' else '',
                    simulation_steps=100000,final_cells=coverage[-1],campaign_wall_seconds=perf_counter()-started,
                    **timing,**{f'cells_at_{(i+1)*10000}':c for i,c in enumerate(coverage)}))
                handle.flush()
                scores.append(coverage[-1]);method_counts.append(counts)
            all_counts.append(method_counts)
            summaries.append(dict(instance=record['id'],method=method,n_runs=runs,
                mean_final_cells=float(np.mean(scores)),sd_final_cells=float(np.std(scores,ddof=1)) if runs>1 else None))
            print(f'{record["id"]}: {method} completed ({runs} seeds)',flush=True)
    np.savez_compressed(directory/'visit_counts.npz',methods=np.array(METHODS),counts=np.array(all_counts))
    write_csv(directory/'summary.csv',summaries)
    (directory/'status.json').write_text(json.dumps(dict(complete=True,pid=os.getpid(),campaigns=runs*len(METHODS)),indent=2)+'\n')
    return summaries


def run_benchmark(workers=4, runs_per_instance=20, instance_ids=None, output_root=None, *, split='holdout'):
    if workers<1 or not 1<=runs_per_instance<=1000:
        raise ValueError('Require positive workers and 1–1000 campaigns per instance')
    if split not in ('holdout', 'test'):
        raise ValueError('Choose holdout or test')
    manifest = ROOT/'instances.json' if split=='holdout' else ENV_ROOT/'datasets/splits_v1.json'
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    checksums = json.loads((ENV_ROOT/'datasets/checksums_v1.json').read_text())
    if digest != checksums[str(manifest.relative_to(ENV_ROOT))]:
        raise ValueError('Frozen landscape manifest changed')
    records = load_holdout() if split=='holdout' else load_split('test')
    if instance_ids is not None:
        if len(set(instance_ids))!=len(instance_ids) or not set(instance_ids)<={r['id'] for r in records}:
            raise ValueError('Unknown or duplicate instance ID')
        records=[r for r in records if r['id'] in instance_ids]
    if not records:
        raise ValueError('No holdout instances selected')
    output_root=Path(output_root or (ROOT/'benchmarks' if split=='holdout' else ENV_ROOT/'datasets/benchmarks/test'))
    output_root.mkdir(parents=True,exist_ok=True)
    suite=Path(mkdtemp(prefix='heuristics_',dir=output_root)).resolve()
    sources=[ENV_ROOT/'samples.py',ENV_ROOT/'heuristics.py',ENV_ROOT/'env_1/dynamics.py',
             ENV_ROOT/'env_1/landscapes.py',Path(__file__)]
    plan=dict(split=split,instances=records,methods=list(METHODS),runs_per_instance=runs_per_instance,
        simulation=SIMULATION,workers=min(workers,len(records)),selection_seed_rule='campaign seed + 81',
        seed_rule='instance campaign_seed_base + 10*run; segment seeds +0 through +9',
        dataset_sha256=digest,holdout_sha256=digest if split=='holdout' else None,
        checkpoint=None,training_performed=False,role=f'{split} benchmark; do not tune training from these results',
        failed_campaigns='Retain partial files, mark incomplete, raise an error; no dropped or replacement seeds',
        source_sha256={str(p.relative_to(ENV_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (suite/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(f'Heuristic outputs: {suite}',flush=True)
    started=perf_counter(); outcomes={}; summaries=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(records)),mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(evaluate_instance,r,runs_per_instance,str(suite)):r['id'] for r in records}
        for job in as_completed(jobs):
            name=jobs[job]
            try:
                summaries.extend(job.result())
                outcomes[name]='complete'
            except Exception:
                outcomes[name]='failed'
                (suite/f'{name}_error.log').write_text(traceback.format_exc())
            (suite/'execution_status.json').write_text(json.dumps(outcomes,indent=2)+'\n')
            print(f'{name}: {outcomes[name]} ({len(outcomes)}/{len(records)} instances)',flush=True)
    complete=all(v=='complete' for v in outcomes.values())
    (suite/'timing.json').write_text(json.dumps(dict(wall_seconds=perf_counter()-started,complete=complete),indent=2)+'\n')
    if not complete:
        raise RuntimeError(f'Incomplete benchmark; inspect error logs under {suite}')
    summaries.sort(key=lambda r:(r['instance'],METHODS.index(r['method'])))
    write_csv(suite/'instance_summary.csv',summaries)
    family=[]
    for method in METHODS:
        values=[r['mean_final_cells'] for r in summaries if r['method']==method]
        family.append(dict(method=method,n_instances=len(values),runs_per_instance=runs_per_instance,
            mean_final_cells=float(np.mean(values)),sd_across_instance_means=float(np.std(values,ddof=1)) if len(values)>1 else None))
    write_csv(suite/'family_summary.csv',family)
    (suite/'COMPLETE').write_text('All configured campaigns completed; no failures omitted.\n')
    print(f'Completed benchmark: {suite}',flush=True)
    return suite


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--runs-per-instance',type=int,default=20)
    parser.add_argument('--instances',nargs='+')
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--split',choices=['holdout','test'],default='holdout')
    args=parser.parse_args()
    run_benchmark(args.workers,args.runs_per_instance,args.instances,args.output_root,split=args.split)
