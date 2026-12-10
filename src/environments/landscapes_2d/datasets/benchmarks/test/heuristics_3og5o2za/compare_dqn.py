"""Verify the test benchmark and compare saved seed-40042 DQN scores; no new simulations."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from environments.landscapes_2d.samples import ROOT as ENV_ROOT, load_split
from environments.landscapes_2d.heuristics import METHODS
from environments.landscapes_2d.env_6.benchmark import write_csv
from model.old_artifacts.mixed_landscapes import PROJECT

ROOT = Path(__file__).resolve().parent
DQN = PROJECT/'runs/mixed_landscapes/seed40042_cyyxqyf_'


def read(path):
    with path.open() as handle:return list(csv.DictReader(handle))


def align(rows, seeds):
    by_seed={int(r['seed']):int(r['final_cells']) for r in rows}
    assert len(rows)==len(by_seed)==len(seeds) and set(by_seed)==set(seeds)
    values=np.array([by_seed[s] for s in seeds])
    assert ((values>=0)&(values<=64)).all()
    return values


def main():
    assert (ROOT/'COMPLETE').exists() and (DQN/'COMPLETE').exists()
    plan=json.loads((ROOT/'plan.json').read_text())
    dplan=json.loads((DQN/'plan.json').read_text())
    config=json.loads((DQN/'training/config.json').read_text())
    records=load_split('test')
    assert plan['split']=='test' and plan['instances']==records==dplan['splits']['test']
    assert plan['dataset_sha256']==dplan['dataset_sha256']
    assert plan['runs_per_instance']==dplan['test_runs_per_landscape']==20
    for name,digest in plan['source_sha256'].items():
        assert hashlib.sha256((ENV_ROOT/name).read_bytes()).hexdigest()==digest,name
    for name in ('samples.py','env_1/dynamics.py','env_1/landscapes.py'):
        assert plan['source_sha256'][name]==config['source_sha256']['environments/landscapes_2d/'+name]
    for key,value in plan['simulation'].items():
        if key!='initial_position':assert config[key]==value,(key,value)
    summary=json.loads((DQN/'test_summary.json').read_text())
    assert hashlib.sha256((DQN/'selected_checkpoint.pt').read_bytes()).hexdigest()==summary['checkpoint_sha256']
    dqn=read(DQN/'test.csv');assert len(dqn)==400
    paired=[];instance_rows=[];paths=[DQN/'test.csv',DQN/'test_summary.json',ROOT/'plan.json',Path(__file__)]
    for record in records:
        seeds=[record['campaign_seed_base']+10*i for i in range(20)]
        a=align([r for r in dqn if r['landscape']==record['id']],seeds)
        path=ROOT/record['id']/'scores.csv';paths.append(path)
        baseline=read(path);assert len(baseline)==100
        with np.load(ROOT/record['id']/'visit_counts.npz') as archive:
            assert archive['methods'].tolist()==list(METHODS)
            assert archive['counts'].shape==(5,20,8,8)
            assert (archive['counts'].sum(axis=(2,3))==100001).all()
            for j,method in enumerate(METHODS):
                rows=[r for r in baseline if r['method']==method]
                b=align(rows,seeds)
                np.testing.assert_array_equal(np.count_nonzero(archive['counts'][j],axis=(1,2)),b)
                for row in rows:
                    c=[int(row[f'cells_at_{s}']) for s in range(10000,100001,10000)]
                    assert all(x<=y for x,y in zip(c,c[1:])) and c[-1]==int(row['final_cells'])
                    assert int(row['simulation_steps'])==100000
                for seed,x,y in zip(seeds,a,b):
                    paired.append(dict(landscape=record['id'],family=record['family'],method=method,
                                       seed=seed,dqn_cells=int(x),baseline_cells=int(y),difference=int(x-y)))
                instance_rows.append(dict(landscape=record['id'],family=record['family'],method=method,
                    dqn_mean=float(a.mean()),baseline_mean=float(b.mean()),gain=float((a-b).mean())))
    results=[]
    for family in ['all']+sorted({r['family'] for r in records}):
        for method in METHODS:
            rows=[r for r in instance_rows if r['method']==method and (family=='all' or r['family']==family)]
            gains=np.array([r['gain'] for r in rows])
            results.append(dict(family=family,method=method,n_landscapes=len(rows),
                dqn_mean=float(np.mean([r['dqn_mean'] for r in rows])),
                baseline_mean=float(np.mean([r['baseline_mean'] for r in rows])),
                gain=float(gains.mean()),wins=int((gains>0).sum()),ties=int((gains==0).sum()),losses=int((gains<0).sum())))
    write_csv(ROOT/'dqn_paired_campaigns.csv',paired)
    write_csv(ROOT/'dqn_landscape_comparison.csv',instance_rows)
    write_csv(ROOT/'dqn_comparison.csv',results)
    (ROOT/'verification.json').write_text(json.dumps(dict(passed=True,heuristic_campaigns=2000,dqn_campaigns=400,
        checks=['20 landscapes and matched seeds','fixed budgets','physics source hashes','checkpoint identity','archives and progression'],
        input_sha256={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+'\n')
    lines=['# Test-split heuristic comparison','',
        'One frozen seed-40042 DQN; 20 ordinary test landscapes, 20 matched seeds each, 100,000 steps per campaign. Equal landscape weighting. This is descriptive; no significance tests are claimed here. Family rows in dqn_comparison.csv contain five landscapes each.', '',
        '| Baseline | Baseline mean | DQN mean | DQN gain | Landscape wins/ties/losses |','|---|---:|---:|---:|---|']
    for r in results[:5]:
        lines.append(f'| {r["method"]} | {r["baseline_mean"]:.3f} | {r["dqn_mean"]:.3f} | {r["gain"]:+.3f} | {r["wins"]}/{r["ties"]}/{r["losses"]} |')
        print(r)
    lines += ['', '## Family breakdown', '', 'Each family contains five test landscapes. Strongest means the highest observed heuristic mean; this is descriptive, not a selection rule for training.', '', '| Family | DQN | Strongest heuristic | Heuristic mean | DQN gain |', '|---|---:|---|---:|---:|']
    for family in sorted({r['family'] for r in records}):
        best = max((r for r in results if r['family']==family), key=lambda r:r['baseline_mean'])
        lines.append(f'| {family} | {best["dqn_mean"]:.3f} | {best["method"]} | {best["baseline_mean"]:.3f} | {best["gain"]:+.3f} |')
    lines+=['','The additional training seeds are pending MPS execution. Do not tune the fixed replication protocol from this comparison.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
