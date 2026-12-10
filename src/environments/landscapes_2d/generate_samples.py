"""Generate v1 once: 60/20/20 familiar-family instances and a separate family holdout."""
import json
import hashlib
import numpy as np
from .samples import ROOT, FAMILIES, PARAMETER_RANGES, SIMULATION, Landscape

GENERATION_SEED = 20261209
MIN_PARAMETER_DISTANCE = 0.45


def normalized_parameters(parameters, family):
    values = [(parameters[key]-lo)/(hi-lo) for key,(lo,hi) in PARAMETER_RANGES.items()]
    extra = {'asymmetric_double_well': ('tilt', 0.9),
             'unequal_barrier_four_well': ('coupling', 0.5), 'curved_channel': ('curvature', 1.6)}
    if family in extra:
        key, width = extra[family]
        values.append(parameters[key]/width)
    return np.array(values)


def sample_family(rng, family, count):
    records, vectors = [], []
    for attempt in range(100000):
        p = {key:float(rng.uniform(lo,hi)) for key,(lo,hi) in PARAMETER_RANGES.items()}
        p.update(tilt=0.0, coupling=0.0, curvature=0.0)
        if family == 'asymmetric_double_well':
            p['tilt'] = float(rng.choice([-1,1])*rng.uniform(0.15,0.45))
        if family == 'unequal_barrier_four_well':
            p['coupling'] = float(rng.choice([-1,1])*rng.uniform(0.10,0.25))
        if family == 'curved_channel':
            p['curvature'] = float(rng.choice([-1,1])*rng.uniform(0.40,0.80))
        vector = normalized_parameters(p, family)
        if any(np.linalg.norm(vector-other) < MIN_PARAMETER_DISTANCE for other in vectors):
            continue
        record = dict(id=f'{family}_{len(records):03d}', family=family, parameters=p)
        Landscape(record)
        records.append(record)
        vectors.append(vector)
        if len(records) == count:
            return records
    raise RuntimeError('Could not sample the requested separated instances')


def generate():
    rng = np.random.default_rng(GENERATION_SEED)
    splits = {key:[] for key in ('train','validation','test')}
    for family in FAMILIES:
        records = sample_family(rng, family, 25)
        rng.shuffle(records)
        for split,selected in zip(splits, (records[:15],records[15:20],records[20:])):
            splits[split].extend(selected)
    for split,offset in [('train',10000000),('validation',20000000),('test',30000000)]:
        for i,record in enumerate(splits[split]):
            record['campaign_seed_base'] = offset+10000*i
    holdout = sample_family(np.random.default_rng(GENERATION_SEED+1), 'curved_channel', 20)
    for i,record in enumerate(holdout):
        record['campaign_seed_base'] = 40000000+10000*i
    metadata = dict(version=1, generation_seed=GENERATION_SEED, simulation=SIMULATION,
        family_counts_per_split=dict(train=15,validation=5,test=5),
        parameter_ranges={key:list(value) for key,value in PARAMETER_RANGES.items()},
        tilt_magnitude=[0.15,0.45], coupling_magnitude=[0.10,0.25],
        minimum_normalized_parameter_distance=MIN_PARAMETER_DISTANCE,
        separation_note='Within-family Euclidean distance in range-normalized parameter space; no cloned instances. This does not guarantee geometric or dynamical independence.',
        seed_rule='campaign_seed_base + 10*run; segment seeds +0 through +9; reserve at most 1000 campaigns per instance',
        selection_seed_rule='campaign seed + 81, Python random.Random independent of dynamics RNG',
        split_rule='15/5/5 per familiar family, assigned before simulation; no score-based acceptance',
        archive='First observed representative per cell; exclude repeated restart position',
        test_rule='Do not use test or env_6 outcomes for tuning or checkpoint selection')
    data = dict(metadata=metadata, **splits)
    held = dict(version=1, generation_seed=GENERATION_SEED+1, family='curved_channel',
        curvature_magnitude=[0.40,0.80], simulation=SIMULATION, evaluation_runs_per_instance=20,
        methods=['continuous','random_restart','least_visited','inverse_count','frontier'],
        role='Family-level holdout; excluded from training, validation and within-family test', instances=holdout)
    return data, held


def main():
    data, held = generate()
    paths = [ROOT/'datasets/splits_v1.json', ROOT/'env_6_holdout/instances.json']
    if any(p.exists() for p in paths):
        raise FileExistsError('Frozen v1 files already exist. Create a new dataset version rather than overwriting them.')
    hashes = {}
    for path,value in zip(paths,(data,held)):
        path.parent.mkdir(parents=True,exist_ok=True)
        content = (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
        with path.open('xb') as handle:
            handle.write(content)
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
    (ROOT/'datasets/checksums_v1.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('Frozen: 60 train, 20 validation, 20 test, and 20 separate curved-channel holdouts')


if __name__ == '__main__':
    main()
