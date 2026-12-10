import hashlib
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch
import numpy as np

from environments.landscapes_2d.samples import ROOT, FAMILIES, Landscape, load_split, load_holdout
from environments.landscapes_2d.generate_samples import generate, normalized_parameters, MIN_PARAMETER_DISTANCE
from environments.landscapes_2d.heuristics import select_position, run_campaign
from environments.landscapes_2d.env_1 import dynamics as original


class SampleTest(unittest.TestCase):
    def test_frozen_generation_and_split_isolation(self):
        generated,held=generate()
        self.assertEqual(generated,json.loads((ROOT/'datasets/splits_v1.json').read_text()))
        self.assertEqual(held,json.loads((ROOT/'env_6_holdout/instances.json').read_text()))
        checks=json.loads((ROOT/'datasets/checksums_v1.json').read_text())
        for name,digest in checks.items():
            self.assertEqual(hashlib.sha256((ROOT/name.replace('env_6/', 'env_6_holdout/')).read_bytes()).hexdigest(),digest)
        all_records=[]
        for split,count in [('train',60),('validation',20),('test',20)]:
            records=load_split(split)
            self.assertEqual(len(records),count)
            for family in FAMILIES:
                self.assertEqual(sum(r['family']==family for r in records),count//4)
            all_records.extend(records)
        self.assertEqual(len(load_holdout()),20)
        self.assertFalse(any(r['family']=='curved_channel' for r in all_records))
        all_records+=load_holdout()
        self.assertEqual(len({r['id'] for r in all_records}),120)
        starts=sorted(r['campaign_seed_base'] for r in all_records)
        self.assertTrue(all(b-a>=10000 for a,b in zip(starts,starts[1:])))
        for family in (*FAMILIES,'curved_channel'):
            vectors=np.array([normalized_parameters(r['parameters'],family) for r in all_records if r['family']==family])
            for i,vector in enumerate(vectors):
                for other in vectors[i+1:]:
                    self.assertGreaterEqual(np.linalg.norm(vector-other),MIN_PARAMETER_DISTANCE)
        with self.assertRaises(ValueError): load_split('holdout')

    def test_all_gradients_grids_and_stable_trajectories(self):
        records=sum([load_split(s) for s in ('train','validation','test')],[])+load_holdout()
        for record in records:
            env=Landscape(record)
            with self.subTest(instance=env.id):
                for point in (np.array([.7,.4]),np.array([-1.3,-.9]),np.array([1.8,-1.7])):
                    numerical=np.array([(env.energy(point+d)-env.energy(point-d))/2e-6 for d in np.eye(2)*1e-6])
                    np.testing.assert_allclose(env.gradient(point),numerical,rtol=1e-5,atol=1e-7)
                grid=np.meshgrid(np.linspace(-2,2,10),np.linspace(-2,2,10))
                self.assertEqual(env.energy(grid).shape,(10,10))
                self.assertEqual(env.gradient(grid).shape,(2,10,10))
                trajectory=env.gen_traj(0,0,1,.0005,.2,1000,record['campaign_seed_base'])
                self.assertTrue(np.isfinite(trajectory).all())
                self.assertTrue(((trajectory>=-2)&(trajectory<=2)).all())
                counts,_=env.count_visits(trajectory)
                self.assertEqual(counts.sum(),1001)

    def test_identity_parameters_preserve_original_trajectory(self):
        record=dict(id='identity',family='double_well',parameters=dict(barrier=1.,stiffness=.5,spacing=1.,
             angle=0.,center_x=0.,center_y=0.,tilt=0.,coupling=0.,curvature=0.))
        env=Landscape(record)
        np.testing.assert_array_equal(env.gen_traj(0,0,1,.0005,.2,1000,42),original.gen_traj(0,0,1,.0005,.2,1000,42))

    def test_frontier_and_occupied_selection(self):
        counts=np.ones((8,8),dtype=int)
        counts[4,4]=0
        positions=np.stack(np.meshgrid(np.arange(8),np.arange(8)),axis=-1).astype(float)
        for seed in range(20):
            col,row=select_position(counts,positions,'frontier',random.Random(seed)).astype(int)
            self.assertEqual(abs(row-4)+abs(col-4),1)
        counts[:]=0;counts[2,3]=1
        for method in ('random_restart','least_visited','inverse_count','frontier'):
            np.testing.assert_array_equal(select_position(counts,positions,method,random.Random(1)),positions[2,3])
        with self.assertRaises(ValueError): select_position(np.zeros((8,8)),positions,'frontier',random.Random(1))

    def test_baselines_match_notebook_selectors_and_accounting(self):
        # Tiny deterministic movement keeps the full step budget but isolates archive/selection behavior.
        trajectory=np.tile([.7,.4],(100001,1));trajectory[0]=[0,0]
        with patch.object(original,'gen_traj',side_effect=lambda *a,**k: trajectory[:k['n_steps']+1].copy()):
            for method in ('continuous','random_restart','least_visited','inverse_count','frontier'):
                counts,_,segments,coverage=run_campaign(original,method,42)
                self.assertEqual(counts.sum(),100001)
                self.assertEqual(sum(len(s)-1 for s in segments),100000)
                self.assertEqual(coverage,[2]*10)
        counts=np.arange(64).reshape(8,8)
        positions=np.arange(128).reshape(8,8,2)
        occupied=np.argwhere(counts>0)
        for seed in range(20):
            expected_rng=random.Random(seed)
            expected=occupied[expected_rng.randint(0,len(occupied)-1)]
            np.testing.assert_array_equal(select_position(counts,positions,'random_restart',random.Random(seed)),positions[tuple(expected)])
            weights=1/counts[occupied[:,0],occupied[:,1]];weights/=weights.sum()
            expected=occupied[random.Random(seed).choices(range(len(occupied)),weights=weights,k=1)[0]]
            np.testing.assert_array_equal(select_position(counts,positions,'inverse_count',random.Random(seed)),positions[tuple(expected)])


if __name__=='__main__':
    unittest.main()
