import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from environments.landscapes_2d.samples import load_split
from model.old_artifacts.model import DQN
from model.old_artifacts import training, mixed_landscapes as mixed


def cheap_episode(model, device, seed, epsilon=0.0, *, dynamics=None, timings=None):
    state = torch.zeros(1, 257, device=device)
    state[:, 64] = 1
    transitions = [(state.clone(), 0, 0, state.clone(), i == 8) for i in range(9)]
    return transitions, [1]*10, [np.zeros((10001, 2))]*10


class MixedLandscapesTest(unittest.TestCase):
    def test_schedule_balances_instances_and_uses_fresh_seeds(self):
        records = load_split('train')
        schedule = training.landscape_schedule(records, 1260, 40042)
        self.assertEqual(schedule, training.landscape_schedule(records, 1260, 40042))
        for start in range(0, 1260, 60):
            self.assertEqual({r['id'] for r,seed in schedule[start:start+60]}, {r['id'] for r in records})
        self.assertEqual(len({s for r,s in schedule}), 1260)
        for record in records:
            seeds = [s for r,s in schedule if r['id']==record['id']]
            self.assertEqual(seeds, [record['campaign_seed_base']+10*i for i in range(21)])
        with self.assertRaises(ValueError):
            training.landscape_schedule(records, 60001, 42)

    def test_existing_loop_loads_weights_and_separates_evaluation(self):
        torch.set_num_threads(1)
        train_records, val_records = load_split('train')[:2], load_split('validation')[:2]
        kwargs = dict(n_observations=257, n_actions=64, hidden_size=128)
        initial = DQN(**kwargs)
        first_weights = []
        calls = []

        def rollout(model, device, seed, epsilon=0.0, *, dynamics=None, timings=None):
            if not first_weights:
                first_weights.extend(p.detach().clone() for p in model.parameters())
            calls.append((dynamics.id, seed, epsilon))
            return cheap_episode(model, device, seed, epsilon, dynamics=dynamics, timings=timings)

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)/'parent.pt'
            torch.save(dict(model_kwargs=kwargs, model_state_dict=initial.state_dict()), parent)
            with patch.object(training, 'run_episode', side_effect=rollout):
                directory = training.train(num_episodes=18, warmup_episodes=16, balanced_replay=True,
                    validation_episodes=(17,), validation_runs=2, initial_checkpoint=parent,
                    training_landscapes=train_records, validation_landscapes=val_records,
                    output_root=tmp, device='cpu')
            for actual, expected in zip(first_weights, initial.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            training_ids = {r['id'] for r in train_records}
            validation_ids = {r['id'] for r in val_records}
            self.assertEqual(sum(name in training_ids for name,s,e in calls), 18)
            self.assertEqual(sum(name in validation_ids for name,s,e in calls), 12)
            self.assertTrue(all(e==0 for name,s,e in calls if name in validation_ids))
            self.assertEqual({name for name,s,e in calls}, training_ids|validation_ids)
            saved = torch.load(directory/'checkpoint.pt', weights_only=True)
            self.assertEqual(saved['optimizer_updates'], 2)
            self.assertTrue(any(not torch.equal(value,initial.state_dict()[key])
                                for key,value in saved['model_state_dict'].items()))
            with (directory/'validation_after.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(r['seed']) for r in rows],
                [r['campaign_seed_base']+10*i for r in val_records for i in range(2)])
            selected, _ = mixed.select_checkpoint(directory, (17,))
            self.assertEqual(selected['episode'], 0)  # Equal coverage retains starting weights.
            self.assertEqual((directory/'initial_checkpoint.pt').read_bytes(), parent.read_bytes())
        with self.assertRaisesRegex(ValueError, 'overlap'):
            training.train(training_landscapes=train_records, validation_landscapes=train_records)

    def test_selection_uses_validation_and_mean_per_landscape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'episode_17').mkdir()
            (root/'config.json').write_text(json.dumps(dict(num_episodes=18)))
            for path, values in [(root/'validation_before.csv', [10,10]),
                                 (root/'episode_17/validation.csv', [18,22]),
                                 (root/'validation_after.csv', [15,15])]:
                with path.open('w', newline='') as handle:
                    writer=csv.writer(handle);writer.writerow(['landscape','family','final_cells'])
                    writer.writerows([(str(i),'double_well',v) for i,v in enumerate(values)])
            (root/'test.csv').write_text('This must never be read for selection')
            selected, scores = mixed.select_checkpoint(root, (17,))
            self.assertEqual(selected['episode'], 17)
            self.assertEqual(selected['validation_mean_cells'], 20)
            self.assertEqual(len(scores), 3)

    def test_dataset_and_gpu_guard(self):
        splits, digest = mixed.load_dataset()
        self.assertEqual([len(v) for v in splits.values()], [60,20,20])
        self.assertEqual(len(digest), 64)
        with patch.object(torch.backends.mps, 'is_available', return_value=False), \
                patch.object(mixed, 'train') as train, self.assertRaises(SystemExit):
            mixed.main()
        train.assert_not_called()

    def test_frozen_test_saves_only_requested_test_instances(self):
        kwargs = dict(n_observations=257, n_actions=64, hidden_size=128)
        model = DQN(**kwargs)
        config = dict(total_budget=100000, segment_steps=10000, grid_size=8,
                      bounds=[-2.0, 2.0], dt=0.0005, temperature=0.2, mobility=1.0, gamma=1.0)
        records = load_split('test')[:2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkpoint = root/'selected_checkpoint.pt'
            torch.save(dict(model_kwargs=kwargs, model_state_dict=model.state_dict(),
                            training_config=config), checkpoint)
            original = checkpoint.read_bytes()
            with patch.object(training, 'run_episode', side_effect=cheap_episode) as episode:
                summary = mixed.evaluate_test(checkpoint, records, root, torch.device('cpu'), num_runs=2)
            self.assertEqual(episode.call_count, 4)
            self.assertTrue(all(c.kwargs['epsilon']==0 for c in episode.call_args_list))
            self.assertEqual(summary['mean_final_cells'], 1)
            self.assertEqual(checkpoint.read_bytes(), original)
            with (root/'test.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({r['landscape'] for r in rows}, {r['id'] for r in records})
            with (root/'test_q.csv').open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 36)


if __name__ == '__main__':
    unittest.main()
