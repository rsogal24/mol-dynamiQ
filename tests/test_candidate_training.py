import csv
from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from model import training
from model.model import CandidateDQN, CandidateState, Transition


def state(values, budget=.5):
    features = torch.zeros(len(values), 6)
    features[:, :2] = torch.tensor(values, dtype=torch.float32)
    return CandidateState(features, budget, 64, tuple((0, i) for i in range(len(values))))


class ColumnQ(nn.Module):
    def __init__(self, column):
        super().__init__()
        self.column = column
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, features, occupied_fraction, budget_fraction):
        return features[:, self.column] * self.weight


def cheap_episode(model, device, seed, epsilon=0, **kwargs):
    transitions = []
    for i in range(9):
        old = state([(1, 2)] * (i + 1), (9-i)/10)
        new = state([(1, 2)] * (i + 2), (8-i)/10)
        transitions.append(Transition(old, 0, 1, new, i == 8))
    return transitions, list(range(1, 11)), [np.zeros((100001, 2))]


class CandidateTrainingTest(unittest.TestCase):
    def test_candidate_index_maps_to_its_saved_cell(self):
        counts = np.zeros((8, 8), dtype=int)
        positions = np.zeros((8, 8, 2))
        counts[2, 7], counts[5, 1] = 3, 20
        positions[2, 7], positions[5, 1] = [1.7, -.7], [-1.3, .7]
        position, action, saved = training.generate_dqn_pos(ColumnQ(0), 'cpu', .9, counts, positions)
        self.assertEqual(action, 1)
        self.assertEqual(saved.cells[action], (5, 1))
        np.testing.assert_array_equal(position, [-1.3, .7])
        snapshot = saved.features.clone()
        counts[0, 0] = 100
        training.build_candidate_state(counts, positions, .8)
        torch.testing.assert_close(saved.features, snapshot)
        self.assertEqual(saved.cells, ((2, 7), (5, 1)))
        self.assertEqual(saved.features.device.type, 'cpu')
        for seed in range(10):
            import random
            _, index, observed = training.generate_dqn_pos(ColumnQ(0), 'cpu', .9,
                counts, positions, epsilon=1, rng=random.Random(seed))
            self.assertGreater(counts[observed.cells[index]], 0)

    def test_ragged_double_dqn_and_terminal_target(self):
        online, target = ColumnQ(0), ColumnQ(1)
        optimizer = torch.optim.SGD(online.parameters(), lr=.01)
        batch = [Transition(state([(1, 0), (3, 0)]), 0, 1,
                            state([(1, 7), (3, 2), (2, 10)]), False),
                 Transition(state([(2, 0)]), 0, 4, None, True)]
        diagnostics = {}
        loss = training.optimize_model(online, target, optimizer, batch, 'cpu', gamma=.5,
                                       diagnostics=diagnostics)
        # Online chooses candidate 1; target evaluates it as 2, not its own maximum 10.
        self.assertAlmostEqual(diagnostics['target_mean'], 3.)  # Targets [2, 4].
        self.assertAlmostEqual(loss, 1.)
        self.assertAlmostEqual(diagnostics['terminal_mae'], 2.)
        self.assertIsNone(target.weight.grad)

    def test_real_episode_accounting_and_reward(self):
        torch.manual_seed(42)
        transitions, coverage, segments = training.run_episode(CandidateDQN(), 'cpu', 123)
        self.assertEqual(len(transitions), 9)
        self.assertEqual(sum(len(s)-1 for s in segments), 100000)
        self.assertEqual(sum(t[2] for t in transitions), coverage[-1]-coverage[0])
        self.assertEqual([t[4] for t in transitions], [False]*8+[True])
        self.assertEqual(transitions[-1][3].budget_fraction, 0.)
        for old, action, reward, new, done in transitions:
            self.assertTrue(0 <= action < len(old.cells))
            self.assertEqual(len(new.cells)-len(old.cells), reward)
            self.assertTrue(torch.isfinite(old.features).all())
            self.assertEqual(len(old.cells), old.features.shape[0])

    def test_training_checkpoint_and_validation(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(training, 'run_episode', side_effect=cheap_episode):
            with patch.object(training, 'optimize_model', wraps=training.optimize_model) as optimize:
                directory = training.train(num_episodes=18, validation_runs=2, validation_episodes=(17,),
                    target_update_interval=2, output_root=tmp, device='cpu')
                self.assertEqual(optimize.call_count, 8)
            saved = torch.load(directory/'checkpoint.pt', weights_only=True)
            self.assertEqual(saved['model_type'], 'candidate_dqn_v1')
            self.assertEqual(saved['optimizer_updates'], 8)
            self.assertEqual(saved['model_kwargs'], dict(n_observations=6, hidden_size=32))
            model = CandidateDQN(**saved['model_kwargs']);model.load_state_dict(saved['model_state_dict'])
            self.assertTrue((directory/'COMPLETE').exists())
            with (directory/'validation_before.csv').open() as f:before = list(csv.DictReader(f))
            with (directory/'validation_after.csv').open() as f:after = list(csv.DictReader(f))
            self.assertEqual([r['seed'] for r in before], [r['seed'] for r in after])
            original = deepcopy(model.state_dict());model.train()
            training.evaluate_policy(model, 'cpu', num_runs=1)
            self.assertTrue(model.training)
            for key in original:torch.testing.assert_close(model.state_dict()[key], original[key])
            # Old fixed-grid weights must not silently initialize this new architecture.
            path = directory/'old.pt';torch.save(dict(model_kwargs={}), path)
            with self.assertRaisesRegex(ValueError, 'fixed-grid weights'):
                training.train(num_episodes=18, initial_checkpoint=path, output_root=tmp, device='cpu')


if __name__ == '__main__':
    unittest.main()
