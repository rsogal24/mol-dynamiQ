from pathlib import Path
from types import SimpleNamespace
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model.old_artifacts import training
from model.old_artifacts.evaluate_landscapes import latest_checkpoint, run_evaluation
from model.old_artifacts.model import DQN


class LandscapeEvaluationTest(unittest.TestCase):
    def test_latest_ignores_copies_and_milestones(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = ['dqn_seed42_old/checkpoint.pt', 'dqn_seed40042_new/checkpoint.pt',
                     'dqn_seed42_old/episode_516/checkpoint.pt', 'evaluation_copy/checkpoint.pt']
            for index, name in enumerate(paths):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                os.utime(path, (100 + index, 100 + index))
            self.assertEqual(latest_checkpoint(root), (root / paths[1]).resolve())

    def test_rollout_routes_simulation_and_archive_to_selected_environment(self):
        seeds = []
        def simulate(x, y, *, n_steps, seed, **kwargs):
            seeds.append(seed)
            trajectory = np.tile([0.75, 0.75], (n_steps + 1, 1))
            trajectory[0] = [x, y]
            return trajectory
        model = DQN(257, 64)
        with patch.object(training, 'gen_traj', side_effect=AssertionError('env_1 used')), \
                patch.object(training, 'count_visits', wraps=training.count_visits) as archive:
            dynamics = SimpleNamespace(gen_traj=simulate, count_visits=archive)
            timing = dict(simulation_seconds=0.0, policy_selection_seconds=0.0)
            transitions, coverage, segments = training.run_episode(
                model, torch.device('cpu'), seed=42, dynamics=dynamics, timings=timing)
        self.assertEqual(seeds, list(range(42, 52)))
        self.assertEqual(archive.call_count, 10)
        self.assertEqual(coverage, [2] * 10)
        self.assertEqual(sum(len(s)-1 for s in segments), 100000)
        self.assertTrue(transitions[-1][-1])
        self.assertGreater(timing['simulation_seconds'], 0)
        self.assertGreater(timing['policy_selection_seconds'], 0)

    def test_failed_worker_cannot_produce_success_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint.pt'
            checkpoint.write_bytes(b'test checkpoint')
            metadata = dict(seed=40042, episode=1016, training_config={})
            with patch('model.old_artifacts.evaluate_landscapes.load_model', return_value=(None, metadata)), \
                    patch('model.old_artifacts.evaluate_landscapes.subprocess.run', return_value=SimpleNamespace(returncode=1)), \
                    self.assertRaisesRegex(RuntimeError, 'incomplete'):
                run_evaluation(checkpoint, output_root=root, landscapes=['env_5'], num_runs=1)
            suite, = root.glob('landscape_evaluation_*')
            status = json.loads((suite / 'execution_status.json').read_text())
            self.assertEqual(status['env_5']['returncode'], 1)
            self.assertFalse((suite / 'summary.csv').exists())
            self.assertFalse(json.loads((suite / 'timing.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
