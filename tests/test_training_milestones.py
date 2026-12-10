import csv
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model.old_artifacts import training
from model.old_artifacts.long_run import main


def cheap_episode(model, device, seed, epsilon=0.0, *, dynamics=None, timings=None):
    state = torch.zeros(1, 257, device=device)
    state[:, 64] = 1
    transitions = [(state.clone(), 0, 0, state.clone(), i == 8) for i in range(9)]
    return transitions, [1] * 10, [np.zeros((10001, 2))] * 10


class TrainingMilestonesTest(unittest.TestCase):
    def test_evaluation_preserves_training_and_checkpoint(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(training, "run_episode", side_effect=cheap_episode):
            common = dict(num_episodes=18, warmup_episodes=16, balanced_replay=True,
                          updates_per_episode=4, validation_runs=2,
                          output_root=temporary, device="cpu")
            control = training.train(**common)
            with patch.object(training, "evaluate_policy", wraps=training.evaluate_policy) as evaluate:
                monitored = training.train(**common, validation_episodes=(17,))
                self.assertEqual(evaluate.call_count, 3)
            first = torch.load(monitored / "episode_17/checkpoint.pt", weights_only=True)
            self.assertEqual(first["episode"], 17)
            self.assertEqual(first["optimizer_updates"], 4)
            final = torch.load(monitored / "checkpoint.pt", weights_only=True)
            reference = torch.load(control / "checkpoint.pt", weights_only=True)
            self.assertEqual(final["optimizer_updates"], 8)
            for key, value in final["model_state_dict"].items():
                torch.testing.assert_close(value, reference["model_state_dict"][key], rtol=0, atol=0)
            for filename in ("metrics.csv", "q_diagnostics.csv", "validation_after.csv", "validation_q_after.csv"):
                self.assertEqual((control / filename).read_bytes(), (monitored / filename).read_bytes())
            with (monitored / "episode_17/validation.csv").open() as handle:
                self.assertEqual([int(r["seed"]) for r in csv.DictReader(handle)], [2000, 2010])
            timings = json.loads((monitored / "timing.json").read_text())
            self.assertGreater(timings["intermediate_validation_seconds"], 0)

    def test_invalid_milestones_and_seed_overlap(self):
        for values in ((0,), (16,), (18,), (17, 17), (17.5,), (True,)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                training.train(num_episodes=18, warmup_episodes=16, validation_episodes=values)
        with self.assertRaisesRegex(ValueError, "overlap"):
            training.train(num_episodes=1016, seed=42, validation_seed=2000)

    def test_gpu_launcher_does_not_fall_back_to_cpu(self):
        with patch("model.old_artifacts.long_run.torch.backends.mps.is_available", return_value=False), \
                patch("model.old_artifacts.long_run.train") as train, self.assertRaises(SystemExit):
            main()
        train.assert_not_called()

    def test_gpu_launcher_passes_replication_seed(self):
        probe = torch.ones(2, requires_grad=True)
        with patch("model.old_artifacts.long_run.torch.backends.mps.is_available", return_value=True), \
                patch("model.old_artifacts.long_run.torch.ones", return_value=probe), \
                patch("model.old_artifacts.long_run.torch.mps.synchronize"), \
                patch("model.old_artifacts.long_run.train") as train, \
                patch("model.old_artifacts.long_run.summarize") as summarize:
            main(seed=20042)
        self.assertEqual(train.call_args.kwargs["seed"], 20042)
        self.assertEqual(train.call_args.kwargs["device"], "mps")
        self.assertEqual(train.call_args.kwargs["validation_seed"], 1000000)
        self.assertEqual(train.call_args.kwargs["num_episodes"], 1016)
        summarize.assert_called_once_with(train.return_value)


if __name__ == "__main__":
    unittest.main()
