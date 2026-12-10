import unittest

import numpy as np
import torch

from model.model import CandidateDQN, candidate_feature_creation


class CandidateModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = CandidateDQN()

    def test_variable_archive_size_and_permutation(self):
        for size in (1, 3, 16, 64, 512):
            features = torch.rand(size, 6)
            q_values = self.model(features, 0.25, 0.9)
            self.assertEqual(q_values.shape, (size,))
            self.assertTrue(torch.isfinite(q_values).all())
            order = torch.randperm(size)
            torch.testing.assert_close(self.model(features[order], 0.25, 0.9), q_values[order])

    def test_loss_updates_encoder_and_head(self):
        features = torch.rand(7, 6)
        before = {name: value.detach().clone() for name, value in self.model.named_parameters()}
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        predictions = self.model(features, 7 / 64, 0.9)
        loss = torch.nn.functional.smooth_l1_loss(predictions, torch.ones_like(predictions))
        optimizer.zero_grad()
        loss.backward()
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before['encoder.layer1.weight'], self.model.encoder.layer1.weight))
        self.assertFalse(torch.equal(before['layer2.weight'], self.model.layer2.weight))

    def test_single_candidate_feature_integration(self):
        counts = np.zeros((8, 8), dtype=int)
        positions = np.zeros((8, 8, 2))
        counts[3, 2] = 10
        positions[3, 2] = [-0.8, -0.2]
        features, cells = candidate_feature_creation('cpu', counts, positions)
        np.testing.assert_array_equal(cells, [[3, 2]])
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(self.model(features, 1 / 64, 0.9).shape, (1,))

    def test_invalid_inputs(self):
        for features in (torch.zeros(0, 6), torch.zeros(2, 3, 6)):
            with self.assertRaises(ValueError):
                self.model(features, 0.5, 0.5)
        for occupancy, budget in ((-0.1, 0.5), (0.5, 1.1)):
            with self.assertRaises(ValueError):
                self.model(torch.zeros(1, 6), occupancy, budget)


if __name__ == '__main__':
    unittest.main()
