"""Candidate features, shared encoder, and Q-value head for one observed archive."""
from collections import namedtuple, deque
import random

import numpy as np
import torch
from torch import nn

from environments.landscapes_2d.env_1.dynamics import LOWER_BOUND, UPPER_BOUND


def create_device():
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")



def candidate_feature_creation(device, visit_counts, visit_pos):
    candidate_cells = np.argwhere(visit_counts > 0)
    n_candidates = len(candidate_cells)

    if n_candidates == 0:
        raise ValueError("The archive has no occupied cells.")

    # Works for both 2D and higher-dimensional grids.
    indices = tuple(candidate_cells.T)
    candidate_positions = visit_pos[indices]
    candidate_counts = visit_counts[indices]

    normalized_counts = np.log1p(candidate_counts) / np.log1p(100001)

    differences = (
        candidate_positions[:, None, :]
        - candidate_positions[None, :, :]
    )
    distances = np.linalg.norm(differences, axis=-1)

    dimension = candidate_positions.shape[1]
    domain_diagonal = (UPPER_BOUND - LOWER_BOUND) * np.sqrt(dimension)
    distances = distances / domain_diagonal

    features = np.zeros((n_candidates, 6), dtype=np.float32)

    # Feature 1: normalized log visit count.
    features[:, 0] = normalized_counts

    if n_candidates > 1:
        # Feature 5: mean distance to all other candidates.
        # Self-distances are zero, so exclude self from the denominator.
        features[:, 4] = distances.sum(axis=1) / (n_candidates - 1)

        # Prevent candidates from selecting themselves as neighbors.
        np.fill_diagonal(distances, np.inf)

        k = min(4, n_candidates - 1)
        neighbor_indices = np.argsort(distances, axis=1)[:, :k]
        neighbor_distances = np.take_along_axis(
            distances, neighbor_indices, axis=1
        )

        # Feature 2: nearest-neighbor distance.
        features[:, 1] = neighbor_distances[:, 0]

        # Feature 3: mean distance to up to four nearest neighbors.
        features[:, 2] = neighbor_distances.mean(axis=1)

        # Feature 4: neighbors' mean normalized log visit count.
        features[:, 3] = normalized_counts[neighbor_indices].mean(axis=1)

        # Feature 6: available neighbor count divided by four.
        features[:, 5] = k / 4.0

    feature_tensor = torch.as_tensor(
        features, dtype=torch.float32, device=device
    )
    return feature_tensor, candidate_cells


class Candidate_Encoder(nn.Module):
    def __init__(self, n_observations=6, hidden_size=32):
        super().__init__()
        self.layer1 = nn.Linear(n_observations, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        return torch.relu(self.layer2(x))


class CandidateDQN(nn.Module):
    def __init__(self, n_observations=6, hidden_size=32):
        super().__init__()
        self.encoder = Candidate_Encoder(n_observations, hidden_size)
        # Own embedding + archive embedding + occupancy + remaining budget.
        self.layer1 = nn.Linear(2 * hidden_size + 2, hidden_size)
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, candidate_features, occupied_fraction, budget_fraction):
        if candidate_features.ndim != 2 or candidate_features.shape[0] == 0:
            raise ValueError("Expected a nonempty [N, n_observations] candidate tensor.")
        if not (0 <= occupied_fraction <= 1 and 0 <= budget_fraction <= 1):
            raise ValueError("Occupancy and remaining budget must be fractions in [0, 1].")

        embeddings = self.encoder(candidate_features)  # [N, hidden_size]
        n_candidates = embeddings.shape[0]
        archive_summary = embeddings.mean(dim=0, keepdim=True)
        archive_summary = archive_summary.expand(n_candidates, -1)

        context = embeddings.new_tensor([occupied_fraction, budget_fraction])
        context = context.unsqueeze(0).expand(n_candidates, -1)
        combined = torch.cat([embeddings, archive_summary, context], dim=1)

        hidden = torch.relu(self.layer1(combined))
        return self.layer2(hidden).squeeze(-1)  # [N], including when N == 1


CandidateState = namedtuple('CandidateState', ('features', 'budget_fraction', 'total_cells', 'cells'))


Transition = namedtuple('Transition',
                        ('state', 'action', 'reward', 'next_state', 'done'))


class ReplayMemory:

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size, terminal_count=None):
        if terminal_count is None:
            return random.sample(self.memory, batch_size)
        if type(terminal_count) is not int or not 0 <= terminal_count <= batch_size:
            raise ValueError("terminal_count must be an integer between zero and batch_size")
        terminal = [item for item in self.memory if item.done]
        nonterminal = [item for item in self.memory if not item.done]
        if len(terminal) < terminal_count or len(nonterminal) < batch_size - terminal_count:
            raise ValueError("Not enough distinct transitions for the requested replay balance")
        return (random.sample(terminal, terminal_count)
                + random.sample(nonterminal, batch_size - terminal_count))

    def __len__(self):
        return len(self.memory)


if __name__ == "__main__":
    from environments.landscapes_2d.env_1.dynamics import count_visits, gen_traj

    device = create_device()
    torch.manual_seed(42)
    trajectory = gen_traj(0.0, 0.0, mobility=1.0, dt=0.0005,
                          temperature=0.2, n_steps=10000, seed=42)
    visit_counts, visit_pos = count_visits(trajectory)
    features, candidate_cells = candidate_feature_creation(device, visit_counts, visit_pos)

    model = CandidateDQN().to(device)
    with torch.no_grad():
        q_values = model(features, occupied_fraction=len(candidate_cells) / visit_counts.size,
                         budget_fraction=0.9)

    print("Candidate features:", features.shape)
    print("Q-values:", q_values.shape)
    print(q_values)  # Untrained scores; q_values[i] corresponds to candidate_cells[i].
