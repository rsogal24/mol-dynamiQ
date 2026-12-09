import random

import numpy as np
import pytest
import torch

from model import data_prep
from model.model import DQN, ReplayMemory, Transition
from model.training import generate_dqn_pos, optimize_model, run_episode
from environments.landscapes_2d.env_1.dynamics import count_visits


def test_selection_uses_supplied_model_budget_and_valid_cells():
    counts = np.zeros((8, 8), dtype=int)
    positions = np.zeros((8, 8, 2))
    counts[3, 2] = 1
    positions[3, 2] = [-0.8, -0.2]

    def scores(observation):
        assert observation.shape == (1, 257)
        assert observation[0, -1].item() == pytest.approx(0.4)
        values = torch.full((1, 64), 100.0)
        values[0, 26] = -1.0
        return values

    position, action, _ = generate_dqn_pos(scores, "cpu", 0.4, counts, positions)
    assert action == 26
    np.testing.assert_array_equal(position, [-0.8, -0.2])
    with pytest.raises(ValueError, match="empty archive"):
        generate_dqn_pos(scores, "cpu", 0.4, np.zeros_like(counts), positions)


def test_campaign_transitions_and_archive():
    torch.manual_seed(42)
    model = DQN(257, 64)
    transitions, restart_coverage, segments = run_episode(model, "cpu", seed=42)
    assert len(transitions) == 9
    assert sum(len(segment) - 1 for segment in segments) == 100000
    for i, (observation, action, reward, next_observation, done) in enumerate(transitions):
        assert observation[0, 64 + action].item() == 1
        assert observation[0, -1].item() == pytest.approx(0.9 - i * 0.1)
        assert next_observation[0, -1].item() == pytest.approx(0.8 - i * 0.1, abs=1e-7)
        assert reward == int(next_observation[0, 64:128].sum() - observation[0, 64:128].sum())
        assert done == (i == 8)
        if i < 8:
            torch.testing.assert_close(next_observation, transitions[i + 1][0])
    recorded = np.concatenate([segments[0]] + [segment[1:] for segment in segments[1:]])
    counts, positions = count_visits(recorded)
    assert counts.sum() == 100001
    expected_final = data_prep.build_observation_vector("cpu", 0.0, counts, positions)
    torch.testing.assert_close(transitions[-1][3], expected_final)
    assert sum(transition[2] for transition in transitions) == (
        restart_coverage[-1] - restart_coverage[0]
    )

    # Reusing a model starts a fresh archive without resetting or changing its weights.
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    repeated, coverage, repeated_segments = run_episode(model, torch.device("cpu"), seed=42)
    assert repeated is not transitions
    assert coverage == restart_coverage
    for original, repeat in zip(segments, repeated_segments):
        np.testing.assert_array_equal(original, repeat)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[name])


def test_exploration_is_reproducible_and_only_selects_valid_cells():
    counts = np.zeros((8, 8), dtype=int)
    counts[3, 2:4] = 1
    positions = np.zeros((8, 8, 2))

    def unused_model(observation):
        raise AssertionError("Pure exploration should not evaluate Q-values")

    sequences = []
    for _ in range(2):
        rng = random.Random(42)
        sequences.append([
            generate_dqn_pos(unused_model, "cpu", 0.9, counts, positions,
                             epsilon=1.0, rng=rng)[1]
            for _ in range(30)
        ])
    assert sequences[0] == sequences[1]
    assert set(sequences[0]) == {26, 27}


def test_replay_preserves_transition_fields_and_capacity():
    memory = ReplayMemory(2)
    state = torch.zeros(1, 257)
    for reward in range(3):
        memory.push(state, 0, reward, state, reward == 2)
    assert len(memory) == 2
    assert sorted(item.reward for item in memory.sample(2)) == [1, 2]
    assert memory.memory[-1].done is True


def test_batch_update_masks_invalid_actions_and_terminal_bootstrap():
    online = torch.nn.Linear(257, 64)
    target = torch.nn.Linear(257, 64)
    with torch.no_grad():
        online.weight.zero_()
        online.bias.zero_()
        target.weight.zero_()
        target.bias.fill_(100)  # Invalid cells must not influence the target.
        target.bias[0] = 4
    target.requires_grad_(False)
    target_before = {name: value.clone() for name, value in target.state_dict().items()}
    state = torch.zeros(1, 257)
    state[0, 64] = 1
    terminal_state = torch.zeros_like(state)
    batch = [Transition(state, 0, 2, state, False),
             Transition(state, 0, 3, terminal_state, True)]
    optimizer = torch.optim.SGD(online.parameters(), lr=0.1)
    loss = optimize_model(online, target, optimizer, batch, "cpu")
    # Targets are 2 + 4 = 6 and 3; predictions are zero; mean Huber loss is 4.
    assert loss == pytest.approx(4.0)
    assert online.bias[0].item() > 0
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, target_before[name])
    assert all(parameter.grad is None for parameter in target.parameters())


def test_all_terminal_batch_never_calls_target_network():
    online = torch.nn.Linear(257, 64)
    with torch.no_grad():
        online.weight.zero_()
        online.bias.zero_()
    state = torch.zeros(1, 257)

    def unused_target(observation):
        raise AssertionError("Terminal transitions must not bootstrap")

    batch = [Transition(state, 0, 3, state, True)]
    optimizer = torch.optim.SGD(online.parameters(), lr=0.1)
    assert optimize_model(online, unused_target, optimizer, batch, "cpu") == pytest.approx(2.5)
