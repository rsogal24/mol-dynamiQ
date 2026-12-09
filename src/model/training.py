import csv
import random
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from environments.landscapes_2d.env_1.dynamics import GRID_SIZE, count_visits, gen_traj
from model.data_prep import create_device, build_observation_vector
from model.model import DQN, Transition, ReplayMemory


def generate_dqn_pos(model, device, budget_fraction, visit_counts, visit_pos,
                     epsilon=0.0, rng=None):
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between zero and one")
    observation_vec = build_observation_vector(
        device, budget_fraction=budget_fraction,
        visit_counts=visit_counts, visit_pos=visit_pos,
    )
    valid_actions = torch.as_tensor(
        (visit_counts > 0).flatten(), dtype=torch.bool, device=device,
    )
    if not valid_actions.any().item():
        raise ValueError("Cannot select a restart from an empty archive")

    rng = random if rng is None else rng
    if epsilon > 0 and rng.random() < epsilon:
        action = rng.choice(np.flatnonzero(visit_counts.flatten() > 0).tolist())
    else:
        with torch.no_grad():
            q_values = model(observation_vec).squeeze(0)
            masked_q_values = q_values.masked_fill(~valid_actions, float("-inf"))
            action = masked_q_values.argmax().item()

    row, col = divmod(action, GRID_SIZE)
    restart_position = visit_pos[row, col].copy()
    return restart_position, action, observation_vec


def run_episode(model, device, seed, epsilon=0.0):
    total_budget = 100000
    n_steps = 10000
    selection_rng = random.Random(seed + 81)

    trajectory = gen_traj(
        0.0, 0.0, mobility=1.0, dt=0.0005, temperature=0.2,
        n_steps=n_steps, seed=seed,
    )
    visit_counts, visit_pos = count_visits(trajectory)
    steps_used = n_steps
    segments = [trajectory]
    restart_coverage = [np.count_nonzero(visit_counts)]
    transitions = []

    for i in range(total_budget // n_steps - 1):
        dqn_position, action, observation = generate_dqn_pos(
            model, device, budget_fraction=(total_budget - steps_used) / total_budget,
            visit_counts=visit_counts, visit_pos=visit_pos,
            epsilon=epsilon, rng=selection_rng,
        )
        trajectory_i = gen_traj(
            dqn_position[0], dqn_position[1],
            mobility=1.0, dt=0.0005, temperature=0.2,
            n_steps=n_steps, seed=seed + i + 1,
        )
        segments.append(trajectory_i)

        # Skip the restart point, and retain the first representative of each cell.
        segment_counts, segment_positions = count_visits(trajectory_i[1:])
        newly_visited = (visit_counts == 0) & (segment_counts > 0)
        visit_pos[newly_visited] = segment_positions[newly_visited]
        visit_counts += segment_counts
        reward = int(np.count_nonzero(newly_visited))
        restart_coverage.append(restart_coverage[-1] + reward)

        steps_used += n_steps
        remaining_fraction = (total_budget - steps_used) / total_budget
        done = steps_used >= total_budget
        next_observation = build_observation_vector(
            device, budget_fraction=remaining_fraction,
            visit_counts=visit_counts, visit_pos=visit_pos,
        )
        transitions.append((observation, action, reward, next_observation, done))

    assert steps_used == total_budget
    assert visit_counts.sum() == total_budget + 1
    return transitions, restart_coverage, segments


def optimize_model(model, target_model, optimizer, batch, device, gamma=1.0):
    batch = Transition(*zip(*batch))
    states = torch.cat(batch.state).to(device)
    actions = torch.tensor(batch.action, dtype=torch.long, device=device).unsqueeze(1)
    rewards = torch.tensor(batch.reward, dtype=torch.float32, device=device)
    next_states = torch.cat(batch.next_state).to(device)
    done = torch.tensor(batch.done, dtype=torch.bool, device=device)

    # Gather only the prediction for the action actually taken in each transition.
    predictions = model(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        future_values = torch.zeros_like(rewards)
        nonterminal = ~done
        if nonterminal.any().item():
            next_q = target_model(next_states[nonterminal])
            n_cells = GRID_SIZE ** 2
            valid_next = next_states[nonterminal, n_cells:2 * n_cells].bool()
            if not valid_next.any(dim=1).all().item():
                raise ValueError("Nonterminal next states must have valid restart cells")
            future_values[nonterminal] = next_q.masked_fill(~valid_next, float("-inf")).max(dim=1).values
        # Terminal transitions retain zero future value, avoiding any bootstrap.
        targets = rewards + gamma * future_values

    loss = torch.nn.functional.smooth_l1_loss(predictions, targets)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite DQN loss")
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    optimizer.step()
    return loss.item()


def train(num_episodes=100, seed=42, output_root="runs", device=None):
    if not isinstance(num_episodes, int) or num_episodes < 1:
        raise ValueError("num_episodes must be a positive integer")
    device = create_device() if device is None else torch.device(device)
    torch.manual_seed(seed)
    random.seed(seed)

    model_kwargs = dict(n_observations=4 * GRID_SIZE ** 2 + 1,
                        n_actions=GRID_SIZE ** 2, hidden_size=128)
    model = DQN(**model_kwargs).to(device)
    before = evaluate_policy(model, device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    target_model = DQN(**model_kwargs).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    target_model.requires_grad_(False)

    memory = ReplayMemory(capacity=10000)
    batch_size = 32
    updates = 0
    target_update_interval = 5
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"dqn_seed{seed}_", dir=output_root))
    print(f"Training outputs: {run_dir.resolve()}")
    total_steps = 0
    fields = ["episode", "seed", "epsilon", "initial_cells", "final_cells",
              "coverage_fraction", "total_reward", "simulation_steps",
              "cumulative_steps", "loss", "replay_size", "optimizer_updates"]
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in range(num_episodes):
            episode_seed = seed + 10 * episode
            epsilon = max(0.1, 1.0 - 0.1 * episode)
            transitions, restart_coverage, segments = run_episode(
                model, device, episode_seed, epsilon=epsilon,
            )
            for transition in transitions:
                memory.push(*transition)

            loss = None
            if len(memory) >= batch_size:
                batch = memory.sample(batch_size)
                loss = optimize_model(model, target_model, optimizer, batch, device)
                updates += 1
                if updates % target_update_interval == 0:
                    target_model.load_state_dict(model.state_dict())

            loss_text = "warming up" if loss is None else f"{loss:.4f}"
            print(f"Episode {episode + 1}: cells={restart_coverage[-1]}, "
                  f"epsilon={epsilon:.2f}, replay={len(memory)}, "
                  f"update={updates}, loss={loss_text}")

            steps = sum(len(segment) - 1 for segment in segments)
            total_steps += steps
            writer.writerow(dict(
                episode=episode + 1, seed=episode_seed, epsilon=epsilon,
                initial_cells=restart_coverage[0], final_cells=restart_coverage[-1],
                coverage_fraction=restart_coverage[-1] / GRID_SIZE ** 2,
                total_reward=sum(transition[2] for transition in transitions),
                simulation_steps=steps, cumulative_steps=total_steps, loss=loss,
                replay_size=len(memory), optimizer_updates=updates,
            ))
            handle.flush()

            # Write separately so an interrupted save leaves the previous checkpoint intact.
            temporary_path = run_dir / "checkpoint.tmp"
            torch.save({
                "model_state_dict": model.state_dict(), "model_kwargs": model_kwargs,
                "episode": episode + 1, "seed": seed,
                "episode_seed": episode_seed, "optimizer_updates": updates,
                "simulation_steps": total_steps,
            }, temporary_path)
            temporary_path.replace(run_dir / "checkpoint.pt")

    after = evaluate_policy(model, device)
    before_cells = np.array([result["final_cells"] for result in before])
    after_cells = np.array([result["final_cells"] for result in after])

    print(f"Before training: {before_cells.mean():.1f} cells")
    print(f"After training:  {after_cells.mean():.1f} cells")
    print(f"Mean change:     {(after_cells - before_cells).mean():+.1f} cells")
    return run_dir


def evaluate_policy(model, device, base_seed=2000, num_runs=100):
    model.eval()
    results = []
    for run in range(num_runs):
        episode_seed = base_seed + 10 * run

        _, coverage, _ = run_episode(
            model, device, seed=episode_seed, epsilon=0.0,
        )

        results.append({
            "seed": episode_seed,
            "final_cells": coverage[-1],
            "coverage": coverage,
        })

    return results


if __name__ == "__main__":
    train()
