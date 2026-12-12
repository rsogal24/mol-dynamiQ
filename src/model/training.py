import argparse
import csv
import json
import random
import platform
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from environments.landscapes_2d.env_1.dynamics import GRID_SIZE, count_visits, gen_traj
from environments.landscapes_2d.samples import Landscape
from model.data_prep import create_device
from model.model import CandidateDQN, CandidateState, Transition, ReplayMemory, candidate_feature_creation


Q_FIELDS = ["q_mean", "q_min", "q_max", "target_mean", "target_max",
            "q_above_bound_fraction", "q_below_zero_fraction",
            "target_above_bound_fraction", "max_bound_excess", "td_mae",
            "terminal_count", "terminal_mae"]


def build_candidate_state(visit_counts, visit_pos, budget_fraction):
    # Replay keeps independent CPU snapshots, not a reference to the changing archive.
    features, cells = candidate_feature_creation("cpu", visit_counts, visit_pos)
    return CandidateState(features.detach().clone(), float(budget_fraction), visit_counts.size,
                          tuple(tuple(int(index) for index in cell) for cell in cells))


def score_state(model, state, device):
    return model(state.features.to(device),
                 occupied_fraction=len(state.cells) / state.total_cells,
                 budget_fraction=state.budget_fraction)


def generate_dqn_pos(model, device, budget_fraction, visit_counts, visit_pos,
                     epsilon=0.0, rng=None):
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between zero and one")
    state = build_candidate_state(visit_counts, visit_pos, budget_fraction)
    rng = random if rng is None else rng
    if epsilon > 0 and rng.random() < epsilon:
        action = rng.randrange(len(state.cells))
    else:
        with torch.no_grad():
            action = score_state(model, state, device).argmax().item()
    # Action is a row in THIS state's candidate list, not a flattened global cell ID.
    return visit_pos[state.cells[action]].copy(), action, state


def run_episode(model, device, seed, epsilon=0.0, *, dynamics=None, timings=None):
    total_budget = 100000
    n_steps = 10000
    selection_rng = random.Random(seed + 81)
    simulate = gen_traj if dynamics is None else dynamics.gen_traj
    archive = count_visits if dynamics is None else dynamics.count_visits

    started = perf_counter()
    trajectory = simulate(
        0.0, 0.0, mobility=1.0, dt=0.0005, temperature=0.2,
        n_steps=n_steps, seed=seed,
    )
    if timings is not None:
        timings["simulation_seconds"] += perf_counter() - started
    visit_counts, visit_pos = archive(trajectory)
    steps_used = n_steps
    segments = [trajectory]
    restart_coverage = [np.count_nonzero(visit_counts)]
    transitions = []

    for i in range(total_budget // n_steps - 1):
        started = perf_counter()
        dqn_position, action, observation = generate_dqn_pos(
            model, device, budget_fraction=(total_budget - steps_used) / total_budget,
            visit_counts=visit_counts, visit_pos=visit_pos,
            epsilon=epsilon, rng=selection_rng,
        )
        if timings is not None:
            timings["policy_selection_seconds"] += perf_counter() - started
        started = perf_counter()
        trajectory_i = simulate(
            dqn_position[0], dqn_position[1],
            mobility=1.0, dt=0.0005, temperature=0.2,
            n_steps=n_steps, seed=seed + i + 1,
        )
        if timings is not None:
            timings["simulation_seconds"] += perf_counter() - started
        segments.append(trajectory_i)

        # Skip the restart point, and retain the first representative of each cell.
        segment_counts, segment_positions = archive(trajectory_i[1:])
        newly_visited = (visit_counts == 0) & (segment_counts > 0)
        visit_pos[newly_visited] = segment_positions[newly_visited]
        visit_counts += segment_counts
        reward = int(np.count_nonzero(newly_visited))
        restart_coverage.append(restart_coverage[-1] + reward)

        steps_used += n_steps
        remaining_fraction = (total_budget - steps_used) / total_budget
        done = steps_used >= total_budget
        next_observation = build_candidate_state(visit_counts, visit_pos, remaining_fraction)
        transitions.append((observation, action, reward, next_observation, done))

    assert steps_used == total_budget
    assert visit_counts.sum() == total_budget + 1
    return transitions, restart_coverage, segments


def optimize_model(model, target_model, optimizer, batch, device, gamma=1.0,
                   diagnostics=None):
    # Candidate counts vary between states: score each archive separately so pooling
    # never mixes different campaigns or includes padded candidates.
    batch = Transition(*zip(*batch))
    rewards = torch.tensor(batch.reward, dtype=torch.float32, device=device)
    done = torch.tensor(batch.done, dtype=torch.bool, device=device)
    predictions = torch.stack([
        score_state(model, state, device)[action]
        for state, action in zip(batch.state, batch.action)
    ])
    with torch.no_grad():
        future_values = torch.zeros_like(rewards)
        for i, (state, terminal) in enumerate(zip(batch.next_state, batch.done)):
            if not terminal and gamma != 0:
                next_action = score_state(model, state, device).argmax()
                future_values[i] = score_state(target_model, state, device)[next_action]
        targets = rewards + gamma * future_values

    loss = torch.nn.functional.smooth_l1_loss(predictions, targets)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite DQN loss")
    if diagnostics is not None:
        with torch.no_grad():
            bound = predictions.new_tensor([state.total_cells - len(state.cells) for state in batch.state])
            diagnostics.update(
                q_mean=predictions.mean().item(), q_min=predictions.min().item(),
                q_max=predictions.max().item(), target_mean=targets.mean().item(),
                target_max=targets.max().item(),
                q_above_bound_fraction=(predictions > bound + 1e-5).float().mean().item(),
                q_below_zero_fraction=(predictions < -1e-5).float().mean().item(),
                target_above_bound_fraction=(targets > bound + 1e-5).float().mean().item(),
                max_bound_excess=(predictions - bound).max().item(),
                td_mae=(predictions - targets).abs().mean().item(),
                terminal_count=int(done.sum().item()),
                terminal_mae=(predictions[done] - rewards[done]).abs().mean().item()
                if done.any().item() else None,
            )
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    optimizer.step()
    return loss.item()


def landscape_schedule(records, num_episodes, seed):
    """Visit every training landscape once per shuffled cycle, using fresh dynamics seeds."""
    if type(num_episodes) is not int or num_episodes < 1:
        raise ValueError('num_episodes must be a positive integer')
    if not records or len({r['id'] for r in records}) != len(records):
        raise ValueError('Training landscapes must be nonempty and have distinct IDs')
    if num_episodes > 1000 * len(records):
        raise ValueError('Training would exhaust the reserved seed blocks')
    rng = random.Random(seed)
    visits = dict.fromkeys((r['id'] for r in records), 0)
    schedule = []
    while len(schedule) < num_episodes:
        order = list(records)
        rng.shuffle(order)
        for record in order:
            campaign_seed = record['campaign_seed_base'] + 10 * visits[record['id']]
            schedule.append((record, campaign_seed))
            visits[record['id']] += 1
            if len(schedule) == num_episodes:
                break
    return schedule


def sample_training_batch(memory, cached_terminal, cached_rng, balanced_replay=True):
    batch = memory.sample(32, terminal_count=16 if balanced_replay else None)
    if cached_terminal:
        # Sample the same online batch first in both conditions. A separate RNG
        # prevents cached draws from changing the online replay random stream.
        if not balanced_replay:
            raise ValueError('Cached terminal replay requires balanced replay')
        batch[:8] = cached_rng.sample(cached_terminal, 8)
    return batch


def train(num_episodes=100, seed=42, output_root="runs/candidate_training", device=None, *,
          learning_rate=3e-4, epsilon_start=1.0, epsilon_end=0.1,
          decay_episodes=80, updates_per_episode=4, run_name=None,
          validation_seed=1000000, validation_runs=10, gamma=1.0,
          target_update_interval=50, hidden_size=32, balanced_replay=True,
          warmup_episodes=16, validation_episodes=(), initial_checkpoint=None,
          training_landscapes=None, validation_landscapes=None,
          cached_terminal_transitions=None, cached_terminal_metadata=None,
          on_campaign=None):
    if not isinstance(num_episodes, int) or num_episodes < 1:
        raise ValueError("num_episodes must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not 0 <= epsilon_end <= epsilon_start <= 1:
        raise ValueError("epsilon must satisfy 0 <= epsilon_end <= epsilon_start <= 1")
    if type(decay_episodes) is not int or decay_episodes < 2:
        raise ValueError("decay_episodes must be an integer of at least 2")
    if type(updates_per_episode) is not int or updates_per_episode < 1:
        raise ValueError("updates_per_episode must be a positive integer")
    if type(validation_runs) is not int or validation_runs < 1:
        raise ValueError("validation_runs must be a positive integer")
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be finite and between zero and one")
    if type(target_update_interval) is not int or target_update_interval < 1:
        raise ValueError("target_update_interval must be a positive integer")
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("hidden_size must be a positive integer")
    if type(warmup_episodes) is not int or not 0 <= warmup_episodes < num_episodes:
        raise ValueError("warmup_episodes must be an integer from zero to num_episodes - 1")
    if balanced_replay and warmup_episodes < 16:
        raise ValueError("Balanced replay requires at least 16 warm-up episodes")
    cached_terminal = [] if cached_terminal_transitions is None else list(cached_terminal_transitions)
    if cached_terminal:
        if not balanced_replay or len(cached_terminal) < 8:
            raise ValueError('Require balanced replay and at least eight cached terminal examples')
        for state, action, reward, next_state, done in cached_terminal:
            if (not done or next_state is not None or not np.isclose(state.budget_fraction,.1)
                    or not 0 <= action < len(state.cells) or not np.isfinite(reward)
                    or not 0 <= reward <= state.total_cells-len(state.cells)):
                raise ValueError('Cached examples must be valid final-segment terminal transitions')
    cached_rng = random.Random(seed+987654321)
    validation_episodes = tuple(validation_episodes)
    if any(type(episode) is not int or not warmup_episodes < episode < num_episodes
           for episode in validation_episodes) or len(set(validation_episodes)) != len(validation_episodes):
        raise ValueError("validation_episodes must be distinct episode numbers after warm-up and before the final episode")
    if (training_landscapes is None) != (validation_landscapes is None):
        raise ValueError('Provide both training and validation landscapes')
    schedule = None
    if training_landscapes is not None:
        if not validation_landscapes or validation_runs > 1000:
            raise ValueError('Require validation landscapes and at most 1000 runs per instance')
        records = training_landscapes + validation_landscapes
        starts = sorted(r['campaign_seed_base'] for r in records)
        if (len({r['id'] for r in records}) != len(records)
                or any(b-a < 10000 for a,b in zip(starts,starts[1:]))):
            raise ValueError('Landscape IDs or reserved dynamics seed blocks overlap')
        schedule = landscape_schedule(training_landscapes, num_episodes, seed)
    elif max(seed, validation_seed) < min(seed + 10 * num_episodes, validation_seed + 10 * validation_runs):
        raise ValueError("Training and validation dynamics seed blocks overlap")
    if run_name is not None and (not run_name or Path(run_name).name != run_name or run_name in (".", "..")):
        raise ValueError("run_name must be a single directory name")
    started = perf_counter()
    device = create_device() if device is None else torch.device(device)
    torch.manual_seed(seed)
    random.seed(seed)

    model_kwargs = dict(n_observations=6, hidden_size=hidden_size)
    model = CandidateDQN(**model_kwargs).to(device)
    if initial_checkpoint is not None:
        initial_checkpoint = Path(initial_checkpoint).resolve()
        checkpoint = torch.load(initial_checkpoint, map_location=device, weights_only=True)
        if checkpoint.get('model_type') != 'candidate_dqn_v1':
            raise ValueError('Initial checkpoint must be a candidate DQN; fixed-grid weights are incompatible')
        if checkpoint['model_kwargs'] != model_kwargs:
            raise ValueError('Initial checkpoint architecture does not match training')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise ValueError('Initial checkpoint contains nonfinite weights')
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    target_model = CandidateDQN(**model_kwargs).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    target_model.requires_grad_(False)

    memory = ReplayMemory(capacity=10000)
    batch_size = 32
    updates = 0
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        run_dir = Path(mkdtemp(prefix=f"candidate_seed{seed}_", dir=output_root))
    else:
        run_dir = output_root / run_name
        run_dir.mkdir()  # Refuse to overwrite an existing experiment.
    training_config = dict(
        num_episodes=num_episodes, seed=seed, learning_rate=learning_rate,
        epsilon_start=epsilon_start, epsilon_end=epsilon_end,
        decay_episodes=decay_episodes, updates_per_episode=updates_per_episode,
        batch_size=batch_size, target_update_interval=target_update_interval,
        model_type="candidate_dqn_v1", algorithm="Double DQN",
        initialization="Fresh random weights; fresh optimizer and replay",
        observation="Six candidate descriptors, mean-pooled archive, occupancy and remaining budget",
        replay_action="Index into the saved state candidate list",
        balanced_replay=balanced_replay, warmup_episodes=warmup_episodes,
        cached_terminal_pool_size=len(cached_terminal),
        cached_terminal_per_batch=8 if cached_terminal else 0,
        cached_terminal_metadata=cached_terminal_metadata,
        validation_episodes=list(validation_episodes),
        validation_seed=validation_seed, validation_runs=validation_runs,
        device=str(device), torch_threads=torch.get_num_threads(),
        replay_capacity=10000, gamma=gamma, gradient_clip_norm=10.0,
        total_budget=100000, segment_steps=10000, dt=0.0005, temperature=0.2,
        mobility=1.0, grid_size=GRID_SIZE, bounds=[-2.0, 2.0],
        model_kwargs=model_kwargs, python_version=platform.python_version(),
        torch_version=str(torch.__version__), numpy_version=np.__version__,
    )
    if initial_checkpoint is not None:
        shutil.copyfile(initial_checkpoint, run_dir / 'initial_checkpoint.pt')
        training_config.update(initial_checkpoint=str(initial_checkpoint),
            initial_checkpoint_sha256=hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest(),
            initialization='Continue model weights; reset optimizer, replay and exploration schedule')
    if schedule is not None:
        training_config.update(training_landscapes=training_landscapes,
            validation_landscapes=validation_landscapes,
            validation_seed=None,
            validation_runs_per_landscape=validation_runs,
            landscape_schedule='Shuffled complete cycles; fresh per-instance seed on every visit')
        with (run_dir / 'training_schedule.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['episode', 'landscape', 'family', 'seed'])
            writer.writerows((i+1, r['id'], r['family'], s) for i,(r,s) in enumerate(schedule))
    source_root = Path(__file__).resolve().parents[1]
    training_config["source_sha256"] = {
        str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source_root.rglob("*.py")) if "old_artifacts" not in path.parts
    }
    (run_dir / "config.json").write_text(json.dumps(training_config, indent=2) + "\n")
    if initial_checkpoint is None:
        torch.save(dict(model_type="candidate_dqn_v1", model_state_dict=model.state_dict(),
                        model_kwargs=model_kwargs, episode=0, seed=seed,
                        optimizer_updates=0, simulation_steps=0, training_config=training_config),
                   run_dir / "initial_checkpoint.pt")
    print(f"Training outputs: {run_dir.resolve()}", flush=True)
    evaluation_started = perf_counter()
    before = evaluate_policy(model, device, validation_seed, validation_runs,
                             landscapes=validation_landscapes,
                             gamma=gamma,
                             output_path=run_dir / "validation_before.csv",
                             q_path=run_dir / "validation_q_before.csv", on_campaign=on_campaign)
    before_seconds = perf_counter() - evaluation_started
    model.train()
    rollout_seconds = 0.0
    optimization_seconds = 0.0
    intermediate_validation_seconds = 0.0
    total_steps = 0
    warmup_digest = hashlib.sha256()
    fields = ["episode", "seed", "landscape", "epsilon", "initial_cells", "final_cells",
              "coverage_fraction", "total_reward", "simulation_steps",
              "cumulative_steps", "loss", "replay_size", "optimizer_updates"]
    with (run_dir / "metrics.csv").open("w", newline="") as handle, \
            (run_dir / "q_diagnostics.csv").open("w", newline="") as q_handle, \
            tqdm(range(num_episodes), desc="Training", unit="episode",
                 disable=not sys.stderr.isatty()) as episodes:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        q_writer = csv.DictWriter(q_handle, fieldnames=["episode", "update", "loss", "cached_terminal_count"] + Q_FIELDS)
        q_writer.writeheader()
        for episode in episodes:
            episode_seed = seed + 10 * episode
            environment = None
            if schedule is not None:
                record, episode_seed = schedule[episode]
                environment = Landscape(record)
            progress = min(max(episode - warmup_episodes, 0) / (decay_episodes - 1), 1.0)
            epsilon = 1.0 if episode < warmup_episodes else epsilon_start + progress * (epsilon_end - epsilon_start)
            rollout_started = perf_counter()
            transitions, restart_coverage, segments = run_episode(
                model, device, episode_seed, epsilon=epsilon,
                dynamics=environment,
            )
            rollout_seconds += perf_counter() - rollout_started
            for transition in transitions:
                memory.push(*transition)
                if episode < warmup_episodes:
                    state, action, reward, next_state, done = transition
                    for snapshot in (state, next_state):
                        warmup_digest.update(snapshot.features.numpy().tobytes())
                        warmup_digest.update(np.asarray(snapshot.cells, dtype=np.int64).tobytes())
                        warmup_digest.update(np.array([snapshot.budget_fraction, snapshot.total_cells]).tobytes())
                    warmup_digest.update(np.array([action, reward, done], dtype=np.int64).tobytes())
            if episode + 1 == warmup_episodes:
                training_config["warmup_replay_sha256"] = warmup_digest.hexdigest()
                (run_dir / "config.json").write_text(json.dumps(training_config, indent=2) + "\n")

            loss = None
            if episode >= warmup_episodes and len(memory) >= batch_size:
                losses = []
                for _ in range(updates_per_episode):
                    batch = sample_training_batch(memory,cached_terminal,cached_rng,balanced_replay)
                    diagnostics = {}
                    optimization_started = perf_counter()
                    batch_loss = optimize_model(model, target_model, optimizer, batch, device,
                                                gamma=gamma, diagnostics=diagnostics)
                    optimization_seconds += perf_counter() - optimization_started
                    losses.append(batch_loss)
                    updates += 1
                    q_writer.writerow(dict(episode=episode + 1, update=updates,
                                           cached_terminal_count=8 if cached_terminal else 0,
                                           loss=batch_loss, **diagnostics))
                    if updates % target_update_interval == 0:
                        target_model.load_state_dict(model.state_dict())
                loss = float(np.mean(losses))

            loss_text = "warming up" if loss is None else f"{loss:.4f}"
            if episodes.disable:
                print(f"Episode {episode + 1}: cells={restart_coverage[-1]}, "
                      f"epsilon={epsilon:.2f}, replay={len(memory)}, "
                      f"update={updates}, loss={loss_text}", flush=True)
            else:
                episodes.set_postfix(cells=restart_coverage[-1], epsilon=f"{epsilon:.2f}",
                                     updates=updates, loss=loss_text, refresh=False)

            steps = sum(len(segment) - 1 for segment in segments)
            total_steps += steps
            writer.writerow(dict(
                episode=episode + 1, seed=episode_seed, epsilon=epsilon,
                landscape=environment.id if environment is not None else 'env_1',
                initial_cells=restart_coverage[0], final_cells=restart_coverage[-1],
                coverage_fraction=restart_coverage[-1] / GRID_SIZE ** 2,
                total_reward=sum(transition[2] for transition in transitions),
                simulation_steps=steps, cumulative_steps=total_steps, loss=loss,
                replay_size=len(memory), optimizer_updates=updates,
            ))
            handle.flush()
            q_handle.flush()

            # Write separately so an interrupted save leaves the previous checkpoint intact.
            temporary_path = run_dir / "checkpoint.tmp"
            torch.save({
                "model_type": "candidate_dqn_v1",
                "model_state_dict": model.state_dict(), "model_kwargs": model_kwargs,
                "episode": episode + 1, "seed": seed,
                "episode_seed": episode_seed, "optimizer_updates": updates,
                "simulation_steps": total_steps,
                "training_config": training_config,
            }, temporary_path)
            temporary_path.replace(run_dir / "checkpoint.pt")
            if on_campaign is not None:
                on_campaign('warm-up' if episode < warmup_episodes else 'training')
            if episode + 1 in validation_episodes:
                milestone = run_dir / f"episode_{episode + 1}"
                milestone.mkdir()
                shutil.copyfile(run_dir / "checkpoint.pt", milestone / "checkpoint.pt")
                evaluation_started = perf_counter()
                evaluate_policy(model, device, validation_seed, validation_runs,
                                landscapes=validation_landscapes,
                                gamma=gamma, output_path=milestone / "validation.csv",
                                q_path=milestone / "validation_q.csv", on_campaign=on_campaign)
                intermediate_validation_seconds += perf_counter() - evaluation_started
                model.train()

    evaluation_started = perf_counter()
    after = evaluate_policy(model, device, validation_seed, validation_runs,
                            landscapes=validation_landscapes,
                            gamma=gamma,
                            output_path=run_dir / "validation_after.csv",
                            q_path=run_dir / "validation_q_after.csv", on_campaign=on_campaign)
    after_seconds = perf_counter() - evaluation_started
    if not before or [result["seed"] for result in before] != [result["seed"] for result in after]:
        raise ValueError("Before/after validation must use the same nonempty seed sequence")
    before_cells = np.array([result["final_cells"] for result in before])
    after_cells = np.array([result["final_cells"] for result in after])
    differences = after_cells - before_cells

    with (run_dir / "validation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "before_cells", "after_cells", "difference_cells"])
        writer.writerows(
            (result["seed"], initial, final, difference)
            for result, initial, final, difference in zip(before, before_cells, after_cells, differences)
        )

    summary = dict(
        run=run_dir.name, num_episodes=num_episodes, seed=seed,
        learning_rate=learning_rate, epsilon_start=epsilon_start, epsilon_end=epsilon_end,
        decay_episodes=decay_episodes, updates_per_episode=updates_per_episode,
        gamma=gamma, target_update_interval=target_update_interval,
        hidden_size=hidden_size,
        balanced_replay=balanced_replay, warmup_episodes=warmup_episodes,
        optimizer_updates=updates, validation_runs=len(before),
        before_mean_cells=float(before_cells.mean()), after_mean_cells=float(after_cells.mean()),
        mean_difference_cells=float(differences.mean()), source="computed", notes="",
    )
    (run_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    timings = dict(before_validation_seconds=before_seconds,
                   intermediate_validation_seconds=intermediate_validation_seconds,
                   training_rollout_seconds=rollout_seconds,
                   optimization_with_diagnostics_seconds=optimization_seconds,
                   after_validation_seconds=after_seconds,
                   total_seconds=perf_counter() - started)
    (run_dir / "timing.json").write_text(json.dumps(timings, indent=2) + "\n")

    (run_dir / "COMPLETE").write_text("Candidate training and before/after validation completed.\n")
    print(f"Before training: {before_cells.mean():.1f} cells")
    print(f"After training:  {after_cells.mean():.1f} cells")
    print(f"Mean change:     {differences.mean():+.1f} cells")
    return run_dir


def evaluate_policy(model, device, base_seed=1000000, num_runs=10, *,
                    output_path=None, q_path=None, gamma=1.0,
                    dynamics=None, timings=None, landscapes=None, on_campaign=None):
    if type(num_runs) is not int or num_runs < 1:
        raise ValueError('num_runs must be a positive integer')
    campaigns = [(base_seed + 10*i, dynamics, {}) for i in range(num_runs)]
    if landscapes is not None:
        if not landscapes or num_runs > 1000 or dynamics is not None:
            raise ValueError('Choose landscapes with 1–1000 runs each, without a separate dynamics argument')
        campaigns = [(r['campaign_seed_base'] + 10*i, Landscape(r),
                      dict(landscape=r['id'], family=r['family']))
                     for r in landscapes for i in range(num_runs)]
    was_training = model.training
    model.eval()
    results = []
    q_rows = []
    with tqdm(campaigns, desc="Evaluation", unit="campaign", leave=False,
              disable=not sys.stderr.isatty()) as evaluation:
        for run, (episode_seed, environment, metadata) in enumerate(evaluation):
            transitions, coverage, _ = run_episode(
                model, device, seed=episode_seed, epsilon=0.0,
                dynamics=environment, timings=timings,
            )
            if q_path is not None:
                with torch.no_grad():
                    q_values = [score_state(model, item[0], device)[item[1]].item() for item in transitions]
                    occupied = [len(item[0].cells) for item in transitions]
                returns = np.cumsum([item[2] for item in transitions][::-1])[::-1]
                discounted_returns = []
                value = 0.0
                for transition in reversed(transitions):
                    value = transition[2] + gamma * value
                    discounted_returns.append(value)
                discounted_returns.reverse()
                for decision, (transition, q_value, cells, realized_return) in enumerate(zip(
                        transitions, q_values, occupied, returns)):
                    q_rows.append(dict(
                        **metadata,
                        seed=episode_seed, decision=decision, action=transition[1],
                        cell=json.dumps(transition[0].cells[transition[1]]),
                        occupied_cells=int(cells), remaining_cells=transition[0].total_cells - int(cells),
                        q_value=q_value, bound_excess=q_value - (transition[0].total_cells - cells),
                        reward=transition[2], realized_return=int(realized_return),
                        discounted_return=discounted_returns[decision],
                        done=transition[4], prediction_error=q_value - discounted_returns[decision],
                    ))

            results.append({
                **metadata,
                "seed": episode_seed,
                "final_cells": coverage[-1],
                "coverage": coverage,
            })
            if on_campaign is not None:
                on_campaign('validation')
            if evaluation.disable and ((run + 1) % 10 == 0 or run + 1 == len(campaigns)):
                print(f"Evaluation: {run + 1}/{len(campaigns)}", flush=True)

    if output_path is not None:
        with Path(output_path).open("w", newline="") as handle:
            writer = csv.writer(handle)
            extra = ['landscape', 'family'] if landscapes is not None else []
            writer.writerow(extra + ["seed", "final_cells"] + [f"cells_at_{step}" for step in range(10000, 100001, 10000)])
            writer.writerows((*[item[k] for k in extra], item["seed"], item["final_cells"], *item["coverage"]) for item in results)
    if q_path is not None:
        with Path(q_path).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(q_rows[0]))
            writer.writeheader()
            writer.writerows(q_rows)

    model.train(was_training)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the candidate restart DQN and evaluate it.")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-runs", type=int, default=10)
    parser.add_argument("--validation-seed", type=int, default=1000000)
    parser.add_argument("--validation-episodes", type=int, nargs="*", default=[],
                        help="Intermediate validation episode numbers, including warm-up; final validation is automatic")
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.1)
    parser.add_argument("--decay-episodes", type=int, default=80)
    parser.add_argument("--updates-per-episode", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--target-update-interval", type=int, default=50)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--balanced-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-episodes", type=int, default=16)
    parser.add_argument("--output-root", default="runs/candidate_training")
    parser.add_argument("--run-name")
    parser.add_argument("--device")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = vars(parser.parse_args())
    threads = args.pop("torch_threads")
    if threads < 1:
        parser.error("--torch-threads must be positive")
    torch.set_num_threads(threads)
    train(**args)
