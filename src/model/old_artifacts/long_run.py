"""MPS learning-duration diagnostics; run with python -m model.old_artifacts.long_run."""
import argparse
import csv

import torch

from model.old_artifacts.training import train


def summarize(run_dir):
    stages = [(0, run_dir / "validation_before.csv", run_dir / "validation_q_before.csv")]
    stages += [(n, run_dir / f"episode_{n + 16}" / "validation.csv",
                run_dir / f"episode_{n + 16}" / "validation_q.csv") for n in (100, 250, 500)]
    stages.append((1000, run_dir / "validation_after.csv", run_dir / "validation_q_after.csv"))
    rows = []
    for episode, coverage_path, q_path in stages:
        with coverage_path.open() as handle:
            coverage = list(csv.DictReader(handle))
        with q_path.open() as handle:
            predictions = list(csv.DictReader(handle))
        terminal = [r for r in predictions if r["done"] == "True"]
        rows.append(dict(
            learning_episodes=episode,
            mean_cells=sum(int(r["final_cells"]) for r in coverage) / len(coverage),
            terminal_mae=sum(abs(float(r["prediction_error"])) for r in terminal) / len(terminal),
            terminal_q_mean=sum(float(r["q_value"]) for r in terminal) / len(terminal),
            terminal_reward_mean=sum(float(r["reward"]) for r in terminal) / len(terminal),
            q_above_bound_fraction=sum(float(r["bound_excess"]) > 1e-5 for r in predictions) / len(predictions),
        ))
    with (run_dir / "learning_curve.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"Learning episodes={row['learning_episodes']}: cells={row['mean_cells']:.2f}, "
              f"terminal MAE={row['terminal_mae']:.2f}, "
              f"Q above bound={row['q_above_bound_fraction']:.1%}", flush=True)


def main(seed=42):
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is unavailable in this process. Run from a normal Terminal on your Mac; no CPU fallback was started.")
    torch.set_num_threads(1)
    probe = torch.ones(2, device="mps", requires_grad=True)
    probe.square().sum().backward()
    torch.mps.synchronize()
    assert probe.grad.cpu().tolist() == [2.0, 2.0]
    print(f"Starting MPS training replicate: seed={seed}", flush=True)
    run_dir = train(
        num_episodes=1016, warmup_episodes=16, seed=seed, device="mps",
        output_root="runs/mps_long_training", balanced_replay=True,
        learning_rate=3e-4, decay_episodes=10, updates_per_episode=4,
        gamma=1.0, target_update_interval=50, hidden_size=128,
        validation_seed=1_000_000, validation_runs=100,
        validation_episodes=(116, 266, 516),
    )
    summarize(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()
    for seed in args.seeds:
        main(seed=seed)
