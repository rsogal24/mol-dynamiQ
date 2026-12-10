"""Rerun the five fixed configurations without overwriting older experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


CONFIGURATIONS = {
    "initial_1e-3": (0.001, 10, 1),
    "A": (0.0003, 10, 1),
    "B": (0.0003, 80, 1),
    "C": (0.0003, 10, 4),
    "D": (0.0003, 80, 4),
}


def run_comparison(output_root="runs", workers=5):
    if workers < 1:
        raise ValueError("workers must be positive")
    Path(output_root).mkdir(parents=True, exist_ok=True)
    suite = Path(mkdtemp(prefix="q_audit_", dir=output_root)).resolve()
    print(f"Comparison outputs: {suite}", flush=True)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MPLBACKEND="Agg", MPLCONFIGDIR=str(suite / ".matplotlib"))

    def run_one(name, settings):
        learning_rate, decay, updates = settings
        command = [sys.executable, "-u", "-m", "model.old_artifacts.training",
                   "--output-root", str(suite), "--run-name", name,
                   "--device", "cpu", "--torch-threads", "1",
                   "--learning-rate", str(learning_rate), "--decay-episodes", str(decay),
                   "--updates-per-episode", str(updates)]
        log = suite / f"{name}.log"
        with log.open("w") as handle:
            completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                       env=environment, check=False)
        if (suite / name).exists():
            log.replace(suite / name / "console.log")
        return name, completed.returncode

    with ThreadPoolExecutor(max_workers=min(workers, len(CONFIGURATIONS))) as executor:
        jobs = [executor.submit(run_one, name, settings) for name, settings in CONFIGURATIONS.items()]
        outcomes = dict(future.result() for future in as_completed(jobs))
    (suite / "execution_status.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    summaries = []
    for name in CONFIGURATIONS:
        if outcomes[name] == 0:
            summaries.append(json.loads((suite / name / "validation_summary.json").read_text()))
    if summaries:
        with (suite / "comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    if any(outcomes.values()):
        raise RuntimeError(f"Some runs failed; inspect {suite / 'execution_status.json'}")
    print(f"All five runs completed: {suite / 'comparison.csv'}", flush=True)
    return suite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run_comparison(args.output_root, args.workers)
