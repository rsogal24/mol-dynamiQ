# Frozen landscape dataset v1

These are **landscape instances**, specified by energy functions and parameters. Trajectories are generated on demand. They are not 100 precomputed trajectories or 100 unrelated physical models.

**Completed evaluation:** all three training replicates (42, 20042, 40042), their validation-selected ordinary tests, the separate env_6 evaluations, and both five-method heuristic benchmarks are complete. See the [main results](../../../../README.md#main-results-replicated-landscape-generalization) and [statistical report](../../../../docs/results/2d_replication/REPORT.md). The sections below document the frozen protocol and how to rerun it; local parent checkpoints are required for the MPS continuation commands.

| Family | Training | Validation | Test | Separate family holdout |
|---|---:|---:|---:|---:|
| Double well, varying barrier | 15 | 5 | 5 | 0 |
| Asymmetric double well | 15 | 5 | 5 | 0 |
| Four well | 15 | 5 | 5 | 0 |
| Unequal-barrier four well | 15 | 5 | 5 | 0 |
| Curved channel (`env_6`) | 0 | 0 | 0 | 20 |
| Total | 60 | 20 | 20 | 20 |

The high-barrier double well is a parameter variant of the double-well family. The original env_1–env_5 landscape definitions and notebook results remain separate from this new dataset.

![Twelve examples drawn only from the training split](figs/training_examples.png)

## Generation and separation

`splits_v1.json` freezes the 60/20/20 split, parameters, IDs, and campaign seed bases. `../env_6_holdout/instances.json` freezes the additional family holdout. `checksums_v1.json` identifies both files by SHA-256. Generation uses NumPy seed 20261209; the holdout uses 20261210. Assignment precedes simulation and does not depend on coverage scores.

Every family is sampled across these ranges:

| Parameter | Range |
|---|---|
| Quartic coefficient `barrier`, a | 0.75–1.75 |
| Transverse coefficient `stiffness`, k | 0.6–1.4 |
| Well half-spacing, s | 0.85–1.1 |
| Rotation angle | −π/2 to π/2 |
| Center x and y | −0.15 to 0.15 each |
| Asymmetric tilt magnitude | 0.15–0.45, random sign |
| Unequal-barrier coupling magnitude | 0.10–0.25, random sign |
| Holdout curvature magnitude | 0.40–0.80, random sign |

Within each family, candidates must be at least 0.45 apart in Euclidean range-normalized parameter coordinates. This removes close parameter copies; it does **not** guarantee distinct dynamics or rule out symmetry-equivalent landscapes. The familiar-family test measures generalization within these parameter distributions. The separate curved-channel family measures transfer to an additional functional form. Neither establishes transfer to molecular dynamics.

For centered coordinates X=x−center_x, Y=y−center_y, define u=cos(angle)X+sin(angle)Y and v=−sin(angle)X+cos(angle)Y. With q=u²−s²:

| Family | Energy U |
|---|---|
| Double well | a q² + k v² |
| Asymmetric double well | a q² + k v² + tilt·u |
| Four well | a q² + k(v²−s²)² |
| Unequal-barrier four well | a(1+coupling·v)q² + k(v²−s²)² |
| Curved channel | a q² + k(v−curvature·q)² |

The curved channel bends the low-energy route between two wells. It is a nonlinear deformation of a double well, not a claim of wholly unrelated physics. Analytic gradients include the coordinate rotation. Validation keeps the asymmetric potential bistable and the unequal-barrier quartic coefficient positive throughout the simulation domain. Gradient and trajectory sanity checks are not a timestep-convergence study.

## Using the samples

```python
from environments.landscapes_2d.samples import Landscape, load_split

training_samples = load_split("train")
environment = Landscape(training_samples[0])
trajectory = environment.gen_traj(
    0.0, 0.0, mobility=1.0, dt=0.0005, temperature=0.2,
    n_steps=10000, seed=training_samples[0]["campaign_seed_base"],
)
```

`load_split` accepts `train`, `validation`, or `test`. Loading the family holdout requires the separate `load_holdout()` function. The DQN `run_episode(..., dynamics=environment)` interface consumes these environments. The training loop accepts training and validation landscape lists. Three full mixed-landscape runs and their separate holdout evaluations have now completed.

## Mixed-landscape training on MPS

From a Terminal on the Mac:

```sh
cd /Users/rithiksogal/dyn-rl
./dyn-rl/bin/python -m model.old_artifacts.mixed_landscapes
```

The launcher requires MPS and stops if unavailable. Neural-network operations use MPS; NumPy Langevin integration remains on CPU, with one sequential training loop. It continues the saved seed-40042 checkpoint at episode 1016 (`runs/mps_long_training/dqn_seed40042_krby1kp3/checkpoint.pt`). It retains the learned network weights and starts a fresh optimizer and replay buffer. `--checkpoint PATH` selects another compatible starting checkpoint; `--seed` controls training order and replay randomness.

The fixed initial protocol is:

| Setting | Value |
|---|---|
| Replay warm-up | 60 episodes, one per training landscape, epsilon 1 |
| Learning | 1,200 further episodes; 20 visits per training landscape |
| Landscape order | Shuffle all 60 once per cycle; use fresh per-instance dynamics seeds |
| Epsilon | 1.0 → 0.1 over 600 learning episodes, then 0.1 |
| Learning rate / discount | 0.0003 / 1.0 |
| Optimization | 4 updates per learning episode; batch 32, half terminal transitions |
| Target synchronization | Every 50 optimizer updates |
| Validation | All 20 validation landscapes × 5 fixed seeds, epsilon 0 |
| Validation checkpoints | Initial weights; after 300, 600, 900, and 1,200 learning episodes |
| Checkpoint selection | Highest mean validation coverage across landscapes; earliest on ties |
| Test | Selected checkpoint only, all 20 test landscapes × 20 seeds, epsilon 0 |
| Separate family holdout | env_6 is not loaded or evaluated |

This schedule is a starting experiment, not an established optimum. The initial weights remain a selection candidate, so training is not presumed to improve validation performance. The run comprises 1,260 training campaigns, 500 validation campaigns, and 400 test campaigns, each with 100,000 simulation steps. The test uses no optimizer and starts only after checkpoint selection is saved.

Outputs go to a new `runs/mixed_landscapes/seed40042_*` directory. `plan.json` records the dataset checksum and initial checkpoint. The `training/` directory retains the existing metrics, Q diagnostics, validation CSVs, atomic latest checkpoint, and milestone checkpoints; `training_schedule.csv` records every training landscape and dynamics seed. The suite saves `selection.json`, `selected_checkpoint.pt`, `test.csv`, `test_q.csv`, `test_instances.csv`, `test_summary.json`, and `test_timing.json`. A `COMPLETE` marker means all stages succeeded. Failures stop the run and preserve partial files. Automatic mid-run resume is not implemented; a saved checkpoint can initialize a new run, but that resets optimizer, replay, and schedule and is not an exact resume.

Use training instances for weight updates and validation instances for schedules, checkpoint selection, and hyperparameters. Freeze those choices before evaluating the 20 test instances and env_6. Do not choose a pretrained checkpoint using either test set's performance. Existing env_2–env_5 results that informed development remain exploratory.

All policies receive observed archive information only. Energy functions, gradients, and parameters belong to the simulator; do not add them to the policy observation. The 8×8 grid and 257-element observation remain compatible with existing checkpoints.

## Seeds, budgets, and archive

The fixed campaign uses 100,000 integration steps, ten 10,000-step segments, mobility 1, dt 0.0005, temperature 0.2, reflecting bounds [−2,2]², and initial position [0,0]. Continuous simulation performs the same total integration budget without restarts. Coverage is recorded at every 10,000 steps.

Each instance reserves a disjoint block of 10,000 dynamics seeds. Campaign r starts with `campaign_seed_base + 10*r`; restart segments use offsets 1–9. At most 1,000 campaigns fit a reserved block. Training, validation, test, and holdout seed bases begin at 10, 20, 30, and 40 million respectively. Restart selection uses a separate Python RNG with campaign seed +81. Identical integer seeds across methods pair their simulation streams; different restart decisions still produce different trajectories.

The archive stores the **first observed position per cell** and cumulative visitation counts. This preserves a reproducible restart configuration, but discards within-cell variation and can make policy performance depend on the first representative discovered. Restart initial points are not counted again. A complete campaign records 100,001 positions, including the original initial point once.

## env_6 benchmark

Run from the repository root:

```sh
python -m environments.landscapes_2d.env_6_holdout.benchmark --workers 8 --runs-per-instance 20
```

Each instance is assigned to one worker job. All its methods use the same 20 campaign seeds. The complete run contains 2,000 campaigns and 200 million integration steps. This is CPU simulation; no GPU or learned checkpoint is used.

The methods mirror the existing notebook rules:

- Continuous simulation: no restart.
- Random restart: uniform over occupied cells.
- Least visited: minimum positive count, uniform tie breaking.
- Inverse count: occupied-cell probabilities proportional to 1/count.
- Spatial frontier: choose an occupied cell with the most unvisited cardinal neighbors inside the domain, breaking ties uniformly. With no frontier, ties span all occupied cells.

Every restart uses an archived position. None jumps directly to an unvisited cell or observes the energy landscape. The frontier rule adds the baseline specified in the original research plan.

Each execution creates a unique `env_6_holdout/benchmarks/heuristics_*` directory containing:

- `plan.json`: parameters, seed rules, budgets, source hashes, and failure policy.
- Per-instance `scores.csv`: individual outcomes, coverage progression, simulation time, selection time, and campaign wall time.
- Per-instance `visit_counts.npz`: full visitation grids for every method and seed; `summary.csv` and completion status.
- `instance_summary.csv` and `family_summary.csv`: instance-level and equally weighted family summaries.
- `execution_status.json`, `timing.json`, and a `COMPLETE` marker only after all configured campaigns succeed.

A failed instance retains partial data and an error log. The benchmark fails explicitly; it does not discard failed seeds or replace them with easier runs. Wall times include worker contention and should not be treated as isolated latency measurements. Training cost is absent because this benchmark does not train; policy-selection timing is separate from simulation timing.

Open `../env_6_holdout/sampling baselines.ipynb` after completion. It loads the most recent complete full-family benchmark and writes figures to `env_6_holdout/figs/<benchmark-name>/`, including the reference landscape/trajectory, visitation heatmaps, coverage curves, and boxplots. Each boxplot dot is a **landscape's mean across seeds**, not an independent trajectory sample pooled across landscapes.

The completed frozen DQN comparison uses these exact instance IDs, campaign seeds, budgets, and archive rules. Its analysis accounts for repeated campaigns within landscapes and the three models sharing the same evaluation data. The primary tests use 20 paired landscape means per set, with Holm correction across ten comparisons, and crossed model/landscape bootstrap sensitivity checks. Do not use these observed rankings to tune the model and still describe the same holdout as untouched; future outcome-informed development needs a new final evaluation set.

After freezing the model, run `./dyn-rl/bin/python -m model.old_artifacts.evaluate_holdout` from the repository root in your Mac's Terminal. It uses MPS for inference and CPU for simulation, evaluating all 20 env_6 instances × 20 seeds at the same budget as the saved heuristics. By default it loads the validation-selected checkpoint from the latest **completed** mixed-landscape run and verifies its selection checksum; `--checkpoint PATH` explicitly chooses another frozen checkpoint. It performs no training or checkpoint selection. Outputs go to a new `runs/env_6_holdout/mps_*` directory, reusing the `test.csv`, `test_q.csv`, `test_instances.csv`, `test_summary.json`, and `test_timing.json` formats, with a checkpoint copy, manifest, and completion marker. Run it only once model choices are finalized; subsequent tuning would make these holdout results exploratory.

## Fixed-protocol replication

Run `./dyn-rl/bin/python -m model.old_artifacts.replicate_mixed` in your Mac's Terminal. It checks the dataset and training-source hashes against the completed seed-40042 run, then repeats the same protocol sequentially from the earlier seed-42 and seed-20042 checkpoints. Each replicate selects its checkpoint using validation, evaluates the ordinary test split, and passes that exact selected checkpoint to the env_6 evaluator. It does not select a winning training seed or tune settings from the test results.

The launcher records paths and summaries under `runs/mixed_replication/seeds42_20042_*`. Its `summary.csv` includes all three models, including the existing seed-40042 result; `aggregate.json` reports the mean and SD of model-level scores. These are descriptive summaries of three trained models sharing the same landscapes and evaluation seeds, not 60 independent landscapes. If interrupted, completed stages remain saved in `runs.json`; automatic resume is not implemented.

The ordinary test-split heuristic comparison reuses the same worker and policy helpers:

```sh
./dyn-rl/bin/python -m environments.landscapes_2d.env_6_holdout.benchmark --split test --workers 8 --runs-per-instance 20
```

Despite the shared module's location in env_6, `--split test` loads only the 20 ordinary test landscapes. It runs all five methods on their exact test campaign seeds and budgets, and saves results under `datasets/benchmarks/test/heuristics_*`. This comparison is a final evaluation, not a way to adjust training or validate the test set itself.

## Reproducibility checks

`python -m unittest discover -s tests -v` checks regeneration, split separation, checksums, gradients, unchanged default dynamics, policy eligibility, frontier behavior, and campaign accounting. The generator refuses to overwrite existing v1 manifests. Any deliberate distribution change requires a new dataset version and explicit provenance.

The commands above reproduce the archived fixed-grid model. Active `model.training` now uses the candidate model; the reported dataset results do not describe that new architecture. The frozen checksum manifest retains its historical `env_6/instances.json` key; the file now resides in `env_6_holdout/`.
