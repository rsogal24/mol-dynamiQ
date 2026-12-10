# mol-dynamiQ

**Learning where to restart a simulation under a fixed exploration budget.**

**New landscape dataset:** [Frozen 60/20/20 splits and env_6 family holdout](src/environments/landscapes_2d/datasets/README.md) define 100 familiar-family instances plus 20 separate curved-channel holdouts, with a reproducible five-method heuristic benchmark. Run `python -m model.mixed_landscapes` on MPS to continue pretrained weights, select on validation, and evaluate the frozen selection on the test split. This launcher is prepared; full mixed-landscape training and DQN evaluation on env_6 have not been run here.

mol-dynamiQ is a research prototype investigating reinforcement learning for adaptive restart selection. A Deep Q-Network (DQN) observes an archive of previously visited locations, chooses an existing configuration from which to restart, and receives reward for discovering new regions during the subsequent simulation segment.

**Status:** the repository implements a two-dimensional toy environment, four conventional sampling methods, and a basic DQN training loop. Saved baseline experiments are available. Held-out DQN performance, generalization across landscapes, and molecular dynamics applications have **not** been established. This README describes both the current implementation and the experimental requirements for the intended research artifact; planned work is labeled explicitly.

## Abstract

Adaptive sampling allocates simulation effort by repeatedly selecting restart configurations from previously observed trajectories. Visitation-based strategies favor underexplored regions, but historical frequency alone need not identify configurations with the greatest future exploration value. mol-dynamiQ tests whether a learned value function can use spatial observations, visitation history, and remaining simulation budget to improve coverage relative to conventional restart rules. The initial setting is a bounded, stochastic double-well landscape with a discrete spatial archive and an identical integration-step budget for every method. The primary outcome is final grid coverage, supplemented by coverage progression and separate accounting of training, policy inference, and simulation costs. Existing experiments compare continuous simulation, uniform random restart, strict least-visited restart, and inverse-count restart. The central learned-policy hypothesis remains untested. The intended outcome is a reproducible software artifact that remains useful whether the learned policy succeeds or conventional heuristics remain competitive.

## 1. Research question and goals

> Can a learned restart policy discover more distinct regions than conventional sampling strategies at the same simulation budget, and does that advantage persist on unseen landscapes after accounting for computational cost?

### Primary hypothesis

A policy trained to estimate the expected future exploration value of restart locations may outperform rules based only on historical visitation frequency. For example, a rarely visited cell could lie in a confined region, while a more frequently visited cell could provide access to several unexplored regions. Learning to distinguish these situations is the proposed benefit, not an assumed result.

### Research objectives

1. **Learn useful restart decisions.** Train a DQN to maximize newly discovered grid cells over a finite simulation campaign.
2. **Establish competitive comparisons.** Compare against continuous simulation, random restart, strict least-visited sampling, inverse-count sampling, and a spatial frontier heuristic.
3. **Measure generalization.** Separate performance on new stochastic trajectories from performance on unseen landscape instances and unseen landscape families.
4. **Account for cost.** Report equal-budget coverage alongside training cost, inference overhead, and end-to-end runtime.
5. **Explain behavior and failure.** Examine which archive features help, when simple heuristics suffice, and how results depend on discretization and landscape difficulty.
6. **Release a reproducible artifact.** Provide an installable package, trained checkpoint, benchmark environments, conventional baselines, visualization utilities, and documented evaluation results.

The scientific contribution sought is evidence about **when learned restart selection is useful**. Implementing DQN alone does not establish algorithmic novelty. A reproducible negative result is a valid outcome.

## 2. Current implementation and planned deliverables

| Component | Current status |
|---|---|
| Double-well landscape and analytic gradient | Implemented |
| Overdamped stochastic dynamics with reflecting boundaries | Implemented |
| Grid archive, visit counts, representative positions | Implemented |
| Continuous, random, least-visited, and inverse-count baselines | Implemented in the benchmark notebook |
| Trajectory plots, visitation heatmaps, boxplots with individual runs | Implemented |
| Repeated baseline campaigns and paired permutation analysis | Saved exploratory results for 100 runs per method |
| DQN, replay memory, target network, masked actions, weight updates | Implemented |
| Installable source package | Packaging defined in `pyproject.toml` |
| Checkpoint saving and per-episode CSV metrics | Implemented; generated locally by training |
| Validated trained policy and held-out DQN benchmark | Planned; not currently supplied |
| Spatial frontier baseline | Planned |
| Multiple landscape families and frozen train/validation/test splits | Planned |
| Per-run timing, source hashes, uniform results, Q diagnostics | Implemented for the local comparison suite; comprehensive failure accounting remains planned |
| Real molecular dynamics evaluation | Future validation stage |

## 3. Toy simulation environment

### 3.1 Energy landscape

The current environment uses the dimensionless potential

$$
U(x,y)=(x^2-1)^2+\frac{1}{2}y^2,
\qquad
\nabla U(x,y)=\begin{bmatrix}4x(x^2-1)\\y\end{bmatrix}.
$$

There are two minima at $(-1,0)$ and $(1,0)$, each with energy zero, and a saddle at $(0,0)$ with energy one. These features make the landscape useful for inspecting confinement, noise-driven exploration, and movement between wells. It is an analytic test system, not a protein force field.

### 3.2 Dynamics and boundaries

Each integration step uses an Euler–Maruyama discretization of overdamped Langevin dynamics:

$$
\mathbf{x}_{t+1}=\mathcal{R}\left[
\mathbf{x}_t-\mu\nabla U(\mathbf{x}_t)\Delta t
+\sqrt{2\mu T\Delta t}\,\boldsymbol{\xi}_t
\right],
\qquad \boldsymbol{\xi}_t\sim\mathcal{N}(\mathbf{0},I_2).
$$

Here $\mu$ is mobility, $T$ is dimensionless noise temperature, and $\mathcal{R}$ reflects each coordinate into the bounded domain. Reflection folds overshoots back into the interval, including overshoots spanning multiple boundaries. The resulting process depends on this boundary convention and on the finite timestep.

| Setting | Current value |
|---|---:|
| Domain | $[-2,2]^2$ |
| Initial position | $(0,0)$ |
| Mobility $\mu$ | 1.0 |
| Timestep $\Delta t$ | 0.0005 |
| Temperature $T$ | 0.2 |
| Grid | $8\times8$ cells |
| Cell width | 0.5 |
| Simulation budget $B$ per campaign | 100,000 integration steps |
| Segment length $L$ | 10,000 integration steps |
| Initial segment | 10,000 steps, charged to the budget |
| Adaptive decisions | Nine restarts after the initial segment |

The simulator uses the analytic gradient to generate dynamics. The policy receives **neither the full energy landscape nor its gradient, basin labels, or information about unvisited configurations**. Full landscape contours are used only for visualization.

### 3.3 Archive and coverage

Each cell $c$ stores a visitation count $N(c)$ and the first position observed in that cell, $\mathbf{p}(c)$. Grid rows correspond to $y$ and columns to $x$. A point on the upper domain boundary is assigned to the last cell.

The occupied set, coverage count, and normalized coverage are

$$
\mathcal{A}=\{c:N(c)>0\},\qquad C=|\mathcal{A}|,\qquad \mathrm{coverage}=C/64.
$$

Coverage measures exploration under this particular spatial discretization. It does not measure the fraction of physically relevant conformations discovered, and visiting high-energy cells can increase it. The bounded grid contains cells that may be very unlikely to visit at the chosen temperature.

**Accounting convention:** the initial trajectory contributes 10,001 recorded positions. Each subsequent segment contributes its 10,000 new positions; its starting point is already archived and is excluded from recounting. Consequently, a completed campaign contains 100,000 integration steps and 100,001 counted positions, whether it uses restarts or continuous simulation.

**Representative-position limitation:** retaining one first-seen position per cell reduces storage and gives all restart policies the same candidates, but discards within-cell diversity. Two configurations in the same cell can have different future exploration value. The representation also depends on discovery order. Grid resolution and representative-selection rules therefore require sensitivity analysis.

## 4. Adaptive restart formulation

One RL action selects a restart cell and launches an entire 10,000-step segment. It does not select an individual integration-step displacement or modify the simulator's forces.

```mermaid
flowchart TD
    A["Initialize at origin"] --> B["Simulate initial 10,000 steps"]
    B --> C["Archive counts and representative positions"]
    C --> D["Build observation and occupied-cell mask"]
    D --> E["Policy selects an occupied cell"]
    E --> F["Restart from its stored position"]
    F --> G["Simulate another 10,000 steps"]
    G --> H["Update archive, coverage, and remaining budget"]
    H --> I{"Budget exhausted?"}
    I -- No --> D
    I -- Yes --> J["Report final coverage and coverage progression"]
```

Every restart begins at a previously observed configuration. Unvisited cells are exploration targets, not valid restart actions. Restart jumps are artificial discontinuities: segments remain separate trajectories, and any future basin-transition metric must count only transitions occurring within continuous simulated dynamics.

### 4.1 Observation

The network receives a float32 tensor with shape `[batch_size, 257]`. For one decision, the shape is `[1, 257]`.

| Feature block, in concatenation order | Size | Current encoding |
|---|---:|---|
| Visit counts | 64 | $\log(1+N(c))/\log(100001+1)$ |
| Occupancy mask | 64 | 1 if visited, otherwise 0 |
| Representative coordinates | 128 | Flattened $(x,y)$ positions divided by 2 |
| Remaining budget | 1 | $(B-\mathrm{steps\ used})/B$ |

The occupancy mask distinguishes missing representatives from a legitimate coordinate such as the origin. Remaining budget lets the policy distinguish decisions early in the campaign from decisions near termination. Counts summarize visitation history; they do not retain the full trajectory history.

This observation is a compressed history representation. Its sufficiency across diverse, unknown landscapes has not been established. The current coordinate and count normalization constants are specific to the bounded, 100,000-step experiment.

### 4.2 Actions and masking

The DQN produces 64 Q-values, one for each grid cell. An action index maps to a cell through `row, column = divmod(action, GRID_SIZE)`. The simulator restarts from the archived position in that cell.

For greedy selection, Q-values of unvisited cells are replaced with negative infinity before taking the maximum. During epsilon-greedy exploration, random actions are sampled uniformly from occupied cells only. The same validity rule is applied to next-state actions in the learning target.

Masking constrains the available actions; it does not assign an exploration reward to occupied or unoccupied cells.

### 4.3 Reward and objective

The reward for restart decision $k$ is the number of cells newly discovered by its segment:

$$
r_k=C_{k+1}-C_k.
$$

With an undiscounted finite horizon, $\gamma=1$, the cumulative reward telescopes:

$$
\sum_{k=0}^{K-1}r_k=C_K-C_0,\qquad K=9,
$$

where $C_0$ is coverage after the common initial segment and $C_K$ is final coverage. Maximizing expected return therefore maximizes expected final coverage for a given initial-segment distribution. The policy receives no reward credit for the initial segment, which precedes its first decision.

A constant penalty per integration step would add the same total penalty to every successfully completed fixed-budget campaign. It is omitted. This argument does not automatically apply to failed or variable-budget episodes; their treatment must be specified separately.

## 5. DQN learning procedure

The network is a multilayer perceptron:

```text
257 observation features → Linear(128) → ReLU → Linear(128) → ReLU → Linear(64)
```

Outputs are predicted returns, not probabilities. The final layer has no softmax. Replay memory stores `(state, action, reward, next_state, done)` tuples.

Both hidden layers default to width 128. Use `--hidden-size 256` to test wider layers while keeping the input and action dimensions unchanged. The chosen width is saved in the configuration, checkpoint, and validation summary.

The current implementation uses Double DQN. The online network selects the best valid next action, $a^*=\arg\max_{a'\in\mathcal{A}(o_{k+1})}Q_\theta(o_{k+1},a')$, and the target network evaluates it:

$$
y_k=\begin{cases}
r_k,&\text{if terminal},\\
r_k+\gamma Q_{\bar\theta}(o_{k+1},a^*),&\text{otherwise}.
\end{cases}
$$

The online network $Q_\theta$ is optimized using Smooth L1 loss between $Q_\theta(o_k,a_k)$ and $y_k$. Only the prediction for the action actually taken is gathered for each transition. Targets are calculated without gradients using the frozen target network $Q_{\bar\theta}$. Terminal transitions have zero future value and are not bootstrapped.

```mermaid
flowchart LR
    A["Campaign with epsilon-greedy policy"] --> B["Replay memory: observed transitions"]
    B --> C["Sample minibatch"]
    C --> D["Online network: Q for chosen action"]
    C --> E["Target network evaluates the online network's best valid next action"]
    E --> F["Reward plus future value; terminal target is reward"]
    D --> G["Smooth L1 loss"]
    F --> G
    G --> H["Backpropagate, clip gradients, Adam update"]
    H --> A
    H -. "Periodic weight copy" .-> E
```

### Current training demonstration

| Hyperparameter or behavior | Current implementation |
|---|---|
| Training episodes | 100 |
| Simulation steps per episode | 100,000 |
| Total training simulation steps | 10,000,000, excluding validation |
| Transitions per episode | Nine |
| Replay capacity | 10,000 transitions |
| Minibatch size | 32 |
| Optimizer | Adam, default learning rate 0.0003; configurable |
| Discount factor | 1.0 by default; configurable with `--gamma` |
| Loss | Smooth L1 |
| Gradient norm limit | 10 |
| Exploration | Linear decay from 1.0 to 0.1 by episode ten by default; endpoints and duration configurable |
| Update schedule | Configurable minibatches per episode (default one), once replay contains at least 32 transitions |
| Target synchronization | Hard copy every five optimizer updates by default; configurable |
| Episode seed | `42 + 10 * episode_index` |
| Device selection | CUDA, otherwise MPS, otherwise CPU |

The default run collects 900 transitions and performs 97 optimizer updates. It also runs 100 greedy validation campaigns before training and another 100 afterward, using the same validation base seeds 2000, 2010, ..., 2990. Training plus validation consumes 30 million integration steps. These runs do not establish convergence or cross-landscape generalization. Training seeds overlap the earlier exploratory baseline seeds, which must not be presented as held-out test seeds.

## 6. Conventional sampling baselines

All implemented methods use the same dynamics, initial position, grid, and 100,000-step simulation budget. Restart methods share the same archive semantics and segment length.

| Method | Selection rule | Purpose |
|---|---|---|
| Continuous simulation | Run one uninterrupted 100,000-step trajectory | Measure exploration without restart intervention |
| Random restart | Uniformly sample an occupied cell | Isolate the benefit of restarting without a count preference |
| Strict least-visited | Select a cell with the smallest positive count; break ties randomly | Favor the least sampled available region |
| Inverse-count restart | Sample occupied cells with probability proportional to $1/N(c)$ | Favor low counts while retaining stochastic diversity |
| Spatial frontier, planned | Favor occupied cells adjacent to unvisited cells | Test whether local geometry explains a learned-policy advantage |

For inverse-count restart,

$$
P(c)=\frac{N(c)^{-1}}{\sum_{j\in\mathcal{A}}N(j)^{-1}},\qquad c\in\mathcal{A}.
$$

The method samples from this distribution; it does not always choose its maximum. Uniform sampling over occupied cells also differs from uniform sampling over recorded frames, which would favor highly visited cells.

The frontier baseline's adjacency, scoring, and tie-breaking conventions must be frozen before final comparisons. It must use the observed occupancy map rather than hidden landscape information.

## 7. Exploratory baseline results

The following values are transcribed from the saved outputs of [the baseline notebook](src/environments/landscapes_2d/env_1/sampling%20baselines.ipynb). They describe **100 campaigns per method on one fixed double-well landscape**. Each campaign uses 100,000 integration steps. The reported spread is sample standard deviation across runs, not a confidence interval.

| Method | Final unique cells, mean ± SD, out of 64 |
|---|---:|
| Continuous simulation | 21.4 ± 5.0 |
| Random restart | 26.6 ± 5.2 |
| Strict least-visited | 28.7 ± 4.3 |
| Inverse-count restart | 28.6 ± 4.1 |
| DQN | Not yet evaluated |
| Spatial frontier | Not yet implemented |

![Final unique cells visited after 100,000 integration steps for four methods, with one dot per campaign.](src/environments/landscapes_2d/env_1/fig/langevin_final_coverage_boxplot.png)

*Each dot represents one complete campaign. Boxes show the interquartile range and median; whiskers use the standard 1.5-IQR convention. Individual dots retain observations beyond the whiskers.*

### Statistical analysis recorded in the notebook

Runs are aligned by seed before comparison. The notebook performs an omnibus permutation test by shuffling method labels within seed blocks, followed by two-sided paired sign-flip tests for all six method pairs. Holm correction controls the family of six pairwise comparisons under the tests' assumptions. With 100 runs, the implementation uses 99,999 Monte Carlo permutations and a plus-one correction.

| Pairwise comparison | Mean difference in cells | Holm-adjusted p-value |
|---|---:|---:|
| Random − continuous | +5.3 | 0.00006 |
| Random − least-visited | −2.1 | 0.00039 |
| Random − inverse-count | −2.0 | 0.00194 |
| Continuous − least-visited | −7.4 | 0.00006 |
| Continuous − inverse-count | −7.3 | 0.00006 |
| Least-visited − inverse-count | +0.1 | 0.82357 |

Differences are computed from the unrounded observations. The omnibus p-value is 0.00001, the minimum resolution of this Monte Carlo calculation. Permutation inference relies on exchangeability of method labels within seed blocks under the null; matching seed labels alone does not guarantee that assumption. These are exploratory analyses conducted during method development.

The results favor count-based restart methods in this setting. They do not establish that the two count-based methods are equivalent, that either is universally optimal, or that a DQN will outperform them. These runs vary stochastic seeds, not landscape structure, and therefore provide no evidence of cross-landscape generalization.

## 8. Evaluation protocol for the research release

**This section specifies planned requirements, not completed experiments.**

### 8.1 Splits and generalization

Define landscape distributions, initial-state distributions, seed lists, budgets, segment lengths, temperatures, and grid settings before final evaluation. Separate three questions:

| Evaluation level | What is held out? | Supported claim if successful |
|---|---|---|
| New stochastic realizations | Dynamics and selection seeds on known landscapes | Robustness to trajectory randomness |
| New landscape instances | Landscape parameters within a specified family | Generalization within that distribution |
| New landscape families | Qualitatively different geometries or barrier structures | Broader transfer under the tested conditions |

Training landscapes generate replay data. Validation landscapes support hyperparameter and checkpoint selection. Test landscapes remain untouched until the protocol is frozen; test results must not feed back into tuning. Use multiple independently trained DQNs to quantify training variability in addition to evaluation-trajectory variability.

### 8.2 Endpoints and fair comparisons

- **Primary endpoint:** final grid coverage at the same integration-step budget, including the initial segment.
- **Progression:** coverage at common simulation checkpoints, currently every 10,000 steps. A prespecified area under the coverage curve can summarize exploration speed as a secondary endpoint.
- **Information parity:** all restart methods have access to the same observed archive and remaining budget. No method receives oracle basin identities, unseen energies, or unvisited restart coordinates.
- **Archive parity:** share grid boundaries, representative-selection rules, and counting conventions.
- **Policy evaluation:** freeze network weights and the evaluation exploration rule; do not silently train on test campaigns.
- **Uncertainty:** report per-run values, effect sizes, and confidence intervals, preserving paired seed blocks where appropriate. Account for landscape-level and training-seed variability rather than treating trajectory frames as independent samples.
- **Transitions:** if basin transitions are introduced, count only changes within simulated segments and specify basin definitions before analysis.

The present baseline schedule uses base seed `42 + 10 * run_index` for run indices 0–99. Restart segments use that seed and the following nine integers; selection uses a separate RNG with seed `base_seed + 81`. Continuous simulation uses one uninterrupted RNG stream. Thus methods share the initial trajectory for a matched base seed, but continuous and restarted campaigns do not share an identical noise sequence after the initial segment.

### 8.3 Computational cost

Equal simulation-step budgets isolate sampling behavior in the toy environment. They do not imply equal wall-clock cost, especially when training is included. Report these quantities separately:

| Cost | Required accounting |
|---|---|
| Training data generation | Total integration steps and runtime over all training campaigns |
| Network optimization | Optimizer time, update count, hardware, and memory use |
| Selection and inference | Observation construction, archive handling, heuristic selection or network inference |
| Evaluation dynamics | Integration steps and simulator runtime per campaign |
| End-to-end evaluation | Complete campaign runtime, including selection and bookkeeping |
| Total research cost | Training, tuning, failed attempts, and evaluation; state any amortization assumptions |

Disable plotting during timing and record software versions and hardware. Report accelerator synchronization conventions when timing GPU work. The local comparison suite records phase timings, including combined simulation/selection time and optimization with diagnostic overhead; inference-only timing and comprehensive cost reports remain planned. Modal or cluster execution is a deployment option, not an experimental result or a configured workflow in this repository.

### 8.4 Failed episodes

Currently, invalid positions and nonfinite dynamics can raise exceptions, and optimization rejects a nonfinite loss. There is no campaign-level recovery or persisted failure ledger; an exception stops the current execution.

For final evaluation, the intended policy is to retain every attempted campaign in the record, log its seed and failure reason, charge the computation actually consumed, and report failure rates by method. Completed-run coverage alone must not silently exclude unsuccessful attempts. The aggregate treatment of incomplete campaigns must be frozen before testing, with a clearly labeled failure-sensitive analysis; incomplete campaigns cannot be described as having completed the full budget. Infrastructure retries must be logged separately from algorithmic failures. Implementing and verifying this handling remains a release requirement.

### 8.5 Sensitivity studies and ablations

| Study | Question |
|---|---|
| Grid resolution | Does an apparent improvement survive a different discretization? |
| Barrier height, well arrangement, and bottlenecks | Does the policy learn useful exploration behavior beyond one geometry? |
| Segment length and campaign budget | When is restarting useful, and how does the decision horizon matter? |
| Temperature and integration timestep | Are findings robust to noise level and numerical resolution? |
| Representative selection | How much does the first-position archive constrain performance? |
| Count, coordinate, and budget feature ablations | Which observation components contribute to performance? |
| Untrained DQN and conventional baselines | Is a gain attributable to learning rather than architecture or restart access? |

Grid-resolution changes alter both the metric and the current network dimensions. Cross-resolution transfer is not automatic. Prespecify the number of runs and comparisons instead of adding seeds only until a desired significance threshold is reached.

## 9. Installation and use


Python 3.10 or newer is declared in the package metadata. From the repository root, create an environment and install the package and development requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements.txt
```

If using an existing environment, activate it instead of creating another. Core package dependencies are NumPy, Matplotlib, and PyTorch. The development requirements also include pytest, Gymnasium, and Modal; the current toy simulator does not require Gymnasium or remote execution. Versions are not locked yet, so a final benchmark release must capture a tested dependency environment.

### Run the DQN training demonstration

```bash
python -m model.training
```

Run it as a module so imports resolve through the installed package. This executes the training and before/after validation campaigns described above and prints one summary per training episode: coverage, epsilon, replay size, update count, and loss (or `warming up`). Each invocation creates a unique `runs/dqn_seed42_<suffix>/` directory relative to the working directory, protecting previous runs from overwriting. Generated runs are ignored by Git.

Change the tuning parameters without editing the loop:

```bash
# Reference configuration
python -m model.training --learning-rate 0.0003 --decay-episodes 10 --updates-per-episode 1

# Change only epsilon decay
python -m model.training --learning-rate 0.0003 --decay-episodes 80 --updates-per-episode 1

# Change only updates per episode
python -m model.training --learning-rate 0.0003 --decay-episodes 10 --updates-per-episode 4
```

`--epsilon-start` and `--epsilon-end` default to 1.0 and 0.1. `--decay-episodes` specifies the episode at which epsilon reaches its final value, counting the first episode as one; it must be at least two. Additional updates resample replay batches without generating extra trajectories. Loss is averaged over that episode's updates. `--target-update-interval` counts optimizer updates, with a default of five. `--gamma 0` disables future-value bootstrapping for diagnosis and changes the objective to immediate segment reward; the default `--gamma 1` retains the final-coverage objective. Validation Q files retain undiscounted `realized_return` and add `discounted_return` for comparison with the chosen gamma. Use `python -m model.training --help` to list the flags. These arguments are also available as keyword parameters to `train()`.

`--balanced-replay --warmup-episodes 16` samples 16 terminal and 16 nonterminal transitions per batch, without replacement within either group. Warm-up campaigns use entirely random restart selection and perform no optimizer updates; epsilon decay begins after warm-up. The total episode count includes warm-up. Use the same warm-up in the ordinary-replay control; for 100 learning campaigns after 16 warm-up campaigns, call `train(num_episodes=116, warmup_episodes=16, ...)`. Both runs record a warm-up replay hash so their initial experience can be compared. Balancing deliberately changes the weighting of terminal examples; it is an experimental option, not a validated default.

- `config.json`: training episode count, base seed, learning rate, epsilon endpoints and decay duration, updates per episode, batch size, and target-copy interval. The same dictionary is stored as `training_config` in the checkpoint.
- `validation.csv`: per-seed final coverage before and after training, plus after-minus-before differences; written after validation completes.
- `validation_summary.json`: unrounded validation means and their difference, with run settings. The comparison suite aggregates these after its jobs finish, avoiding concurrent writes to a shared CSV. Standalone runs do not modify the historical `runs/comparison.csv`.
- `validation_before.csv` and `validation_after.csv`: coverage progression and final coverage for each validation seed.
- `q_diagnostics.csv`: prediction/target statistics, remaining-cell-bound violations, and terminal prediction error for every optimizer update.
- `validation_q_before.csv` and `validation_q_after.csv`: per-decision Q-values and realized remaining returns during greedy validation.
- `timing.json`: evaluation, rollout, optimization, and total wall-clock timings.

- `metrics.csv`: one row per completed episode, containing the dynamics seed, epsilon, initial/final cell counts, final coverage fraction, total reward, episode/cumulative integration steps, loss, replay size, and optimizer-update count. Loss is blank during replay warmup. Coverage and reward describe the rollout before that episode's optimizer update.
- `checkpoint.pt`: latest completed episode's weights after its optimizer update, together with network dimensions, seed, episode number, cumulative simulation steps, and update count. A temporary file is replaced atomically so an interrupted save preserves the preceding checkpoint. The checkpoint's episode number identifies the saved weights if the CSV extends beyond it after a failed save.

To rerun the initial `1e-3` configuration and A–D into identically structured folders, use `python -m model.compare_runs --workers 5`. See the [Q-value audit guide](docs/q_value_audit.md) for the exact configurations, file schema, and interpretation. Each suite uses a fresh output directory and preserves earlier runs.

Reload a checkpoint for inference using its printed run directory:

```python
import torch
from model.model import DQN

checkpoint = torch.load("runs/dqn_seed42_<suffix>/checkpoint.pt",
                        map_location="cpu", weights_only=True)
model = DQN(**checkpoint["model_kwargs"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
model.requires_grad_(False)
```

These are inference checkpoints, not exact training-resumption snapshots: optimizer state, replay memory, target weights, and RNG states are not stored. For a different episode count, call `train(num_episodes=..., seed=..., output_root=...)` from `model.training`; changing episode count does not automatically change the epsilon decay duration. Keep all training dynamics-seed blocks separate from validation seeds 2000–2999 when increasing training length or changing its seed. A decreasing loss alone does not establish better exploration.

### Local GPU duration diagnostic

For the local M4 GPU duration diagnostic, run `python -m model.long_run` from a normal macOS Terminal. It requires working PyTorch MPS access and exits if the GPU is unavailable. The run uses balanced Double DQN, 16 random warm-up campaigns, 1,000 learning campaigns, four updates per learning campaign, and otherwise the settings from the online replay comparison. Training uses dynamics seeds 42–10201; validation uses 1000000–1000999. This is one training replicate on the existing landscape, with a new validation seed set; its scores are not directly paired with the previous CPU experiment.

To add two MPS training replicates, use `python -m model.long_run --seeds 20042 40042`. They run sequentially, use the same validation campaigns, and write separate unique run directories. Their training dynamics seed ranges are 20042–30201 and 40042–50201, respectively. The default invocation still runs seed 42.

Results go to a unique directory under `runs/mps_long_training/`. In addition to the standard outputs, `episode_116/`, `episode_266/`, and `episode_516/` contain weights and validation results after 100, 250, and 500 learning campaigns. The final weights and validation cover 1,000 learning campaigns. `learning_curve.csv` summarizes coverage, terminal prediction error, and Q-bound violations at each evaluation. The generic `train(validation_episodes=(...))` argument counts completed campaigns **including warm-up**; the final evaluation is automatic. Intermediate evaluation time is recorded separately. Trajectory simulation still runs on the CPU, so this small model may receive little GPU speedup. Checkpoints support inference, not exact training resumption.

### Open the baseline experiments

Jupyter is optional and is not declared as a core package dependency:

```bash
python -m pip install notebook ipykernel
python -m notebook "src/environments/landscapes_2d/env_1/sampling baselines.ipynb"
```

Select the kernel associated with the installed environment, then run cells in order. The four repeated-method blocks default to 100 campaigns each: together they simulate 40 million integration steps, excluding single-run demonstrations. Repeated campaigns disable plotting. Single-run plots and the comparative boxplot are produced by their respective cells; some plot filenames are reused, so rerunning can replace figures.

### Run the existing tests

```bash
python -m pytest tests/test_q_audit.py -q
```

The audit tests check that diagnostics preserve weight updates and action masking, terminal statistics handle missing terminal samples correctly, and completed runs share the same saved files and paired validation seeds. Synthetic episodes keep output tests inexpensive. They do not establish scientific performance or generalization.

### Evaluate the frozen model on the four new landscapes

```bash
python -m model.evaluate_landscapes --workers 4 --num-runs 100 --base-seed 42
```

Each landscape (`env_2` through `env_5`) runs in its own subprocess. Each process
uses one CPU thread and the same frozen checkpoint, with no training or random
policy exploration. By default, the script selects the most recently saved
`runs/mps_long_training/dqn_seed*/checkpoint.pt`; copied evaluations and milestone
subdirectories are excluded. To choose an exact model, pass `--checkpoint PATH`.
At the time of adding this command, the latest original checkpoint is
`runs/mps_long_training/dqn_seed40042_krby1kp3/checkpoint.pt` (episode 1016).

The default 100 campaign seeds are `42, 52, ..., 1032`, matching the new heuristic
notebooks. Each campaign uses 100,000 simulation steps: 10,000 initial steps and
nine restart segments. Coverage is recorded every 10,000 steps. Comparisons also
require the same landscape definitions and simulation settings; matching seeds
alone does not establish a fair comparison. These are evaluations on new
landscapes, not further training on them.

Every invocation creates a unique `runs/landscape_evaluation_*/` directory:

- `manifest.json` and `checkpoint.pt`: frozen weights, original path, hash, seeds,
  simulation settings, training metadata, and evaluation source hashes.
- `env_*/coverage.csv`, `q_diagnostics.csv`, `summary.json`, `timing.json`, and
  `console.log`: identical outputs for each landscape, with the worker PID recorded.
- `summary.csv`, `execution_status.json`, and `timing.json`: combined means and
  standard deviations, worker outcomes, and overall elapsed time.

Simulation time and policy selection time are measured separately. Policy
selection includes observation construction, neural inference, and action
masking. Training costs are not incurred again. A failed worker marks the suite
incomplete; failed campaigns are not silently replaced or dropped. For a short
execution check, use `--num-runs 1`; this cannot estimate performance variability.
No heuristic campaigns are rerun by this command.

## 10. Repository layout

```text
mol-dynamiQ/
├── README.md
├── pyproject.toml                 # Source-package metadata
├── requirements.txt               # Development requirements
├── src/
│   ├── environments/
│   │   └── landscapes_2d/env_1/
│   │       ├── landscapes.py      # Energy, gradient, landscape plot
│   │       ├── dynamics.py        # Integration, reflection, archive, plots
│   │       ├── sampling baselines.ipynb
│   │       └── fig/               # Saved experiment figures
│   └── model/
│       ├── model.py               # DQN, Transition, ReplayMemory
│       ├── data_prep.py           # Observation tensor and device selection
│       └── training.py            # Episodes, action selection, DQN updates
└── tests/
    └── test_training.py
```

Training defaults to `env_1`. Evaluation can explicitly select the dynamics module
for `env_2` through `env_5`, which share the trained grid, coordinate bounds, and
simulation settings. This interface supports the current toy landscapes; it is
not a general molecular simulator.

## 11. Roadmap and release criteria

| Stage | Work | Evidence required to advance |
|---|---|---|
| 1. Toy mechanics | Dynamics, archive, conventional methods, DQN updates | Correct accounting, valid actions, finite losses, reproducible runs; basic implementation is present |
| 2. Controlled DQN comparison | Adequate training, checkpointing, frontier baseline, frozen evaluation | Replicated comparisons against all baselines with uncertainty and cost reporting |
| 3. Landscape generalization | Multiple 2D instances and families; complexity and grid studies | Independent test landscapes and explicit analysis of failures |
| 4. Dimensional extension | Selected 3D toy problems and an appropriate representation | Evidence that behavior survives the change in dimensionality |
| 5. Molecular pilot | A small real MD system, then a justified set of protein systems | Valid restart states, fair MD budgets, task-relevant metrics, independent validation |
| 6. Research release | Package, checkpoint, benchmark definitions, figures, result exports | Reproducible documented findings, including negative results |

Moving to higher dimensions is an empirical milestone, not a fixed number of completed landscapes. The initial release prioritizes a small, understandable adaptive-exploration artifact rather than a comprehensive molecular simulation platform.

## 12. Scope and limitations

- **No demonstrated learned-policy advantage yet.** The existing results compare conventional methods only.
- **No validated MD acceleration.** Two-dimensional overdamped toy dynamics do not establish improvements for atomistic protein simulations.
- **No thermodynamic or kinetic accuracy claim.** Restart-biased visitation counts are not automatically equilibrium populations, and restart discontinuities cannot be interpreted as physical transitions.
- **No cross-protein transfer claim.** Different proteins require appropriate representations, restart state handling, and independent benchmarks.
- **No automatic reuse of the toy integrator for proteins.** Real MD may require velocities, constraints, thermostat state, force fields, solvent, and a dedicated simulation engine. The restart-selection idea can transfer independently of this integrator.
- **Finite recorded trajectories are insufficient for unrestricted adaptive exploration.** An offline dataset only contains its recorded outcomes; arbitrary new continuations require a simulator or a separately validated transition model. Offline replay results must be distinguished from prospective MD experiments.
- **One landscape cannot establish generalization.** Current coverage depends on grid design, bounds, temperature, timestep, initial position, and archive semantics.

The artifact should remain useful if DQN fails to beat least-visited or inverse-count sampling. In that case, the benchmark, reusable baselines, and documented failure conditions are deliverables in their own right.

## 13. Research context

The learning machinery follows the DQN approach of combining a neural action-value function with replay and a target network. See Mnih et al., *Human-level control through deep reinforcement learning*, Nature (2015). [Paper](https://doi.org/10.1038/nature14236)

Adaptive-sampling performance depends on the scientific objective. Hruska et al., *Quantitative comparison of adaptive sampling methods for protein dynamics* (2018), compare strategies for exploration and slow dynamical processes, motivating strong conventional baselines and explicit endpoints here. Their molecular-model results do not validate this toy implementation. [Paper](https://pubmed.ncbi.nlm.nih.gov/30599712/)

Reinforcement learning has already been investigated for adaptive molecular sampling. REAP learns the relative importance of reaction coordinates; mol-dynamiQ's current formulation instead assigns Q-values to archived grid-cell restart actions. This distinction describes the implementation, not a claim of novelty over the broader literature. [REAP paper](https://arxiv.org/abs/1710.00495)
