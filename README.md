# mol-dynamiQ


**Development update:** the active model is now a candidate-scoring DQN, trained from scratch. The published results below belong to the previous fixed-grid DQN, preserved in [`src/model/old_artifacts`](src/model/old_artifacts/README.md). Candidate-model performance has not yet been established; old checkpoints are incompatible with the new architecture.

**Learning where to restart a simulation under a fixed exploration budget.**

mol-dynamiQ investigates whether a learned restart policy can discover more regions of a conformational energy landscape than conventional sampling rules. A Double Deep Q-Network (Double DQN) observes visited locations, visitation counts, and remaining budget, selects an archived configuration, and receives reward for newly discovered grid cells. It does not alter the forces or jump directly into unvisited regions.

**Current finding — replicated 2D evaluation:** across three trained models, the learned policy has higher mean final coverage than all five conventional baselines on both 20 unseen familiar-family landscapes and 20 landscapes from a separately held-out curved-channel family. All ten primary comparisons remain significant after Holm correction. Against spatial frontier, the strongest baseline on both sets, the average gains are **2.13 cells on the ordinary test set** and **1.27 cells on the family holdout**, at the same 100,000-step simulation budget.

These results support learned adaptive exploration in the tested 2D toy distributions. **3D transfer and real molecular dynamics performance remain untested.** The next stage is a controlled 3D extension, with appropriate changes to the observation and action spaces.

[Detailed results and analysis](docs/results/2d_replication/REPORT.md) · [Comparison data](docs/results/2d_replication/comparisons.csv) · [Frozen dataset protocol](src/environments/landscapes_2d/datasets/README.md) · [Original env_1 baseline notebook](src/environments/landscapes_2d/env_1/sampling%20baselines.ipynb)

## Main results: replicated landscape generalization

Three independently trained model replicates, with training seeds **42, 20042, and 40042**, were evaluated separately. Each model began from its corresponding pretrained env_1 checkpoint, continued training on the same 60 training landscapes, and selected a checkpoint using validation only. Results below average their separate evaluations; this is **not an ensemble policy** and no winning training seed was selected from test performance.

Every method receives 100,000 simulation steps per campaign. Each evaluation set contains 20 landscapes with 20 matched campaign seeds per landscape. Thus each model contributes 400 campaigns per set; each baseline also contributes 400. Landscape means are weighted equally.

| Method | Familiar-family test: mean cells | Curved-channel holdout: mean cells |
|---|---:|---:|
| Continuous simulation | 18.75 | 19.20 |
| Uniform random restart | 24.67 | 24.71 |
| Strict least visited | 25.97 | 25.24 |
| Inverse count | 26.57 | 25.43 |
| Spatial frontier | 27.09 | 25.78 |
| **Double DQN, average across three models** | **29.22** | **27.05** |

All values are unique cells out of 64. DQN coverage is approximately **45.65%** and **42.27%** of the full grid, respectively. Grid coverage is the specified exploration metric; it is not a measure of equilibrium sampling or physically relevant conformations recovered.

### Effect sizes and uncertainty

The primary analysis first averages the 20 campaigns and three models within each landscape, then applies a two-sided paired t-test to the **20 landscape-level differences**. It conditions on these three trained checkpoints. The three models share evaluation landscapes and seeds, so their results do not create 60 independent landscapes or 1,200 independent statistical units.

| Evaluation set | DQN gain over frontier | Pointwise 95% t interval | Holm-adjusted p | Landscape wins / ties / losses |
|---|---:|---:|---:|---:|
| Familiar-family test | +2.13 cells | [1.36, 2.90] | 0.0000297 | 17 / 0 / 3 |
| Curved-channel holdout | +1.27 cells | [0.76, 1.79] | 0.0000562 | 16 / 2 / 2 |

Holm correction covers **all ten planned contrasts in this analysis**: five baselines on each of two evaluation sets. All ten favor DQN and pass the corrected threshold of 0.05. The reported intervals above are pointwise, not multiplicity-adjusted intervals; simultaneous intervals are also available in the comparison CSV.

![DQN gains over all five baselines, with crossed-bootstrap intervals](docs/results/2d_replication/gain_intervals.png)

Sensitivity checks support the same direction:

- Exact landscape-level sign-flip tests remain significant after their own correction across ten comparisons.
- A 50,000-draw crossed bootstrap resamples model IDs jointly across landscapes and resamples landscapes within each fixed family, retaining paired baselines. Frontier gain intervals are **[1.34, 2.91]** cells on test and **[0.79, 1.78]** on holdout. All ten pointwise and Bonferroni-adjusted bootstrap intervals exclude zero.
- Each of the three models separately exceeds each baseline in the landscape-level analysis; all 30 individual-model comparisons pass Holm correction across those 30 tests.
- Removing any single landscape leaves every average gain positive. No outliers were removed.

This is a retrospective analysis after inspection of earlier aggregate outcomes, not a preregistered confirmatory study. Three model seeds provide limited information about training variability. Campaign averages are fixed within the bootstrap; the landscape-generation spacing constraints also make IID population assumptions approximate. The holdout random-restart contrast is right-skewed, and permutation validity still depends on its null assumptions. See the [report](docs/results/2d_replication/REPORT.md) for diagnostics, assumptions, and all comparisons.

### Replicate and checkpoint results

| Training seed | Validation-selected episode | Test mean cells | Family-holdout mean cells |
|---|---:|---:|---:|
| 42 | 1,260 | 28.5650 | 26.9775 |
| 20,042 | 660 | 29.6450 | 27.1100 |
| 40,042 | 1,260 | 29.4475 | 27.0725 |

Episode numbers include 60 replay warm-up campaigns. Episode 660 therefore represents 600 learning campaigns. The full training schedule still ran for every replicate. The seed-20042 checkpoint was selected earlier because it had the highest validation score; the final checkpoint was not automatically preferred.

Across the three model-level means, the sample SD is **0.575 cells on test** and **0.068 cells on holdout**. These describe variation among three trained models; they are not confidence intervals or the variation across individual trajectories.

[Checkpoint identities and hashes](docs/results/2d_replication/checkpoints.json), [replicate scores](docs/results/2d_replication/replicate_summary.csv), [per-model comparisons](docs/results/2d_replication/per_model.csv), and [landscape-level gains](docs/results/2d_replication/landscape_gains.csv) are saved with the report.

## Research question and scope

> Can learned estimates of future exploration value improve restart selection over historical visitation counts and local spatial geometry at an equivalent simulation budget?

The primary hypothesis is that counts alone may miss useful restart locations: a frequently visited configuration may connect to undiscovered regions, while a rarely visited configuration may be confined. DQN learns an expected future return from observations; whether this helps is an empirical question.

The primary endpoint is final coverage. Coverage progression is recorded throughout each campaign. Training cost, policy-selection overhead, simulation time, and end-to-end time are separate outcomes. Equal simulation budgets do not imply equal total computational costs.

The intended release is a lightweight, installable Python package with a trained policy, reproducible benchmark environments, conventional baselines, visualization tools, and documented positive and negative findings. The current repository is a research prototype: local trained checkpoints exist, but a portable checkpoint release and complete reproducibility bundle are still pending. The benchmark should remain useful when a heuristic wins.

## Experimental design and landscape distributions

The frozen dataset contains **100 parameterized instances from four familiar families**, split 60/20/20, plus **20 instances from one additional held-out family**. These are energy functions and parameters, not precomputed trajectories; the simulator generates trajectories when a campaign runs.

| Landscape family | Training | Validation | Ordinary test | Separate family holdout |
|---|---:|---:|---:|---:|
| Double well with varying barrier | 15 | 5 | 5 | 0 |
| Asymmetric double well | 15 | 5 | 5 | 0 |
| Four well | 15 | 5 | 5 | 0 |
| Unequal-barrier four well | 15 | 5 | 5 | 0 |
| Curved channel, env_6 | 0 | 0 | 0 | 20 |
| **Total** | **60** | **20** | **20** | **20** |

Parameters vary barrier height, transverse stiffness, spacing, rotation, translation, and family-specific tilt, coupling, or curvature. The [dataset documentation](src/environments/landscapes_2d/datasets/README.md) gives equations, ranges, generation seeds, parameter-spacing constraints, and SHA-256 manifests. Parameters and splits were frozen before these evaluations. The original fixed env_1–env_5 examples and their exploratory results are separate from the sampled dataset.

```mermaid
flowchart LR
    P["Three separately pretrained env_1 models"] --> T["60 training landscapes: weight updates"]
    T --> V["20 validation landscapes: checkpoint selection"]
    V --> F["Freeze one checkpoint per training seed"]
    F --> E["20 unseen familiar-family test landscapes"]
    F --> H["20 curved-channel family holdouts"]
    E --> C["Paired comparison with five baselines"]
    H --> C
```

Validation is used for checkpoint selection. Ordinary test instances assess transfer within the familiar parameter distributions; env_6 assesses transfer to a new functional form, a curved deformation of a double well. It is not unrelated physical chemistry. Neither evaluation establishes universal landscape generalization. Now that the test results have been examined, further tuning informed by them would require a fresh final evaluation set.

## Dynamics, archive, and information available to policies

### Toy dynamics

The original env_1 potential is dimensionless:

$$
U(x,y)=(x^2-1)^2+\tfrac12 y^2,
\qquad \nabla U(x,y)=\begin{bmatrix}4x(x^2-1)\\y\end{bmatrix}.
$$

Its minima are at $(-1,0)$ and $(1,0)$ and its saddle is at $(0,0)$. Other landscapes supply different energy and gradient functions to the same integration mechanism. Each step applies reflected overdamped Langevin dynamics using Euler–Maruyama:

$$
\mathbf{x}_{t+1}=\mathcal R\!\left[\mathbf{x}_t-\mu\nabla U(\mathbf{x}_t)\Delta t
+\sqrt{2\mu T\Delta t}\,\boldsymbol\xi_t\right],
\qquad \boldsymbol\xi_t\sim\mathcal N(0,I_2).
$$

$\mathcal R$ folds overshoots back into the bounded domain. Mobility controls drift and noise scaling; temperature controls noise strength. The finite timestep and boundary convention are part of the experimental definition.

| Setting | Value |
|---|---:|
| Domain and initial position | $[-2,2]^2$; $(0,0)$ |
| Grid | $8\times8$, 64 cells; width 0.5 |
| Mobility / timestep / temperature | 1.0 / 0.0005 / 0.2 |
| Integration steps per campaign | 100,000 |
| Segment length | 10,000 |
| Initial segment | 10,000 steps, charged to the budget |
| Restart decisions | Nine |
| Coverage checkpoints | Every 10,000 steps |

The simulator uses the gradient. **The learned policy and heuristics never receive hidden landscape energies, gradients, basin labels, or unvisited configurations.** Contour plots display the energy for human inspection only.

### Archive and coverage

Each cell stores its cumulative count $N(c)$ and **first observed position** $\mathbf p(c)$. Rows correspond to $y$, columns to $x$. A cell is occupied exactly when its count is positive; its archived position becomes an eligible restart configuration.

$$
\mathcal A=\{c:N(c)>0\},\qquad C=|\mathcal A|,\qquad \mathrm{coverage}=C/64.
$$

One representative per cell reduces memory and gives all restart policies the same candidate representation, but discards within-cell diversity and makes results depend on discovery order. Coverage also depends on grid resolution, domain boundaries, and rare high-energy visits. Representative-selection and grid-resolution sensitivity remain unfinished research tasks.

The initial segment contributes 10,001 positions. Later segments contribute 10,000 new positions each, excluding their already archived starting points. A complete campaign therefore has **100,000 simulated steps and 100,001 counted positions**, for both continuous and restart methods.

Segments remain separate trajectories. A restart jump is artificial and must not count as a physical basin transition. Basin-transition, thermodynamic, and kinetic endpoints are not established by the reported coverage analysis.

## Five conventional baselines

All methods share the same dynamics, initial position, grid, integration budget, and archive conventions. The restart policies receive the same counts, occupancy, and representative positions that are available to DQN.

| Method | Restart rule |
|---|---|
| Continuous | One uninterrupted 100,000-step trajectory; no restart |
| Random restart | Uniform sample over occupied cells |
| Strict least visited | Minimum positive visit count, with uniform tie breaking |
| Inverse count | Sample occupied cells with probability proportional to $1/N(c)$ |
| Spatial frontier | Maximum number of unvisited, in-domain cardinal neighbors, with uniform tie breaking |

For inverse count, $P(c)=N(c)^{-1}/\sum_{j\in\mathcal A}N(j)^{-1}$. This samples a probability distribution; it does not always choose its maximum. Uniform sampling over occupied cells also differs from uniform sampling over recorded trajectory frames.

**Frontier convention:** use four cardinal neighbors, exclude diagonals and out-of-domain space, and score only occupied cells. When every eligible cell has score zero, all occupied cells tie. The selected restart position is always archived; an unvisited neighbor contributes to the score but is never directly chosen as a restart. This is a geometric baseline that does not require energy information.

The common implementation is [heuristics.py](src/environments/landscapes_2d/heuristics.py). The [env_1 notebook](src/environments/landscapes_2d/env_1/sampling%20baselines.ipynb) includes the same frontier helper alongside its original four methods. Its completed matched comparison reruns **all five baselines for 100 campaigns each**, then adds the saved evaluations of the three original env_1 pretrained DQNs as separate boxes. Each campaign uses seeds 1,000,000–1,000,990 (increments of 10) and 100,000 integration steps. The DQN data are reused evaluations after 1,000 learning episodes, not new training or mixed-landscape model results.

| env_1 method | Final cells, mean ± campaign SD |
|---|---:|
| Continuous | 21.55 ± 5.12 |
| Random restart | 27.72 ± 4.34 |
| Least visited | 28.39 ± 4.01 |
| Inverse count | 28.54 ± 3.90 |
| Spatial frontier | 29.78 ± 3.45 |
| Pretrained DQN, seed 42 | 30.42 ± 2.63 |
| Pretrained DQN, seed 20042 | 30.36 ± 2.81 |
| Pretrained DQN, seed 40042 | 30.37 ± 2.45 |

[Eight-method boxplot with individual campaign dots](src/environments/landscapes_2d/env_1/figs/matched_dqn_comparison_i49p5vz6/coverage_boxplot_with_dqns.png) · [Matched scores](src/environments/landscapes_2d/env_1/figs/matched_dqn_comparison_i49p5vz6/scores.csv) · [Provenance](src/environments/landscapes_2d/env_1/figs/matched_dqn_comparison_i49p5vz6/plan.json)

This single-landscape development comparison is distinct from the frozen mixed-landscape study. Its DQN advantage over frontier is about 0.58–0.64 cells descriptively; the boxplot alone does not establish significance. The notebook's ten Holm-adjusted pairwise tests concern the five baselines only.

## Learning formulation

An action chooses a restart cell and launches a complete simulation segment. It does not choose particle displacements at every integration step.

```mermaid
flowchart TD
    A["Simulate initial segment"] --> B["Counts, occupied cells, representative positions"]
    B --> C["Build observation; mask unvisited actions"]
    C --> D["Select occupied cell; restart at archived position"]
    D --> E["Simulate 10,000 steps"]
    E --> F["Update archive; reward = newly discovered cells"]
    F --> G{"Budget remaining?"}
    G -- Yes --> B
    G -- No --> H["Final coverage and campaign record"]
```

### Fixed-grid observation and action spaces used for the reported results

| Observation block | Features | Encoding |
|---|---:|---|
| Counts | 64 | `log1p(counts) / log1p(100001)` |
| Occupied-cell mask | 64 | 0 or 1 |
| Representative coordinates | 128 | Flattened $(x,y)$ positions divided by 2 |
| Remaining budget | 1 | Remaining steps / 100,000 |
| **Total** | **257** | Float32 tensor, shape `[batch, 257]` |

The network is `257 → 128 → ReLU → 128 → ReLU → 64`. Its outputs are predicted returns, not probabilities. The occupancy mask distinguishes an absent representative from a legitimate zero coordinate. The remaining-budget feature distinguishes early from late decisions.

Each of 64 outputs corresponds to a cell, using `row, col = divmod(action, GRID_SIZE)`. Invalid actions are masked before greedy selection. Epsilon exploration samples uniformly among valid occupied cells. Learning targets apply the same next-state validity mask. This observation summarizes history but is not proven to be a sufficient Markov state for every unknown landscape.

### Reward and Double DQN targets

For each restart segment, reward is the coverage increase:

$$
r_k=C_{k+1}-C_k,\qquad \sum_{k=0}^{8}r_k=C_{\mathrm{final}}-C_{\mathrm{initial\ segment}}.
$$

With $\gamma=1$, maximizing expected return aligns with maximizing final coverage for the common initial-segment distribution. The initial segment precedes the first action and is charged to the simulation budget. Constant penalties per simulation step add the same total to every completed fixed-budget campaign, so they are omitted.

Replay stores `(state, action, reward, next_state, done)`. Double DQN uses the online network to select the best valid next action and the target network to evaluate it:

$$
a^* = \arg\max_{a' \in \mathcal{A}(s')} Q_\theta(s', a')
$$

$$
y =
\begin{cases}
r, & \text{if terminal} \\
r + \gamma Q_{\bar{\theta}}(s', a^*), & \text{otherwise}
\end{cases}
$$

Smooth L1 loss compares this target with the online prediction for the action taken. Targets have no gradients; terminal transitions have no bootstrapped future reward. Adam updates the online network, gradients are clipped, and the target network periodically receives a weight copy.

### Training protocol used for the main results

| Setting | Mixed-landscape experiment |
|---|---|
| Initialization | Corresponding seed's pretrained env_1 weights; fresh optimizer and replay |
| Replay warm-up | 60 random-policy campaigns, one per training landscape |
| Learning | 1,200 campaigns, 20 visits per training landscape |
| Landscape ordering | Shuffle all 60 once per cycle; fresh per-instance dynamics seeds |
| Exploration | Epsilon 1.0 to 0.1 over 600 learning campaigns, then 0.1 |
| Learning rate / discount | 0.0003 / 1.0 |
| Replay capacity / minibatch | 10,000 transitions / 32 |
| Replay sampling | 16 terminal and 16 nonterminal transitions per minibatch |
| Optimizer updates | Four per learning campaign; 4,800 in the full schedule |
| Target-network copy | Every 50 optimizer updates |
| Gradient norm limit | 10 |
| Validation | 20 validation landscapes × 5 fixed campaign seeds; greedy policy |
| Validation milestones | Initial weights and 300, 600, 900, 1,200 learning campaigns |
| Selection | Highest mean validation coverage; earliest checkpoint on ties |
| Test and family holdout | Selected checkpoint only; 20 landscapes × 20 seeds each; no updates |

The original env_1 pretraining used 16 random warm-up campaigns and 1,000 learning campaigns. These pretrained models are starting points, not models chosen using the new test scores. The archived launchers retain this protocol. Active `model.training` now trains the candidate architecture described below.

### What the Q-value diagnostics established

Early short runs showed little or negative before/after improvement and, in some configurations, growing prediction errors. More optimizer updates alone sometimes improved coverage while Q errors worsened. Coverage and value calibration therefore need separate monitoring; loss by itself is not an exploration-performance metric.

The reported fixed-grid experiments used Double DQN, terminal-balanced replay, periodic target copies, and longer training. Diagnostics include terminal prediction MAE, predicted versus observed return, and violations of the remaining-unvisited-cell bound. For nonnegative novelty rewards and $\gamma\leq1$, the true remaining return cannot exceed the number of cells not yet visited. Staying below that loose bound does not prove accurate Q estimates or eliminate all overestimation.

In the earlier 1,000-learning-campaign env_1 runs, the three models reached validation means of 30.42, 30.36, and 30.37 cells, with terminal MAE approximately 0.91, 0.75, and 0.69 and no recorded Q-bound violations. Those are development diagnostics on one landscape, not the evidence for cross-landscape generalization. The main results above evaluate the subsequently selected mixed-landscape models.

## Candidate model: current development

The active model scores only occupied archive cells. For an archive with `N` candidates, it accepts an `[N, 6]` feature tensor and returns `[N]` Q-values. A shared encoder means its parameter count does not depend on the number of candidates.

The six descriptors are normalized log visit count, nearest-neighbor distance, mean distance to up to four nearest neighbors, those neighbors' mean normalized log count, mean distance to every other candidate, and the available neighbor count divided by four. Self-distances are excluded. A single-candidate archive uses zero for the five neighbor descriptors. Distances use the domain diagonal; count normalization currently assumes the 100,000-step budget.

```mermaid
flowchart LR
    F["N candidates × 6 features"] --> E["Shared encoder: 6 → 32 → 32"]
    E --> P["Mean embedding across the archive"]
    E --> C["Each candidate embedding + archive mean + occupancy fraction + remaining budget"]
    P --> C
    C --> Q["Shared head: 66 → 32 → 1"]
    Q --> A["Choose candidate; restart from its archived position"]
```

Both the encoder and Q head learn jointly from the Double DQN loss. Replay stores independent CPU copies of candidate features, context, and the candidate-to-cell mapping. An action indexes its saved candidate list: it is not a global grid-cell ID. Archives are scored separately during a replay update because candidate counts can differ. Every listed action is eligible, so there is no unoccupied-cell mask. Terminal targets contain reward only.

The existing `training.py` handles rollout, replay, target copies, before/after greedy validation, coverage traces, diagnostics, and checkpoint persistence. Default development training uses env_1, fresh weights, 100 campaigns including 16 random warm-up campaigns, four optimizer updates per learning campaign, balanced 32-transition batches, learning rate 0.0003, discount 1, target copies every 50 updates, and epsilon decay over 80 learning campaigns. Validation uses ten distinct seed blocks beginning at 1,000,000. Every run creates its own directory under `runs/candidate_training/` with configuration, metrics, Q diagnostics, validation CSVs, summary, timing, and checkpoint files.

Candidate checkpoints carry `model_type=candidate_dqn_v1`. Fixed-grid weights cannot initialize this model. Loading a compatible candidate checkpoint starts a new optimizer and replay buffer; it is not exact training resumption. The current rollout still uses 2D dynamics and an 8×8 grid. Variable candidate counts do not establish 3D or molecular-system transfer. Compare this architecture with the existing baselines before claiming an improvement.

## Computational costs and execution

The simulation budget counts integration steps; it does not hide training cost. Per mixed-landscape replicate:

| Stage | Campaigns | Integration steps |
|---|---:|---:|
| Warm-up plus learning | 1,260 | 126 million |
| Five validation evaluations | 500 | 50 million |
| Ordinary test | 400 | 40 million |
| Family holdout | 400 | 40 million |
| **Total after original pretraining** | **2,560** | **256 million** |

Across three replicates this is 768 million steps, excluding original env_1 pretraining, development experiments, and heuristic benchmarks. Each five-method evaluation-set benchmark adds 2,000 campaigns, or 200 million steps. Deployment of a frozen policy incurs inference and simulation costs without repeating training; training remains part of the research and artifact-production cost.

The saved mixed-training loop totals are approximately **29.0–29.3 minutes per replicate**, including validation but excluding the separate test/holdout stages and original pretraining. Each 400-campaign DQN evaluation took about **385–390 seconds wall time**, with **216–219 seconds recorded simulation time** and **3.1–4.8 seconds recorded policy-selection time**. These are observations from the local runs, not a portable hardware benchmark or a claim of speedup. Policy-selection time includes observation construction, neural inference, and action masking; it is not isolated GPU kernel latency. Other wall time includes archive handling, diagnostics, output, and orchestration.

[Recorded timings](docs/results/2d_replication/timings.csv) retain the components separately. MPS runs use the Mac GPU for neural-network operations and CPU NumPy dynamics. Mixed training is sequential; heuristic benchmarks parallelize landscape jobs across CPU workers. Worker contention and asynchronous device execution limit direct latency comparisons. No end-to-end acceleration over heuristics has been established.

### Failure handling and provenance

Completed suites require a `COMPLETE` marker. Failed runs retain partial artifacts and stop explicitly; they are not silently replaced or excluded from a completed benchmark. The significance analysis checks expected row counts, matching landscape parameters and campaign seeds, simulation settings, and checkpoint hashes. A general failure-sensitive performance endpoint for campaigns that fail partway is still a release requirement.

The original holdout heuristic simulator differs from later code by a `# type: ignore` comment only. Reconstructing the earlier bytes recovers its recorded hash, and the Python ASTs are identical. This verified nonfunctional difference is documented in the analysis provenance.

## Installation and reproducibility

The package declares Python ≥3.10; the current local workflow uses Python 3.12. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements.txt
```

Core dependencies are NumPy, Matplotlib, and PyTorch. Development requirements include testing, Gymnasium, and optional Modal tooling; neither Gymnasium nor Modal is needed by the local toy integrator. A fully pinned benchmark environment and distributable trained-checkpoint bundle remain release work. Jupyter is optional:

```sh
python -m pip install notebook ipykernel
python -m notebook "src/environments/landscapes_2d/env_1/sampling baselines.ipynb"
```

### Original env_1 notebook

The matched comparison and five-baseline statistical cells have saved executed outputs. To regenerate all 500 baseline campaigns on four CPU workers and combine them with the three saved DQN evaluations:

```sh
python -m environments.landscapes_2d.env_1.benchmark --workers 4
```

Then run the notebook's import cell and matched-comparison section to load the latest completed run. Each execution creates a unique `env_1/figs/matched_dqn_comparison_*/` directory with scores, visitation grids, timing, DQN source hashes, and the eight-box figure. This local runner requires the three original `runs/mps_long_training/` artifacts listed in `benchmark.py`; the completed comparison files can be viewed without those checkpoints.

The individual-method walkthroughs remain available, with repeated functions defaulting to the same evaluation seed blocks. Running all their repeated blocks also simulates 50 million integration steps. Frontier demonstration figures are optional via `frontier_restart(plot=True)` and go into unique `env_1/figs/frontier_seed*/` directories. Earlier methods retain some reusable historical filenames. Single-landscape seed comparisons must not be confused with the independent-landscape analysis above.

### Training and evaluation commands

Use module execution so package imports resolve. Start a fresh candidate-model development run on your Mac GPU:

```sh
python -m model.training --device mps
```

For the longer candidate-model learning diagnostic on env_1, start fresh weights with 16 warm-up campaigns and 1,000 learning campaigns:

```sh
python -m model.training --device mps --num-episodes 1016 --warmup-episodes 16 --decay-episodes 600 --learning-rate 0.0003 --updates-per-episode 4 --validation-episodes 116 266 516
```

This keeps seed 42, the same ten validation campaigns, and the existing architecture and target-update settings. Milestones include warm-up: episodes 116, 266, and 516 correspond to 100, 250, and 500 learning campaigns. Final validation at episode 1016 covers 1,000 learning campaigns automatically. Each intermediate `episode_*/` directory saves its checkpoint, coverage CSV, and Q diagnostics. Root-level validation files contain the before/after results. This changes both training duration and exploration schedule; it is a learning diagnostic, not an isolated estimate of either setting's effect. Test and family-holdout landscapes are not used.

To run the four-config candidate tuning comparison, one process per configuration:

```sh
python -m pip install tqdm
python -m model.tune --device mps
```

The workers use `(learning rate, updates per episode)` of `(0.0003, 4)`, `(0.0001, 4)`, `(0.0003, 8)`, and `(0.0003, 1)`. Each starts fresh seed-42 weights on env_1, runs 16 warm-up plus 500 learning campaigns, and uses the same 100 validation seeds before and after training. All retain the 600-learning-campaign epsilon decay, matching the first 500 learning campaigns of the longer diagnostic; epsilon has not yet reached 0.1 when these runs end. Target copies remain every 50 optimizer updates, so changing updates per campaign also changes target-copy frequency per campaign.

The launcher displays four tqdm bars, each totaling 716 campaigns, and stores commands, worker PIDs, separate console logs, per-run artifacts, and a combined `summary.csv` under a unique `runs/candidate_tuning/sweep_*/` directory. Evaluation progress advances every ten campaigns; training advances every episode. All four workers share one Mac GPU, so parallel execution need not be faster. The MPS launcher stops if MPS is unavailable; `--device cpu` explicitly selects CPU. A failed worker leaves its log and prevents a sweep-level completion marker. Interrupting the launcher stops its children while preserving saved artifacts.

Continue the reference candidate checkpoint on the existing frozen **60/20/20** landscape split:

```sh
python -m model.mixed_landscapes --device mps \
  --checkpoint runs/candidate_tuning/sweep_2u0qql7f/reference/checkpoint.pt
```

This continues weights with a fresh optimizer and replay buffer, using 60 random warm-up campaigns (one per training landscape) followed by 1,000 learning campaigns. Validation runs before learning and after 250, 500, 750, and 1,000 learning campaigns, with five campaigns per validation landscape: **100 evaluations per checkpoint**. The starting checkpoint also participates in selection. The highest mean validation coverage selects the frozen checkpoint, with earliest-checkpoint tie breaking. Only that checkpoint is evaluated on the 20 test landscapes, with 20 campaigns each. env_6 remains separate. Interactive runs show tqdm bars; redirected output retains the line logs used by `model.tune`.

Outputs go to `runs/candidate_mixed_landscapes/seed42_*/`, including the split manifest and checkpoint hashes, training outputs, `selection.json`, `selected_checkpoint.pt`, per-campaign/per-landscape test results, and timings. The 1,000 learning campaigns end partway through a shuffled 60-landscape cycle; the earlier fixed-grid study used 1,200 learning campaigns. Thus the datasets and evaluation protocol match, but the training budgets differ. These already-used benchmark splits support comparison, not a new untouched confirmatory test.

To investigate initialization using **training and validation only**, run these in separate Terminal tabs:

```sh
# Fresh initialization, reference learning rate.
python -m model.mixed_landscapes --device mps --from-scratch \
  --learning-rate 0.0003 --validation-only

# Original pretrained initialization, smaller learning rate.
python -m model.mixed_landscapes --device mps \
  --checkpoint runs/candidate_mixed_landscapes/seed42_h4x14d81/training/initial_checkpoint.pt \
  --learning-rate 0.0001 --validation-only
```

Both keep seed 42, 60 warm-up plus 1,000 learning campaigns, four updates per learning campaign, and 100 validation campaigns at each of the same five checkpoints. Fresh runs now save their exact initial weights so episode zero can participate in validation selection. `--validation-only` saves the selected checkpoint and stops before test evaluation. The completed `seed42_h4x14d81` run is the pretrained/0.0003 control: compare fresh/0.0003 with that control for initialization, and pretrained/0.0001 with it for learning rate. Comparing the two new runs directly changes both factors and cannot isolate pretraining. Each command creates a separate output directory and shows tqdm progress. Concurrent MPS processes share the same GPU.

Evaluate the frozen, validation-selected LR 0.0001 candidate checkpoint on env_6:

```sh
python -m model.evaluate_holdout --device mps \
  --checkpoint runs/candidate_mixed_landscapes/seed42_an_f7eju/selected_checkpoint.pt
```

This checks the recorded validation-selection hash and frozen holdout manifest, then evaluates 20 curved-channel landscapes with 20 campaigns each (400 total), at 100,000 integration steps per campaign. It copies the frozen weights into a unique `runs/candidate_env_6_holdout/` directory and saves per-campaign coverage, Q diagnostics, per-landscape means, timing, and provenance. It does not train or select another checkpoint. `--device cpu` explicitly enables CPU evaluation; the device is recorded with results. Existing holdout outcomes should not be used to tune the model and then described as a new untouched test.

To replicate the candidate protocol with training seeds 20042 and 40042 and evaluate all three models on MPS:

```sh
python -m model.replicate_mixed
```

This sequential launcher reuses seed 42's validation-selected LR 0.0001 model. Each new seed starts with independent random weights and repeats the candidate reference pretraining: 16 warm-up plus 500 learning episodes on env_1 at LR 0.0003. Each then continues on the frozen 60 training landscapes at LR 0.0001 for 60 warm-up plus 1,000 learning episodes. Checkpoints are selected on the 20 validation landscapes only. Once both training pipelines finish, all three models receive a frozen env_6 evaluation on MPS (20 landscapes × 20 matched campaigns each), including a fresh MPS evaluation of seed 42. Ordinary test evaluation is skipped. Existing training and evaluation tqdm bars show progress; NumPy simulation remains on CPU.

The launcher requires MPS, retains every training seed, and writes stage paths, per-model `summary.csv`, and an aggregate `summary.json` under a unique `runs/candidate_replication/` directory. Individual runs retain their standard checkpoints, coverage, diagnostics, and timing files. Interrupted runs retain completed artifacts but do not automatically resume; a new invocation starts a new replication directory. `--reference` accepts a completed seed-42 mixed run directory; the default refers to this workspace's `seed42_an_f7eju`. No statistical test is run by this launcher. This is replication of a fixed protocol after earlier holdout inspection, not a newly untouched test.

To diagnose candidate action rankings on validation archives using the completed three-seed replication:

```sh
python -m model.diagnose_rankings --device mps
```

This freezes the three validation-selected checkpoints from `seeds42_20042_40042_z7rof9uh`. It chooses two validation instances per family by ID, builds shared random-restart archives, and snapshots them after 10,000, 50,000, and 90,000 steps. Every occupied candidate is tried five times as a forced first restart; each model then follows its own greedy policy for the remaining budget. All branches start from independent copies of the same archive. Dynamics seeds are matched across actions and models, in unused portions of the validation seed blocks. No optimizer runs, no weights change, and env_6 and ordinary test landscapes are excluded. MPS handles model inference; NumPy dynamics run on CPU.

The launcher prints the total branch count and simulation budget after snapshot construction and shows tqdm progress. This runs substantially more simulations than a single 400-campaign evaluation. Outputs under `runs/candidate_rankings/` include the frozen checkpoints and archive snapshots, `rollouts.csv`, `candidate_scores.csv` (Q, mean observed return, Monte Carlo standard error), `summary.csv` (Spearman rank correlation and the top-Q action's gain over uniform candidate selection), `rankings.png`, timing, and a fixed plan with hashes. Uniform selection is evaluated with the same model's continuation policy, not as a full random-restart campaign baseline. Undefined correlations, such as when every candidate has the same observed return, remain blank. The empirical best-action gap is a noisy, upward-biased diagnostic rather than true regret; five repeats form a pilot, not a precise ranking oracle. States and models share landscapes, so summary rows are not independent test replicates.

`--suite` can name another completed replication directory. `--instances-per-family` and `--repeats` control the diagnostic size; specify them before comparing models. Interruptions retain partial CSVs and omit `COMPLETE`; automatic resume is not implemented. Results diagnose Q under each frozen continuation policy, not optimal Q or a causal architecture effect.

To isolate terminal-value fitting from DQN bootstrapping:

```sh
python -m model.fit_terminal_values --device mps
```

This supervised diagnostic uses the existing architecture and copies of all three selected candidate models. It creates one new archive at 90,000 steps for each of the 60 training and 20 validation landscapes, using random-restart archive seed offset +5100. Every occupied action receives ten final-segment simulations with matched noise seeds (offset +9000 through +9009). The target is mean new-cell coverage over those ten independent noise realizations. Targets are generated once and shared across the models; there is no target network, replay, or future-value bootstrap. Simulation remains CPU NumPy work; fitting uses MPS.

Each copied model receives 200 supervised epochs with fresh Adam, LR 0.0003, MSE loss, and one update per training archive per epoch. Training archives have equal weight; candidate errors are averaged within each archive. Validation labels never enter the optimizer, and validation is assessed only before and after the fixed schedule, without checkpoint selection. Both splits use fresh archive and rollout seeds, while retaining the existing landscape split. `--epochs`, `--learning-rate`, and `--repeats` are explicit options to set before a run. No ordinary test or env_6 landscape is used.

Results go to `runs/terminal_value_fit/`: frozen labeled archives, predictions and target Monte Carlo standard errors, train/validation MSE and ranking summaries, learning curves, and timing. Original checkpoints are preserved. Fitted files are marked `terminal_value_probe_v1`, so the standard full-campaign candidate loader rejects them: terminal-only fitting does not establish a usable full-horizon DQN. Improvement on training alone can reflect fitting noisy labels; improvement on fresh validation archives supports learnability with the current descriptors. Failure would still leave data size and optimization as possible explanations, not prove a representation defect. The empirical-best gap is upward biased by noisy action-value estimates. This is a diagnostic, not a new significance claim. Interrupted runs retain partial data but do not automatically resume.

Run four cached-data diagnostics in separate workers, keeping the candidate architecture unchanged:

```sh
python -m model.run_terminal_diagnostics --device mps
```

The launcher reads the completed `runs/terminal_value_fit/mps_4vy7fb55` dataset (override with `--data-run`) and starts four processes with separate logs and tqdm bars:

- **Features:** inspect within-archive feature similarities and costly mistakes, using training-only scales and paired rollout uncertainty. No fitting.
- **Overfit:** fit one fixed training archive per family for 2,000 epochs at LR 0.001, checking whether a small training set can be fitted closely. This is a fitting check, not a generalization claim.
- **Objective:** compare MSE against MSE plus a pairwise ranking loss, 200 epochs at LR 0.0003. Ranking pairs come only from training returns, with a fixed paired-noise filter; that filter is not a statistical significance test.
- **Masking:** compare full features, masked distance columns (1, 2, 4), and masked visit-count columns (0, 3). Removed columns are replaced by training-only means, consistently on training and validation. All arms refit for 200 epochs at LR 0.0003.

Every fitting arm starts from the same original checkpoint within each seed, with a fresh optimizer and matched archive order. All three seeds are retained. CandidateDQN still has six inputs, width 32, the same encoder, mean pooling, and Q head; no model layers or new features are introduced. Feature masking tests reliance on existing inputs after adaptation, not a simpler architecture. Validation is evaluated before and after a fixed fitting schedule and never used for gradients or checkpoint selection. The masks do not remove occupancy/budget context; the neighbor-count descriptor remains present. Failed masked fitting can reflect adaptation difficulty as well as information loss.

Outputs are saved under a unique `runs/terminal_diagnostics/workers_*/` directory, including worker PIDs, commands, logs, per-arm predictions, copied original checkpoints, terminal-only probe weights, and combined `summary.csv`. There are no new simulations. Feature inspection uses CPU; the fitting workers share the single MPS device, so separate processes need not be faster. Ctrl+C stops the children and preserves partial files. No automatic resume or test/env_6 evaluation is performed.

The original long env_1 pretraining protocol is:

```sh
python -m model.old_artifacts.long_run --seeds 42 20042 40042
```

For mixed-landscape continuation, supply the exact corresponding pretrained checkpoint rather than selecting a model using test performance:

```sh
python -m model.old_artifacts.mixed_landscapes --seed 40042 --checkpoint /path/to/env1/checkpoint.pt
```

This trains on the frozen training split, selects using validation, and evaluates the ordinary test split. Evaluate that same frozen selection separately on env_6:

```sh
python -m model.old_artifacts.evaluate_holdout --checkpoint /path/to/mixed_run/selected_checkpoint.pt
```

The long-run, mixed-landscape, holdout, and replication launchers require MPS and stop if it is unavailable; they do not silently start CPU training. `python -m model.old_artifacts.replicate_mixed` reproduces the fixed local seed-42/20042 continuation sequence only when its recorded reference run and parent checkpoint paths exist and source hashes match. Fresh installations must explicitly provide compatible checkpoints; the defaults refer to this project's local experiment archive. Automatic exact mid-run resume is not implemented: loading weights into a new run resets optimizer, replay, and schedule.

Generate the matched five-method heuristic benchmarks on CPU:

```sh
python -m environments.landscapes_2d.env_6_holdout.benchmark --split test --workers 4 --runs-per-instance 20
python -m environments.landscapes_2d.env_6_holdout.benchmark --split holdout --workers 4 --runs-per-instance 20
```

Despite the module location, `--split test` loads only the ordinary test split. Each instance is one worker job and all five methods share its campaign seeds. Completed benchmarks save counts, coverage progression, timing, manifests, and failure status. The env_6 notebook loads completed benchmarks and generates plots under `env_6_holdout/figs/<benchmark-name>/`.

The older fixed-env_2–env_5 evaluation remains available through `python -m model.old_artifacts.evaluate_landscapes --checkpoint PATH --workers 4 --num-runs 100`. It is an exploratory evaluation of four fixed examples, distinct from the frozen sampled-dataset study.

### Full terminal replay training comparison

Run the paired experiment on your Mac:

```bash
python -m model.terminal_replay_experiment --device mps
```

This launches six separate workers: control and terminal replay for seeds 42, 20042,
and 40042. They share the Mac's MPS device, with one progress bar and log per worker.
The candidate encoder, six features, pooling, and Q head remain unchanged. Each pair
starts from identical original selected DQN weights, with fresh optimizer and replay.
The experiment continues those models; it does not use the terminal-only supervised
probe weights. Training landscapes and seed schedules are reused from the established
mixed-training protocol, so these are continuation experiments, not fresh generalization tests.

| Setting | Both conditions |
|---|---|
| Training | 60 warm-up + 1,000 learning campaigns on the frozen 60 training landscapes |
| Simulation budget | 100,000 steps per campaign |
| Optimizer | Adam, learning rate `0.0001`, four updates per learning campaign; 4,000 updates total |
| Exploration | Epsilon 1.0 to 0.1 over 600 learning campaigns |
| Target network | Double DQN; copy every 50 optimizer updates; gamma 1.0 |
| Validation | 20 validation landscapes × five campaigns at learning episodes 0, 250, 500, 750, and 1,000 |
| Primary comparison | Final validation coverage after the same full training budget |

The control batch contains 16 online terminal and 16 online nonterminal transitions.
The augmented batch contains eight cached terminal, eight online terminal, and 16
online nonterminal transitions. A separate RNG samples cached examples, preserving
the online sampling RNG stream. Online trajectories can diverge as policies learn.

Cached rewards are the mean final-segment coverage gains across ten continuations
for each of 1,472 candidate actions in 60 **training** archives. They are terminal
targets, with no bootstrap. Validation labels from the earlier diagnostic are not
loaded into replay. Sampling is uniform over cached actions; archives with more
candidates therefore contribute more examples. This tests the combined effect of
broader terminal action coverage and averaged rewards, rather than isolating either
mechanism individually.

Each worker performs 106 million new training steps and 50 million validation steps.
The cached training data previously cost another 153.2 million simulation steps to
generate, shared across the augmented runs and recorded separately. No new labels
are generated. Equal online budgets do not imply equal historical data costs.

Outputs go to a unique `runs/terminal_replay_training/full_*` directory. Every worker
keeps the standard checkpoints, configuration, training metrics, validation coverage
curves, Q diagnostics, timing, and completion marker. The launcher writes `summary.csv`
with before/after/change and `paired_differences.csv` with augmented-minus-control
final coverage per seed. It checks matching initial weights, warm-up replay, and
training schedules. Best-validation checkpoints are also saved as secondary results;
they do not replace the final-budget primary comparison. Test landscapes and `env_6`
are not evaluated. Failed workers stop the suite and retain partial outputs without
replacing seeds. This protocol has been prepared; full-run results are pending.

### Results and available artifacts

The versionable [results snapshot](docs/results/2d_replication/REPORT.md) includes comparison tables, per-model and per-landscape gains, plots, checkpoint hashes, analysis choices, and provenance. It was copied from the completed local analysis:

```text
runs/mixed_replication/seeds42_20042_kv3yjuvf/statistics/
```

The raw runs and checkpoint weights live under Git-ignored `runs/`; they are **not bundled with the snapshot or guaranteed to exist in a fresh clone**. The report's analysis command requires those local runs and earlier statistical helper files. Publishing the full raw-data/checkpoint bundle and a standalone analysis entry point is still required for complete external reproduction. Do not regenerate v1 manifests to alter an existing benchmark; create a new version for deliberate distribution changes.

Run the test suite with:

```sh
python -m unittest discover -s tests -v
```

Tests cover split/checksum integrity, gradients, archive and budget accounting, eligible actions and frontier behavior, checkpoint selection, output consistency, and evaluation orchestration. Passing software tests does not establish scientific generalization.

## Next stage: controlled 3D exploration

The replicated 2D results justify a 3D proof of concept. They do not show that the current checkpoint can directly act in 3D.

1. **Generalize the existing helpers.** Positions, trajectories, gradients, grid indexing, representative archives, and observation building need consistent dimension handling. Preserve restart and budget semantics.
2. **Validate a simple 3D environment.** Start with $U_3(x,y,z)=U_2(x,y)+k_z z^2$ and gradient $(\partial_x U_2,\partial_y U_2,2k_z z)$. This separable extension is an engineering check; then introduce coupling between coordinates for the substantive benchmark.
3. **Choose grid resolution explicitly and run the baselines.** A $4^3$ grid retains 64 actions but is coarser per axis; $8^3$ preserves eight bins per coordinate and introduces 512 actions. A 3D frontier has six in-domain cardinal neighbors. Compare methods on the same 3D grid and budget, not raw cell totals between dimensions.
4. **Train and evaluate the candidate DQN.** First establish its 2D learning behavior from scratch. Then adapt the simulator and descriptors to 3D, keeping the shared encoder and scoring head. The architecture accepts variable candidate counts, but descriptor scaling and geometric information still need validation. Compare transfer from 2D weights with fresh initialization under matched budgets.
5. **Freeze new splits and evaluate.** Use validation for model choices, keep final 3D test instances separate, retain multiple training seeds, and report failures and costs alongside coverage. Keep the present 2D result fixed.

Grid resolution, noise, timestep, segment length, landscape complexity, representative selection, and observation ablations remain useful sensitivity studies. More landscapes alone will not answer representation or numerical-resolution questions.

## Repository map

```text
src/
  environments/landscapes_2d/
    env_1/ ... env_5/       Fixed toy examples, dynamics, baseline notebooks
    env_6_holdout/          Curved-channel holdout, benchmark runner, notebook
    samples.py              Parameterized landscape families and dataset loaders
    heuristics.py           Shared five-method campaign and restart helpers
    generate_samples.py     Versioned instance generation
    datasets/               Frozen splits, checksums, protocol, benchmark outputs
  model/
    model.py                Candidate features, shared encoder, Q head, replay
    data_prep.py            Device selection
    training.py             Candidate rollouts, Double DQN updates, validation, outputs
    old_artifacts/          Fixed-grid model and its training/evaluation workflow
      original_sources.zip Exact pre-migration model sources
      migration.json       Original and relocated source hashes
docs/results/2d_replication/ Versionable statistical report and summary artifacts
tests/                      Numerical and workflow checks
runs/                       Local raw experiments and weights; Git-ignored
```

## Limitations and release goals

- The evidence concerns bounded 2D overdamped toy landscapes and a particular grid-based coverage objective. One additional family and three model seeds do not establish unrestricted generalization.
- The current experiments do not isolate the causal contribution of each stabilization choice or prove that mixed training is superior to its starting pretrained model on the final test sets.
- Grid and first-representative archive choices constrain what the policy can learn. A small input representation may omit relevant history or local dynamical information.
- No 3D, atomistic protein, cross-protein, thermodynamic, or kinetic validation has been completed. Restart-biased counts are not automatically equilibrium probabilities.
- Real MD requires valid restart states and appropriate simulation machinery, potentially including velocities, constraints, solvent, and thermostat state. Reusing this toy integrator is not a protein MD implementation.
- Recorded MD trajectories alone cannot provide arbitrary new continuations from selected configurations. Offline replay and prospective adaptive MD must be evaluated and described separately.
- A distributable checkpoint, full result archive, pinned environment, standalone statistics workflow, and comprehensive failure-sensitive reporting remain release work.

The goal remains an understandable research package for adaptive exploration, with strong conventional alternatives and transparent negative results. A comprehensive molecular simulation platform is outside the first-release scope.
