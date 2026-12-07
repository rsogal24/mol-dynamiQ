# dynami-Q — coding agent instructions

## Mission and MVP

Build a compact portfolio project answering: **Can a learned restart-selection policy explore toy conformational energy landscapes more efficiently than simple sampling strategies under the same simulation-step budget?** Ship a Python package, a genuinely trained sampling policy, an offline visual demo, and reproducible held-out comparisons.

The core deliverable is a **toy-landscape adaptive-sampling proof of concept**. Optional small benign molecular-dynamics validation is a separate extension. Make no claims of physical validity, thermodynamic accuracy, kinetic accuracy, or molecular transfer without appropriate validation.

This file is standalone project context. Attach it to the coding agent or copy it to `AGENTS.md` in the dynami-Q repository. Inspect the existing repository and reuse its conventions. These are implementation defaults for the preceding compact plan, not evidence of completed experiments.

## Scope and minimal architecture

- Implement a small collection of analytic two-dimensional potentials, starting with a double well and a configurable multiwell landscape. Use dimensionless coordinates, energy, temperature, and time; label them accordingly.
- Use a common bounded coordinate domain and fixed grid across the MVP. Hold out parameter instances and random seeds for testing. Add one held-out landscape family only if it fits the same interface; distinguish parameter generalization from family generalization.
- Simulate short segments of overdamped Langevin dynamics. The agent selects a previously visited starting point; it never changes forces, temperature, timestep, or potential parameters.
- Use Python, NumPy, Gymnasium, PyTorch, pytest, and a plotting library. Keep the core CPU-capable and independent of molecular simulation software.
- Choose **DQN with discrete restart candidates** as the single MVP algorithm. PPO is a deferred alternative, not a second required implementation.

Keep simple package modules: `landscapes` (potential/gradient), `dynamics` (seeded integrator), `env` (archive/budget/reward), `dqn`, `baselines`, and `evaluate`. Expose an API that loads the shipped policy and selects an archive candidate, plus `demo`, `train`, and `evaluate` CLI entry points. Include tests, lightweight examples, policy assets, and a report. Avoid a general simulation-engine interface or cross-project framework.

## Toy dynamics and candidate archive

Use Euler–Maruyama updates for dimensionless overdamped dynamics:

`x_next = x - mobility * gradient(U(x)) * dt + sqrt(2 * mobility * temperature * dt) * normal_noise`.

Fix positive mobility, temperature, and timestep in each experiment. Implement documented reflecting boundaries; reject nonfinite states rather than silently clipping numerical failures. Verify analytic gradients against finite differences and include a simple stability/timestep-sensitivity check. These checks establish numerical behavior of the toy model, not physical validity.

Use a modest fixed grid, such as 8×8, with one action slot per cell. Maintain a saved visited point per occupied cell, choosing a deterministic representative such as the first observed point. Empty cells are invalid actions. Store cell visit counts, representative coordinates, and the most recent endpoint. All methods share this archive construction. The policy may restart only from actually visited coordinates; it cannot teleport to undiscovered cells.

Each action launches one segment of `L` integration steps. Count every simulated step, including initialization, toward the total episode budget `B`. A shared initial segment creates the archive; if the budget ends during initialization, terminate cleanly. A final segment may use the remaining steps. Track coverage using the same recorded frames and stride for every method, including intermediate frames. Specify whether the initial point counts as visited.

## RL formulation

| Element | Required behavior |
|---|---|
| Episode | A landscape instance, initial condition, random seed, and total step budget. |
| Observation | Fixed-order occupied-cell mask, normalized/log visit counts, normalized representative coordinates with explicit masks, latest endpoint, and remaining budget fraction. |
| Action | Choose an occupied grid cell and restart from its saved representative point. |
| Transition | Run one fixed-length or final shortened segment, charge all its steps, then update archive, visits, and endpoint. |
| Reward | `new_cells / G - lambda * steps_used / B`, where `G` is the fixed total grid-cell count. Freeze `lambda` using validation; log each term separately. |
| End | Budget exhausted; numerical failures end with an explicit failure record under a prespecified policy, never a silently discarded run. |

The observation summarizes history and may not be Markov. The policy sees only sampled history; exclude landscape IDs, full potential maps, exact basin locations, unvisited energies, or future noise. The simulator can access the potential to propagate dynamics; the plotting/scoring code may access ground truth after the run. Keep those interfaces separate from selectors.

Use a small two-hidden-layer MLP with replay buffer, target network, epsilon-greedy exploration, Huber loss, and gradient clipping. Mask empty cells in exploration, inference, and target maximization. Zero terminal bootstrap values. Validate actions before simulation or budget mutation. Use `gamma = 1` for the finite-budget objective unless a documented validation experiment justifies discounting. Constant total-cost penalties do not distinguish full-budget policies; coverage is the principal optimization signal.

## Baselines and evaluation

Implement these using the same dynamics, initial conditions, budget accounting, and archive:

1. **Continuous trajectory:** always continue from the latest endpoint; segmenting is only for matched accounting.
2. **Random restart:** select uniformly among occupied archive cells.
3. **Least-visited restart:** select an occupied cell with the lowest visit count, using seeded tie-breaking.

Freeze landscape splits, discretization, recording stride, budgets, and metrics before final evaluation. Group related parameter variants into the same split; never reuse a training landscape with only a new noise seed and call it unseen-landscape generalization. Fit observation normalization on training runs only. Select checkpoints on validation results, not test plots.

Compare methods at identical total integration-step budgets and initial conditions. Pair cases by landscape and initial-condition seed, and use consistent seeded noise schedules where applicable; report that diverging starts still produce different trajectories. Run at least three independent training seeds and at least ten evaluation rollout seeds per held-out instance. Report:

- Primary: unique grid cells visited at the fixed final budget; report occupied fraction of the predefined grid as well.
- Coverage versus integration steps and area under that curve.
- First discovery of prespecified basins for potentials with meaningful known basins, including discovery probability and undiscovered/censored runs.
- Number of basin transitions as a descriptive trajectory statistic only, plus numerical failure counts, selector overhead, and training/runtime cost.
- Per-landscape and per-training-seed results, paired differences, and uncertainty using landscape instances as the independent grouping level. State the number of independent landscapes; many rollouts do not create many independent systems.

Coverage depends on grid resolution and can reward visits to unimportant high-energy regions. Include a small sensitivity check at a second reporting resolution and a timestep check on a representative case, without retuning on test results. Do not call grid occupancy the fraction of all physically accessible conformations. Provide matched-budget trajectory overlays, coverage curves, and a compact comparison table; animations are optional.

## Implementation milestones

1. **Dynamics:** implement potentials, gradients, integrator, and seeded baseline trajectories. Done when gradient, boundary, finite-state, and reproducibility checks pass.
2. **Environment:** add candidate archive, action masks, reward, and step accounting. Done when hand-calculated coverage/reward examples match and all baselines obey the same budget.
3. **Policy:** train DQN on a small training collection and export it. Done when a predictable toy decision fixture can be learned and saved/restored greedy actions agree.
4. **Held-out study:** lock validation choices and run the comparison. Done when raw traces reproduce every reported curve and failed runs are included.
5. **Release:** package policy, offline demo, documentation, and report. Done when a clean CPU installation loads the policy and produces plots without training or a network connection.

Plan approximately 14–21 focused development days, with tuning restricted to a documented small validation budget. Treat that as an estimate; optional MD work must not block the core release.

## Optional benign MD validation — separate gate

Attempt only after the toy MVP passes acceptance criteria and compute is available. Use one small, standard benign system, such as alanine dipeptide, with a single OpenMM setup. Keep OpenMM an optional dependency and the experiment outside the core runtime.

Before interpreting results, record the system provenance, force field, solvent model, integrator, thermostat, timestep, temperature, units, equilibration procedure, initial conditions, and seeds. Define a conformational representation and its mapping to policy inputs; handle periodic dihedral coordinates explicitly. A coordinate mapping alone does not establish transfer. State whether the toy policy is frozen, fine-tuned, or retrained, and account for added training cost.

Compare against matched-budget continuous and heuristic sampling with repeated runs. Validate numerical stability and basic system behavior before reporting exploration results. Document restart treatment of velocities and the simulation ensemble. Adaptive restarts generally change sampled populations and apparent transition frequencies: do not infer equilibrium free energies or kinetic rates from unweighted pooled trajectories. Those require a separate validated estimation procedure, outside this MVP.

A successful short run is an integration smoke test. A measured sampling benefit on one system supports only that narrow claim; it does not establish general physical validity or cross-system transfer. If this extension is not completed, state **“No atomistic MD validation performed”** prominently in the README and report.

## Acceptance criteria

- [ ] A genuinely trained DQN policy ships with architecture, normalization, action-grid specification, schema version, training provenance, license information, and artifact hash.
- [ ] Offline demo loads the policy and generates trajectory and coverage plots on a toy landscape without training.
- [ ] Tests cover gradients, boundaries, seed reproducibility, numerical failures, invalid actions, candidate provenance, repeated-cell reward, initialization and final partial-segment budgets, terminal targets, and save/load parity.
- [ ] All three baselines and DQN have identical budget accounting and untouched held-out evaluations with seed-level results.
- [ ] Clean-install smoke run and relevant tests pass; inference assets are included in the installed package.
- [ ] README and report state actual results, dimensionless units, split scope, compute cost, discretization sensitivity, and MD-validation status.

A policy need not beat least-visited sampling to complete the project. If it loses, ship the comparison and explain the limitation rather than expanding algorithms or selectively reporting favorable landscapes.

## Reproducibility, limitations, and scope control

Save dependency versions, source commit, hardware, all seeds, potential parameters, split manifests, integrator settings, grid/boundary definitions, configuration, checkpoint hash, raw rollout traces, and summary metrics. Separate training randomness from evaluation randomness. Document residual nondeterminism and use a weights-only checkpoint format/loading path. Publish a measured laptop-sized demo preset; training runtime is a separate measurement.

Toy potentials and low-dimensional grids omit molecular complexity and can make exploration artificially easy. Results can depend on temperature, timestep, representation, archive rules, initialization, and training distribution. More coverage does not imply equilibrium sampling, useful biological discoveries, correct kinetics, or physically valid molecular predictions.

Before editing, inspect affected callers, tests, config, fixtures, and packaged assets. Complete milestones in order and run focused checks. Keep the project to toy potentials, one DQN, three baselines, one shipped policy, and one report. Defer arbitrary proteins, docking, force-field learning, universal simulation adapters, distributed training, dashboards, multiple RL algorithms, and publication-novelty claims. Reuse concepts from BioAlign without building a shared framework. New work must close an existing acceptance criterion or remain future work; stop expanding when the core checklist passes.
