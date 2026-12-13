# mol-dynamiQ

A research project investigating whether a learned restart policy can improve exploration over conventional adaptive sampling at an equal simulation budget. Real molecular dynamics is the eventual target; the current implementation supports six 2D toy environments only.

## Current structure

```text
src/
  model/
    model.py            Candidate features, shared encoder, Q head, replay, device selection
    training.py         Rollouts, Double DQN optimization, training and evaluation
  environments/landscapes_2d/
    heuristics.py       Shared conventional restart policies
    env_1/              Double well; reusable heuristic benchmark launcher
    env_2/              Higher-barrier double well
    env_3/              Asymmetric double well
    env_4/              Four wells
    env_5/              Four wells with unequal barriers
    env_6_holdout/      Single original curved-channel reference landscape
```

Each environment retains its `landscapes.py`, `dynamics.py`, notebook, and figures.
The `env_6_holdout` name is retained for compatibility; it now contains one reference
landscape, not the former 20-instance family. The generated 60/20/20 dataset, mixed-landscape
training, diagnostic launchers, and historical model artifacts have been removed from
this working tree. The README describes the current runnable code, not the deleted experiments.

## Installation and use

From the project root in your Python environment:

```bash
python -m pip install -e .
python -m model.model
python -m model.training --help
```

Train on a retained environment (defaults to `env_1`):

```bash
python -m model.training --environment env_1 --device mps
```

Use `--device cpu` on a machine without MPS. `--num-episodes` includes warm-up
(default 100 total, 16 warm-up). The default batch has 16 terminal and 16 nonterminal
transitions. Learning uses four optimizer updates per subsequent episode, Adam,
a target network, Huber loss, and gradient clipping. Learning rate, epsilon schedule,
update count, and validation checkpoints remain command-line parameters.

Validation uses independent simulation seed blocks on the **same chosen environment**.
It measures performance across dynamics realizations; it does not establish generalization
to new landscapes or proteins. Initial checkpoint loading continues weights with fresh
optimizer and replay; it is not an exact interrupted-training resume.

Each run creates a unique directory under `runs/candidate_training/` containing
configuration, initial and latest checkpoints, episode metrics, Q diagnostics,
before/after validation coverage, paired differences, and timing. Optional intermediate
validation checkpoints use `--validation-episodes`. Failures stop execution; only a
completed run receives a `COMPLETE` marker. No failed campaigns are silently replaced.

Run the conventional baselines:

```bash
python -m environments.landscapes_2d.env_1.benchmark --environment env_1 --num-runs 100 --workers 4
python -m environments.landscapes_2d.env_1.benchmark --environment env_6_holdout --num-runs 100 --workers 4
```

The benchmark compares continuous simulation, random restart, least-visited,
inverse-count, and spatial-frontier sampling. Results and a box plot with individual
campaign dots go in the selected environment's `figs/baseline_comparison_*` folder.
Historical figures elsewhere in `figs/` are not refreshed by this cleanup.

## Model and simulation

The unchanged candidate DQN scores each occupied archive cell using six descriptors:
normalized log visit count, nearest-neighbor distance, mean distance to up to four
neighbors, their mean log visit count, mean distance to other candidates, and available
neighbor count divided by four. The shared encoder and mean-pooled archive representation
also use occupied fraction and remaining budget. Only visited states can be selected.

Each campaign spends 100,000 Langevin steps: one initial 10,000-step trajectory and
nine 10,000-step continuations from selected archive representatives. The bounded
`[-2, 2]²` domain uses reflecting boundaries and an 8×8 coverage grid. The archive keeps
the first recorded position per cell. Restart points are not counted again as new
simulated observations. Reward is the number of newly visited cells per segment;
terminal targets have no future-value bootstrap. Double DQN selects the next action
with the online network and evaluates it with the target network.

The model architecture has not changed during cleanup. Fixed feature dimensions allow
variable candidate counts but do not by themselves establish transfer to 3D or MD.
Distances, normalization, archive definitions, molecular restart states, and evaluation
metrics still need to be designed and validated for MD.

## Research objective

Success means statistically supported coverage improvements over strong heuristics on
unseen systems at equal simulation budgets, with effect sizes, uncertainty, and campaign
win rates reported. Multiple training seeds and landscape/system-level variation matter.
Training costs and deployment overhead must be reported separately. Negative results
remain part of the research record.

The next development stage is a small MD environment and an evaluation of whether toy
pretraining helps molecular exploration. No molecular acceleration, thermodynamic or
kinetic accuracy, or cross-protein generalization has been validated.
