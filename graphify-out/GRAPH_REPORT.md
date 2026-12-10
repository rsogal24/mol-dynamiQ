# Graph Report - dyn-rl  (2026-12-10)

## Corpus Check
- 97 files · ~1,784,888 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 151 file(s) not represented in the graph (top: .csv 99, .npz 41, .ipynb 6)

## Summary
- 291 nodes · 766 edges · 13 communities (10 shown, 3 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 37 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `64e7798a`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Frozen landscape dataset v1
- pathlib
- env_1/dynamics.py
- training.py
- evaluate_landscapes.py
- json
- mol-dynamiQ
- csv
- mol-dynamiq
- DQN
- numpy
- Test-split heuristic comparison
- LandscapePlotTest

## God Nodes (most connected - your core abstractions)
1. `Landscape` - 19 edges
2. `train()` - 16 edges
3. `load_split()` - 14 edges
4. `load_model()` - 13 edges
5. `main()` - 12 edges
6. `main()` - 12 edges
7. `DQN` - 12 edges
8. `mol-dynamiQ` - 12 edges
9. `write_json()` - 11 edges
10. `evaluate_test()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Using the samples` --references--> `train()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/model/training.py
- `Using the samples` --references--> `load_split()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `Using the samples` --references--> `load_holdout()`  [INFERRED]
  src/environments/landscapes_2d/datasets/README.md → src/environments/landscapes_2d/samples.py
- `SampleTest` --uses--> `Landscape`  [INFERRED]
  tests/test_landscape_samples.py → src/environments/landscapes_2d/samples.py
- `LandscapeEvaluationTest` --uses--> `DQN`  [INFERRED]
  tests/test_evaluate_landscapes.py → src/model/model.py

## Import Cycles
- None detected.

## Communities (13 total, 3 thin omitted)

### Community 0 - "Frozen landscape dataset v1"
Cohesion: 0.13
Nodes (13): Audit and reproducibility, Design and interpretation, Primary comparisons, Sensitivity and diagnostics, Smallest useful 3D next step, Three-model 2D evaluation: significance analysis, env_6 benchmark, Fixed-protocol replication (+5 more)

### Community 1 - "pathlib"
Cohesion: 0.07
Nodes (7): main(), summarize(), HoldoutTest, cheap_episode(), ReplicationTest, cheap_episode(), TrainingMilestonesTest

### Community 2 - "env_1/dynamics.py"
Cohesion: 0.24
Nodes (7): count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell(), reflect_position(), sanity_check()

### Community 3 - "training.py"
Cohesion: 0.23
Nodes (8): build_observation_vector(), create_device(), ReplayMemory, generate_dqn_pos(), landscape_schedule(), optimize_model(), run_episode(), train()

### Community 4 - "evaluate_landscapes.py"
Cohesion: 0.21
Nodes (16): latest_selected_checkpoint(), main(), evaluate_landscape(), latest_checkpoint(), load_model(), run_evaluation(), write_json(), evaluate_test() (+8 more)

### Community 5 - "json"
Cohesion: 0.09
Nodes (18): align(), main(), read(), Using the samples, evaluate_instance(), run_benchmark(), write_csv(), plot_curved_channel() (+10 more)

### Community 6 - "mol-dynamiQ"
Cohesion: 0.08
Nodes (24): Archive and coverage, Computational costs and execution, Dynamics, archive, and information available to policies, Effect sizes and uncertainty, Experimental design and landscape distributions, Failure handling and provenance, Five conventional baselines, Installation and reproducibility (+16 more)

### Community 7 - "csv"
Cohesion: 0.20
Nodes (7): campaign(), main(), plot_comparison(), read_rows(), saved_dqns(), write_rows(), run_comparison()

### Community 9 - "DQN"
Cohesion: 0.16
Nodes (4): DQN, LandscapeEvaluationTest, MixedLandscapesTest, rollout()

### Community 10 - "numpy"
Cohesion: 0.09
Nodes (43): double_well_energy(), double_well_gradient(), plot_double_well(), count_visits(), gen_traj(), plot_trajectory(), plot_visit_heatmap(), position_to_cell() (+35 more)

## Knowledge Gaps
- **1 isolated node(s):** `mol-dynamiq`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 93 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Using the samples` connect `json` to `Frozen landscape dataset v1`, `training.py`?**
  _High betweenness centrality (0.235) - this node is a cross-community bridge._
- **What connects `mol-dynamiq` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Frozen landscape dataset v1` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._
- **Why does `Frozen landscape dataset v1` connect `Frozen landscape dataset v1` to `json`?**
  _High betweenness centrality (0.235) - this node is a cross-community bridge._
- **Should `pathlib` be split into smaller, more focused modules?**
  _Cohesion score 0.07246376811594203 - nodes in this community are weakly interconnected._
- **Why does `mol-dynamiQ` connect `mol-dynamiQ` to `Frozen landscape dataset v1`?**
  _High betweenness centrality (0.150) - this node is a cross-community bridge._
- **Should `json` be split into smaller, more focused modules?**
  _Cohesion score 0.09042553191489362 - nodes in this community are weakly interconnected._